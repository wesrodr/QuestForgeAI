"""V5.8 supervised mission-distillation experiments; no test split is loaded."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import shutil
import signal
import sys
import time
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import torch
import torch.nn.functional as F

from backend.experiment_tracking import MLflowRun
from backend.hybrid.combinatorial_planner import _agreement_error
from backend.training.v5_tokenizer import V5ByteBPETokenizer
from backend.v5_mission_runtime import (generate_raw, generate_free_detailed,
    generate_structured_detailed, parse_and_validate, prompt_for)
from scripts.v5_checkpoint import load, save

CAROLINA = ROOT / "artifacts/v5/pretraining/checkpoint_latest.pt"
PREVIOUS_FROZEN = ROOT / "artifacts/v5/mission_finetuning/checkpoint_frozen.pt"
TOKENIZER_PATH = ROOT / "artifacts/v5/tokenizer/tokenizer.json"
DATA_PATH = ROOT / "dataset/gold/combinatorial/supervised_pairs.jsonl"
OUTPUT = ROOT / "artifacts/v5/mission_distillation"
STOP_FILE = ROOT / "STOP_TRAINING"
REPORT_PATH = ROOT / "reports/v58_distillation_comparison.json"
SEED = 5_803_010
MAX_CONTEXT = 512
EFFECTIVE_BATCH = 4
MICRO_BATCH = 2
GRAD_CLIP = 1.0
WEIGHT_DECAY = 0.1
BETAS = (0.9, 0.95)
MAX_EPOCHS = 10
PATIENCE = 3
MIN_EPOCHS = 5
DEV_SAMPLE_SIZE = 8
# The decoder now budgets against the actual remaining 512-token context window.
GENERATION_TOKENS = MAX_CONTEXT
TEMPERATURE = 0.75
TOP_K = 40
REPETITION_PENALTY = 1.08

STOP_REQUESTED = False


def hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(tmp, path)


def canonical_words(text: str) -> set[str]:
    value = unicodedata.normalize("NFD", str(text).casefold())
    value = "".join(ch for ch in value if unicodedata.category(ch) != "Mn")
    return set(re.findall(r"[a-z0-9]+", value))


def fold_text(text: str) -> str:
    value = unicodedata.normalize("NFD", str(text).casefold())
    return "".join(ch for ch in value if unicodedata.category(ch) != "Mn")


def read_train_validation() -> tuple[list[dict], list[dict]]:
    train, validation = [], []
    # The combined JSONL is streamed; test objects are deserialized only to
    # inspect their split field, then discarded before reading any task fields.
    with DATA_PATH.open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("split") == "train":
                train.append(row)
            elif row.get("split") == "validation":
                validation.append(row)
    if (len(train), len(validation)) != (3455, 525):
        raise RuntimeError(f"V5.8 split mismatch; expected 3455/525, got {len(train)}/{len(validation)}")
    return train, validation


def request_prompt(row: dict) -> str:
    context = row["context_in"].split("[CONTEXTO_IN]", 1)[-1].strip()
    return prompt_for(row["theme"], row["mission_type"], row["difficulty"], context)


def validate_gold_row(row: dict, tokenizer: V5ByteBPETokenizer) -> dict:
    target = row["target"]
    required = ["TITULO", "CONTEXTO", "OBJETIVO", "OBSTACULO", "RECOMPENSA", "FIM"]
    tags = re.findall(r"\[([A-Z_]+)\]", target)
    if tags != required:
        raise ValueError(f"invalid_gold_target_closure_or_order:{row['example_id']}:{tags}")
    if "\ufffd" in target:
        raise ValueError(f"replacement_character_in_target:{row['example_id']}")
    prompt_ids = tokenizer.encode(request_prompt(row))
    target_ids = tokenizer.encode(target + "\n[EOS]")
    eos = tokenizer.special_ids["[EOS]"]
    fim = tokenizer.special_ids["[FIM]"]
    if not target_ids or target_ids[-1] != eos or fim not in target_ids or target_ids.index(fim) >= len(target_ids) - 1:
        raise ValueError(f"target_eos_fim_invalid:{row['example_id']}")
    if prompt_ids[0] != tokenizer.special_ids["[BOS]"]:
        raise ValueError(f"missing_bos_in_training_prompt:{row['example_id']}")
    combined = len(prompt_ids) + len(target_ids)
    if combined > MAX_CONTEXT:
        raise ValueError(f"sequence_exceeds_512_without_truncation:{row['example_id']}:{combined}")
    seq = prompt_ids + target_ids
    x = torch.tensor(seq[:-1], dtype=torch.long)
    y = torch.tensor(seq[1:], dtype=torch.long)
    # The first target position is predicted from the last prompt token.
    y[:len(prompt_ids) - 1] = -100
    supervised = int(y.ne(-100).sum().item())
    if supervised != len(target_ids):
        raise ValueError(f"response_only_loss_alignment_failed:{row['example_id']}")
    return {"row": row, "prompt_ids": prompt_ids, "target_ids": target_ids,
            "x": x, "y": y, "real_input_tokens": len(x), "target_tokens": supervised,
            "combined_tokens": combined, "target_characters": len(target)}


def stratified_dev_sample(rows: list[dict], size: int = DEV_SAMPLE_SIZE) -> list[dict]:
    candidates = sorted(rows, key=lambda row: hashlib.sha256(
        f"{SEED}:{row['example_id']}".encode("utf-8")).hexdigest())
    chosen, covered = [], {"theme": set(), "mission_type": set(), "difficulty": set()}
    while candidates and len(chosen) < size:
        def score(row: dict) -> tuple[int, str]:
            value = sum(row[key] not in covered[key] for key in covered)
            value += 2 * (row["theme"] not in covered["theme"])
            tie = hashlib.sha256(f"{SEED}:pick:{row['example_id']}".encode()).hexdigest()
            return value, tie
        selected = max(candidates, key=score)
        candidates.remove(selected)
        chosen.append(selected)
        for key in covered:
            covered[key].add(selected[key])
    return chosen


def collate(items: list[dict], pad_id: int, device: torch.device):
    width = max(len(item["x"]) for item in items)
    xs = torch.full((len(items), width), pad_id, dtype=torch.long)
    ys = torch.full((len(items), width), -100, dtype=torch.long)
    attention = torch.zeros((len(items), width), dtype=torch.bool)
    for index, item in enumerate(items):
        n = len(item["x"])
        xs[index, :n] = item["x"]
        ys[index, :n] = item["y"]
        attention[index, :n] = True
    return xs.to(device), ys.to(device), attention.to(device)


def evaluate_loss(model, items: list[dict], pad_id: int, device: torch.device,
                  batch_size: int = MICRO_BATCH) -> dict:
    model.eval()
    nll, target_tokens, chars, real_input, padded_input = 0.0, 0, 0, 0, 0
    with torch.inference_mode():
        for begin in range(0, len(items), batch_size):
            batch = items[begin:begin + batch_size]
            x, y, mask = collate(batch, pad_id, device)
            logits, _ = model(x, attention_mask=mask)
            loss_sum = F.cross_entropy(logits.reshape(-1, model.vocab_size), y.reshape(-1),
                                       ignore_index=-100, reduction="sum")
            nll += float(loss_sum.item())
            target_tokens += int(y.ne(-100).sum().item())
            real_input += sum(len(item["x"]) for item in batch)
            padded_input += int(mask.numel() - mask.sum().item())
            chars += sum(item["target_characters"] for item in batch)
    model.train()
    loss = nll / max(1, target_tokens)
    return {"loss": loss, "nll": nll, "supervised_target_tokens": target_tokens,
            "perplexity": math.exp(min(loss, 20)),
            "bits_per_character_target": nll / max(1, chars) / math.log(2),
            "target_characters_including_tags": chars,
            "real_input_tokens": real_input, "padding_input_tokens": padded_input}


def free_decode(model, tokenizer, prompt: str, *, seed: int,
                max_new_tokens: int | None = None) -> tuple[str, int]:
    """Compatibility wrapper around the context-budgeted free decoder."""
    result = generate_free_detailed(model, tokenizer, prompt, seed=seed,
        max_new_tokens=max_new_tokens, temperature=TEMPERATURE, top_k=TOP_K,
        repetition=REPETITION_PENALTY)
    return result["raw"], result["tokens"]


TYPE_MARKERS = {
    "exploracao": ("explorar", "mapear", "percurso", "rota", "referencias"),
    "combate": ("combater", "impedir", "proteger", "conter", "interromper", "defender"),
    "investigacao": ("investigar", "apurar", "evidencias", "registros", "rastrear", "pistas"),
    "sobrevivencia": ("sobreviver", "proteger", "resgatar", "transportar", "seguranca", "retirada"),
    "diplomacia e intriga social": ("negociar", "acordo", "partes", "termos", "mediar", "concessoes"),
}
DIFFICULTY_STEPS = {"Fácil": 2, "Médio": 3, "Difícil": 4}


def generation_quality(raw: str, check: dict, row: dict, train_vocab: set[str]) -> dict:
    fields = check["fields"]
    objective = fold_text(fields.get("OBJETIVO", ""))
    context = fold_text(fields.get("CONTEXTO", ""))
    obstacle = fold_text(fields.get("OBSTACULO", ""))
    mission_type = fold_text(row["mission_type"])
    markers = TYPE_MARKERS.get(mission_type, ())
    type_match = any(marker in objective for marker in markers)
    expected_steps = DIFFICULTY_STEPS[row["difficulty"]]
    match = re.search(r"\b(\d+)\s+etapas\b", objective)
    difficulty_match = bool(match and int(match.group(1)) == expected_steps)
    source_context = row["context_in"].split("[CONTEXTO_IN]", 1)[-1]
    context_words = {x for x in canonical_words(source_context) if len(x) >= 5}
    realized_words = canonical_words(context + " " + objective)
    context_overlap = bool(context_words & realized_words)
    anchor = check["lexical_anchor_diagnostics"]
    repeated_word = any(re.search(rf"\b({w})\s+\1\b", fold_text(fields.get(key, "")))
                       for key in ("TITULO", "CONTEXTO", "OBJETIVO", "OBSTACULO", "RECOMPENSA")
                       for w in ("de", "da", "do", "um", "uma", "e", "que"))
    agreement_ok = not _agreement_error(" ".join(fields.get(key, "") for key in
                                        ("TITULO", "CONTEXTO", "OBJETIVO", "OBSTACULO", "RECOMPENSA")))
    prose = " ".join(fields.get(key, "") for key in
                     ("TITULO", "CONTEXTO", "OBJETIVO", "OBSTACULO", "RECOMPENSA"))
    words = re.findall(r"[A-Za-zÀ-ÿ]{4,}", prose.casefold())
    out_of_train_vocab = sum(fold_text(word) not in train_vocab for word in words)
    return {"schema_complete": bool(check["schema_complete"]), "automatic_accept": bool(check["accepted"]),
            "type_adherence_proxy": type_match, "difficulty_adherence_proxy": difficulty_match,
            "context_overlap_proxy": context_overlap, "objective_context_overlap": anchor["objective_context_overlap"],
            "obstacle_objective_overlap": anchor["obstacle_objective_overlap"],
            "agreement_heuristic_ok": agreement_ok, "repeated_word_heuristic": repeated_word,
            "replacement_character": "\ufffd" in raw,
            "out_of_train_vocab_word_rate_proxy": out_of_train_vocab / max(1, len(words)),
            "out_of_train_vocab_word_forms_proxy": sorted({fold_text(word) for word in words if fold_text(word) not in train_vocab})}


def generate_dev(model, tokenizer, dev_items, train_vocab, mode: str, epoch: int, run_seed: int) -> dict:
    samples = []
    started = time.perf_counter()
    for index, item in enumerate(dev_items):
        row = item["row"]
        prompt = request_prompt(row)
        seed = run_seed + 1_000_000 + epoch * 100 + index
        if mode == "free":
            decoded = generate_free_detailed(model, tokenizer, prompt, seed=seed,
                temperature=TEMPERATURE, top_k=TOP_K, repetition=REPETITION_PENALTY)
        elif mode == "structural":
            decoded = generate_structured_detailed(model, tokenizer, prompt, seed=seed,
                temperature=TEMPERATURE, top_k=TOP_K, repetition=REPETITION_PENALTY)
        else:
            raise ValueError(mode)
        raw, generated_tokens = decoded["raw"], decoded["tokens"]
        source_context = row["context_in"].split("[CONTEXTO_IN]", 1)[-1].strip()
        check = parse_and_validate(raw, row["theme"], row["mission_type"], row["difficulty"],
                                   termination_reason=decoded["termination_reason"], context_in=source_context)
        quality = generation_quality(raw, check, row, train_vocab)
        samples.append({"example_id": row["example_id"], "theme": row["theme"],
                        "mission_type": row["mission_type"], "difficulty": row["difficulty"],
                        "context_id": row["context_id"], "seed": seed, "mode": mode,
                        "raw": raw, "generated_tokens": generated_tokens,
                        "termination_reason": decoded["termination_reason"],
                        "accepted": check["accepted"], "errors": check["errors"],
                        "quality_proxies": quality, "prompt": prompt})
    elapsed = time.perf_counter() - started
    unique = len({fold_text(sample["raw"]) for sample in samples})
    avg = lambda key: sum(float(sample["quality_proxies"][key]) for sample in samples) / max(1, len(samples))
    result = {"mode": mode, "samples": len(samples),
              "schema_acceptance_rate": sum(sample["quality_proxies"]["schema_complete"] for sample in samples) / max(1, len(samples)),
              "automatic_acceptance_rate": sum(sample["accepted"] for sample in samples) / max(1, len(samples)),
              "type_adherence_proxy_rate": avg("type_adherence_proxy"),
              "difficulty_adherence_proxy_rate": avg("difficulty_adherence_proxy"),
              "context_overlap_proxy_rate": avg("context_overlap_proxy"),
              "grammar_agreement_proxy_rate": avg("agreement_heuristic_ok"),
              "out_of_train_vocab_word_rate_proxy": avg("out_of_train_vocab_word_rate_proxy"),
              "unique_texts": unique, "exact_repeat_rate": 1 - unique / max(1, len(samples)),
              "mean_latency_seconds": elapsed / max(1, len(samples)),
              "total_seconds": elapsed, "samples_raw": samples}
    return result


def validation_score(loss: float, free: dict, structural: dict) -> tuple:
    # Quality signals precede loss; all semantic and adherence values are explicit heuristics.
    return (structural["automatic_acceptance_rate"],
            structural["type_adherence_proxy_rate"],
            structural["difficulty_adherence_proxy_rate"],
            structural["context_overlap_proxy_rate"],
            structural["grammar_agreement_proxy_rate"],
            1.0 - structural["exact_repeat_rate"],
            free["automatic_acceptance_rate"],
            free["context_overlap_proxy_rate"],
            -loss)


def make_optimizer(model, learning_rate: float):
    decay = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    return torch.optim.AdamW([{"params": decay, "weight_decay": WEIGHT_DECAY},
                              {"params": no_decay, "weight_decay": 0.0}],
                             lr=learning_rate, betas=BETAS)


def save_checkpoint(path, model, optimizer, *, step, config, tokenizer, history,
                    elapsed, training_state):
    save(path, model, optimizer, step=step, config=config, tokenizer=tokenizer,
         history=history, elapsed_seconds=elapsed, training_state=training_state)


def stop_handler(_signal, _frame):
    global STOP_REQUESTED
    STOP_REQUESTED = True


def stop_requested() -> bool:
    return STOP_REQUESTED or STOP_FILE.exists()


def run_experiment(*, name: str, learning_rate: float, max_epochs: int,
                   min_epochs: int, patience: int, train_items: list[dict],
                   val_items: list[dict], dev_items: list[dict], tokenizer,
                   train_vocab: set[str], device, checkpoint_hash: str,
                   tokenizer_hash: str, data_hash: str, resume: bool) -> dict:
    global STOP_REQUESTED
    STOP_REQUESTED = False
    seed = SEED
    run_dir = OUTPUT / name
    run_dir.mkdir(parents=True, exist_ok=True)
    latest = run_dir / "checkpoint_latest.pt"
    best_path = run_dir / "checkpoint_best.pt"
    config = {"run_name": name, "learning_rate": learning_rate,
              "max_epochs": max_epochs, "min_epochs_before_early_stop": min_epochs,
              "early_stopping_patience": patience, "optimizer": "AdamW",
              "betas": list(BETAS), "weight_decay": WEIGHT_DECAY,
              "effective_batch_size": EFFECTIVE_BATCH, "micro_batch_size": MICRO_BATCH,
              "gradient_accumulation": EFFECTIVE_BATCH // MICRO_BATCH,
              "gradient_clip": GRAD_CLIP, "precision": "FP32", "dropout": 0.1,
              "block_size": MAX_CONTEXT, "loss": "cross entropy; response targets only",
              "scheduler": "none; common LR trajectory makes Run 01 an exact epoch-5 prefix of Run 02",
              "seed": seed, "train_examples": len(train_items), "validation_examples": len(val_items),
              "dev_sample_ids": [item["row"]["example_id"] for item in dev_items],
              "dev_generation_modes": ["free", "structural"],
              "generation": {"max_new_tokens": GENERATION_TOKENS, "temperature": TEMPERATURE,
                             "top_k": TOP_K, "repetition_penalty": REPETITION_PENALTY},
              "starting_checkpoint": "artifacts/v5/pretraining/checkpoint_latest.pt",
              "starting_checkpoint_sha256": checkpoint_hash, "tokenizer_sha256": tokenizer_hash,
              "gold_data_sha256": data_hash,
              "test_rows_deserialized_for_split_filter": True,
              "test_example_content_used_for_training_or_selection": False}

    model, checkpoint_tokenizer, _, initial_payload = load(CAROLINA, map_location=device, restore_optimizer=False)
    if checkpoint_tokenizer.to_state() != tokenizer.to_state():
        raise RuntimeError("Carolina checkpoint and frozen tokenizer do not match")
    if sum(p.numel() for p in model.parameters()) != 6_975_488:
        raise RuntimeError("V5 parameter count differs from the frozen architecture")
    optimizer = make_optimizer(model, learning_rate)
    start_epoch, first_group, order = 1, 0, None
    step, history, best_score, best_epoch, stale = 0, [], None, 0, 0
    if resume and latest.exists():
        model, checkpoint_tokenizer, _, payload = load(latest, map_location=device, restore_optimizer=False)
        if payload.get("config", {}).get("learning_rate") != learning_rate:
            raise RuntimeError("resume checkpoint learning rate/configuration mismatch")
        if payload.get("config", {}).get("gold_data_sha256") != data_hash:
            raise RuntimeError("resume checkpoint data hash mismatch")
        if checkpoint_tokenizer.to_state() != tokenizer.to_state():
            raise RuntimeError("resume checkpoint tokenizer mismatch")
        optimizer.load_state_dict(payload["optimizer"])
        step = int(payload.get("step", 0))
        history = payload.get("history", [])
        state = payload.get("training_state", {})
        start_epoch = int(state.get("next_epoch", 1))
        first_group = int(state.get("next_group_index", 0))
        order = state.get("epoch_order")
        best_score = tuple(state["best_score"]) if state.get("best_score") is not None else None
        best_epoch = int(state.get("best_epoch", 0))
        stale = int(state.get("stale_epochs", 0))
        if payload.get("torch_rng") is not None:
            torch.set_rng_state(payload["torch_rng"].cpu())
        if torch.cuda.is_available() and payload.get("cuda_rng"):
            torch.cuda.set_rng_state_all([state.cpu() for state in payload["cuda_rng"]])
        print(json.dumps({"resume": True, "run": name, "step": step,
                          "next_epoch": start_epoch, "next_group": first_group}), flush=True)
    else:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    mlrun = MLflowRun("QuestForgeAI_V5", name, enabled=True,
        tags={"stage": "v58_combinatorial_supervised_distillation",
              "authorial_transformer": "MiniGPT_V5", "external_models": "false",
              "test_used_for_selection": "false", "starting_checkpoint": "Carolina final",
              "resume_requested": str(bool(resume)).lower()})
    mlrun.start(config)
    mlrun.log_text("Validation/test split used only for development. Synthetic engine outputs are weakly labeled.",
                   "experiment_scope.txt")
    mlrun.log_dict({"seed": seed, "gold_sha256": data_hash,
                    "carolina_checkpoint_sha256": checkpoint_hash,
                    "previous_frozen_checkpoint_sha256": hash_file(PREVIOUS_FROZEN),
                    "tokenizer_sha256": tokenizer_hash,
                    "dev_sample": [{"id": item["row"]["example_id"], "theme": item["row"]["theme"],
                                    "mission_type": item["row"]["mission_type"],
                                    "difficulty": item["row"]["difficulty"],
                                    "context_id": item["row"]["context_id"]} for item in dev_items]},
                   "provenance_and_dev_sample.json")

    epoch_seconds = []
    train_input_seen, train_target_seen, train_padding_seen = 0, 0, 0
    run_started = time.perf_counter()
    max_steps_per_epoch = math.ceil(len(train_items) / EFFECTIVE_BATCH)
    torch.cuda.reset_peak_memory_stats(device)
    completed = False
    status = "FINISHED"
    try:
        if resume and start_epoch > min_epochs and stale >= patience:
            status = "EARLY_STOPPED"
            completed = True
        for epoch in (() if completed else range(start_epoch, max_epochs + 1)):
            if stop_requested():
                status = "KILLED"
                break
            groups = math.ceil(len(train_items) / EFFECTIVE_BATCH)
            if order is None or len(order) != len(train_items):
                order = list(range(len(train_items)))
                random.Random(seed + epoch).shuffle(order)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            started = time.perf_counter()
            epoch_nll, epoch_target_tokens = 0.0, 0
            epoch_input_tokens, epoch_padding_tokens = 0, 0
            epoch_group_begin = first_group if epoch == start_epoch else 0
            for group_index in range(epoch_group_begin, groups):
                if stop_requested():
                    training_state = {"next_epoch": epoch, "next_group_index": group_index,
                                      "epoch_order": order, "best_score": list(best_score) if best_score else None,
                                      "best_epoch": best_epoch, "stale_epochs": stale}
                    save_checkpoint(latest, model, optimizer, step=step, config=config, tokenizer=tokenizer,
                                    history=history, elapsed=time.perf_counter() - run_started,
                                    training_state=training_state)
                    status = "KILLED"
                    break
                indices = order[group_index * EFFECTIVE_BATCH:(group_index + 1) * EFFECTIVE_BATCH]
                group_items = [train_items[index] for index in indices]
                target_count_group = sum(item["target_tokens"] for item in group_items)
                optimizer.zero_grad(set_to_none=True)
                for offset in range(0, len(group_items), MICRO_BATCH):
                    micro = group_items[offset:offset + MICRO_BATCH]
                    x, y, attention = collate(micro, tokenizer.special_ids["[PAD]"], device)
                    logits, loss = model(x, targets=y, attention_mask=attention)
                    if loss is None or not torch.isfinite(loss):
                        raise RuntimeError("non_finite_training_loss")
                    count = int(y.ne(-100).sum().item())
                    (loss * (count / max(1, target_count_group))).backward()
                    epoch_nll += float(loss.detach().item()) * count
                    epoch_target_tokens += count
                    real = sum(len(item["x"]) for item in micro)
                    epoch_input_tokens += real
                    epoch_padding_tokens += int(attention.numel() - attention.sum().item())
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                if not torch.isfinite(grad_norm):
                    raise RuntimeError("non_finite_gradient_norm")
                optimizer.step()
                step += 1
                # A stop request raised during this effective batch is handled safely at its boundary.
                if stop_requested():
                    next_group = group_index + 1
                    training_state = {"next_epoch": epoch, "next_group_index": next_group,
                                      "epoch_order": order, "best_score": list(best_score) if best_score else None,
                                      "best_epoch": best_epoch, "stale_epochs": stale}
                    save_checkpoint(latest, model, optimizer, step=step, config=config, tokenizer=tokenizer,
                                    history=history, elapsed=time.perf_counter() - run_started,
                                    training_state=training_state)
                    status = "KILLED"
                    break
            if status == "KILLED":
                break
            train_seconds = time.perf_counter() - started
            train_input_seen += epoch_input_tokens
            train_target_seen += epoch_target_tokens
            train_padding_seen += epoch_padding_tokens
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            val_started = time.perf_counter()
            val = evaluate_loss(model, val_items, tokenizer.special_ids["[PAD]"], device)
            val_seconds = time.perf_counter() - val_started
            free = generate_dev(model, tokenizer, dev_items, train_vocab, "free", epoch, seed)
            structural = generate_dev(model, tokenizer, dev_items, train_vocab, "structural", epoch, seed)
            epoch_elapsed = time.perf_counter() - started
            score = validation_score(val["loss"], free, structural)
            improved = best_score is None or score > tuple(best_score)
            stale = 0 if improved else stale + 1
            if improved:
                best_score, best_epoch = score, epoch
            record = {"epoch": epoch, "step": step,
                      "train_loss": epoch_nll / max(1, epoch_target_tokens),
                      "validation_loss": val["loss"], "validation_perplexity": val["perplexity"],
                      "validation_bpc_target": val["bits_per_character_target"],
                      "train_target_tokens": epoch_target_tokens,
                      "train_input_tokens": epoch_input_tokens,
                      "train_padding_tokens": epoch_padding_tokens,
                      "cumulative_train_target_tokens": train_target_seen,
                      "cumulative_train_input_tokens": train_input_seen,
                      "cumulative_train_padding_tokens": train_padding_seen,
                      "train_tokens_per_second": epoch_input_tokens / max(train_seconds, 1e-9),
                      "train_seconds": train_seconds, "validation_seconds": val_seconds,
                      "epoch_seconds_including_dev_generation": epoch_elapsed,
                      "cuda_peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 1024**2,
                      "cuda_peak_reserved_mib": torch.cuda.max_memory_reserved(device) / 1024**2,
                      "free_generation": {key: value for key, value in free.items() if key != "samples_raw"},
                      "structural_generation": {key: value for key, value in structural.items() if key != "samples_raw"},
                      "selection_score": list(score), "improved": improved, "stale_epochs": stale}
            history.append(record)
            epoch_seconds.append(epoch_elapsed)
            mlrun.log_metrics({"train_loss": record["train_loss"], "validation_loss": val["loss"],
                               "validation_perplexity": val["perplexity"], "validation_bpc_target": val["bits_per_character_target"],
                               "train_target_tokens": epoch_target_tokens, "train_input_tokens": epoch_input_tokens,
                               "train_padding_tokens": epoch_padding_tokens,
                               "train_tokens_per_second": record["train_tokens_per_second"],
                               "train_seconds": train_seconds, "validation_seconds": val_seconds,
                               "free_schema_acceptance": free["schema_acceptance_rate"],
                               "free_automatic_acceptance": free["automatic_acceptance_rate"],
                               "free_context_overlap_proxy": free["context_overlap_proxy_rate"],
                               "free_type_adherence_proxy": free["type_adherence_proxy_rate"],
                               "free_difficulty_adherence_proxy": free["difficulty_adherence_proxy_rate"],
                               "free_unique_texts": free["unique_texts"],
                               "structural_schema_acceptance": structural["schema_acceptance_rate"],
                               "structural_automatic_acceptance": structural["automatic_acceptance_rate"],
                               "structural_context_overlap_proxy": structural["context_overlap_proxy_rate"],
                               "structural_type_adherence_proxy": structural["type_adherence_proxy_rate"],
                               "structural_difficulty_adherence_proxy": structural["difficulty_adherence_proxy_rate"],
                               "structural_unique_texts": structural["unique_texts"],
                               "cuda_peak_allocated_mib": record["cuda_peak_allocated_mib"],
                               "cuda_peak_reserved_mib": record["cuda_peak_reserved_mib"]}, step=step)
            raw_dir = run_dir / "generations"
            write_jsonl(raw_dir / f"epoch_{epoch:02d}_free.jsonl", free["samples_raw"])
            write_jsonl(raw_dir / f"epoch_{epoch:02d}_structural.jsonl", structural["samples_raw"])
            mlrun.log_dict({"samples": free["samples_raw"]}, f"generations/epoch_{epoch:02d}_free.json")
            mlrun.log_dict({"samples": structural["samples_raw"]}, f"generations/epoch_{epoch:02d}_structural.json")
            atomic_json(run_dir / "training_report.json", {"config": config, "status": "RUNNING",
                        "history": history, "best_epoch": best_epoch,
                        "best_score": list(best_score) if best_score else None,
                        "dev_sample": config["dev_sample_ids"],
                        "test_rows_deserialized_for_split_filter": True,
                        "test_example_content_used_for_training_or_selection": False})
            next_state = {"next_epoch": epoch + 1, "next_group_index": 0, "epoch_order": None,
                          "best_score": list(best_score) if best_score else None,
                          "best_epoch": best_epoch, "stale_epochs": stale}
            save_checkpoint(latest, model, optimizer, step=step, config=config, tokenizer=tokenizer,
                            history=history, elapsed=time.perf_counter() - run_started,
                            training_state=next_state)
            if improved:
                save_checkpoint(best_path, model, optimizer, step=step, config=config, tokenizer=tokenizer,
                                history=history, elapsed=time.perf_counter() - run_started,
                                training_state=next_state)
            if epoch == 5 and learning_rate == 1e-4:
                shutil.copy2(latest, run_dir / "checkpoint_epoch_05.pt")
            print(json.dumps({"run": name, "epoch": epoch, "step": step,
                              "train_loss": record["train_loss"], "val_loss": val["loss"],
                              "free_accept": free["automatic_acceptance_rate"],
                              "structural_accept": structural["automatic_acceptance_rate"],
                              "epoch_seconds": epoch_elapsed, "peak_mib": record["cuda_peak_allocated_mib"]}), flush=True)
            first_group, order = 0, None
            if stop_requested():
                status = "KILLED"
                break
            if epoch >= min_epochs and stale >= patience:
                status = "EARLY_STOPPED"
                break
        else:
            completed = True
        if status == "EARLY_STOPPED":
            completed = True
        if status == "FINISHED":
            completed = True
    except BaseException:
        status = "FAILED"
        raise
    finally:
        elapsed = time.perf_counter() - run_started
        if not latest.exists():
            state = {"next_epoch": start_epoch, "next_group_index": first_group,
                     "epoch_order": order, "best_score": list(best_score) if best_score else None,
                     "best_epoch": best_epoch, "stale_epochs": stale}
            save_checkpoint(latest, model, optimizer, step=step, config=config, tokenizer=tokenizer,
                            history=history, elapsed=elapsed, training_state=state)
        report = {"run_name": name, "status": status, "config": config,
                  "starting_checkpoint": str(CAROLINA.relative_to(ROOT)),
                  "starting_checkpoint_sha256": checkpoint_hash,
                  "tokenizer_sha256": tokenizer_hash, "gold_sha256": data_hash,
                  "train_examples": len(train_items), "validation_examples": len(val_items),
                  "test_rows_deserialized_for_split_filter": True,
                  "test_example_content_used_for_training_or_selection": False,
                  "best_epoch": best_epoch,
                  "best_score": list(best_score) if best_score else None,
                  "final_step": step, "total_elapsed_seconds": elapsed,
                  "completed_epochs": len(history), "mean_epoch_seconds": sum(epoch_seconds) / max(1, len(epoch_seconds)),
                  "cumulative_train_target_tokens": train_target_seen,
                  "cumulative_train_input_tokens": train_input_seen,
                  "cumulative_train_padding_tokens": train_padding_seen,
                  "cuda_peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 1024**2,
                  "history": history, "completed": completed,
                  "limitations": ["quality and adherence rates are automated proxies", "free vs structural generation measure different constraints"]}
        atomic_json(run_dir / "training_report.json", report)
        mlrun.log_dict(report, "training_report.json")
        mlrun.log_artifact(latest, "checkpoints")
        if best_path.exists():
            mlrun.log_artifact(best_path, "checkpoints")
        if (run_dir / "checkpoint_epoch_05.pt").exists():
            mlrun.log_artifact(run_dir / "checkpoint_epoch_05.pt", "checkpoints")
        mlrun.end("KILLED" if status == "KILLED" else ("FAILED" if status == "FAILED" else "FINISHED"))
        print(json.dumps({"run": name, "status": status, "epochs": len(history),
                          "elapsed_seconds": elapsed, "step": step}), flush=True)
    return report


def validate_preserved_inputs(tokenizer):
    for path in (CAROLINA, PREVIOUS_FROZEN, TOKENIZER_PATH, DATA_PATH):
        if not path.is_file():
            raise FileNotFoundError(path)
    base_model, base_tok, _, base_payload = load(CAROLINA, map_location="cpu", restore_optimizer=False)
    frozen_model, frozen_tok, _, frozen_payload = load(PREVIOUS_FROZEN, map_location="cpu", restore_optimizer=False)
    if base_tok.to_state() != tokenizer.to_state() or frozen_tok.to_state() != tokenizer.to_state():
        raise RuntimeError("Checkpoint tokenizer compatibility check failed")
    summary = {"carolina": {"path": str(CAROLINA.relative_to(ROOT)), "sha256": hash_file(CAROLINA),
                             "step": base_payload.get("step"), "parameters": sum(p.numel() for p in base_model.parameters()),
                             "model_config": base_payload.get("model_config")},
               "previous_frozen": {"path": str(PREVIOUS_FROZEN.relative_to(ROOT)),
                                   "sha256": hash_file(PREVIOUS_FROZEN), "step": frozen_payload.get("step"),
                                   "parameters": sum(p.numel() for p in frozen_model.parameters()),
                                   "model_config": frozen_payload.get("model_config")},
               "tokenizer": {"path": str(TOKENIZER_PATH.relative_to(ROOT)), "sha256": hash_file(TOKENIZER_PATH),
                             "vocab_size": tokenizer.vocab_size, "special_ids": tokenizer.special_ids},
               "gold": {"path": str(DATA_PATH.relative_to(ROOT)), "sha256": hash_file(DATA_PATH),
                        "bytes": DATA_PATH.stat().st_size}}
    if summary["carolina"]["parameters"] != 6_975_488 or summary["previous_frozen"]["parameters"] != 6_975_488:
        raise RuntimeError("Expected frozen 6,975,488 parameter architecture")
    del base_model, frozen_model
    return summary


def train_vocab_from_train(train_rows):
    result = set()
    for row in train_rows:
        result.update(canonical_words(row["target"]))
        result.update(canonical_words(row["context_in"]))
    return result


def run_baseline(model, tokenizer, val_items, dev_items, train_vocab, device,
                 checkpoint_info, data_hash):
    run_dir = OUTPUT / "baseline_carolina"
    run_dir.mkdir(parents=True, exist_ok=True)
    val = evaluate_loss(model, val_items, tokenizer.special_ids["[PAD]"], device)
    free = generate_dev(model, tokenizer, dev_items, train_vocab, "free", 0, SEED)
    structural = generate_dev(model, tokenizer, dev_items, train_vocab, "structural", 0, SEED)
    write_jsonl(run_dir / "generations/baseline_free.jsonl", free["samples_raw"])
    write_jsonl(run_dir / "generations/baseline_structural.jsonl", structural["samples_raw"])
    report = {"run_name": "v58_carolina_baseline_dev", "checkpoint": checkpoint_info,
              "gold_sha256": data_hash, "validation_loss": val,
              "free_generation": {key: value for key, value in free.items() if key != "samples_raw"},
              "structural_generation": {key: value for key, value in structural.items() if key != "samples_raw"},
              "free_samples_raw": free["samples_raw"], "structural_samples_raw": structural["samples_raw"],
              "dev_example_ids": [item["row"]["example_id"] for item in dev_items],
              "test_rows_deserialized_for_split_filter": True,
              "test_example_content_used_for_training_or_selection": False}
    atomic_json(run_dir / "baseline_report.json", report)
    mlrun = MLflowRun("QuestForgeAI_V5", "v58_carolina_baseline_dev", enabled=True,
        tags={"stage": "v58_distillation_baseline", "test_used_for_selection": "false"})
    mlrun.start({"checkpoint_sha256": checkpoint_info["sha256"], "gold_sha256": data_hash,
                 "dev_sample_size": len(dev_items), "generation_tokens": GENERATION_TOKENS,
                 "tokenizer_sha256": hash_file(TOKENIZER_PATH)})
    mlrun.log_metrics({"validation_loss": val["loss"], "validation_perplexity": val["perplexity"],
                       "validation_bpc_target": val["bits_per_character_target"],
                       "free_acceptance": free["automatic_acceptance_rate"],
                       "structural_acceptance": structural["automatic_acceptance_rate"],
                       "free_unique_texts": free["unique_texts"],
                       "structural_unique_texts": structural["unique_texts"]}, step=0)
    mlrun.log_dict(report, "baseline_report_and_raw_samples.json")
    mlrun.end()
    return report


def register_run01(run02_report: dict, epoch5_checkpoint: Path) -> dict:
    epoch5 = next((row for row in run02_report["history"] if row["epoch"] == 5), None)
    if epoch5 is None or not epoch5_checkpoint.is_file():
        return {"registered": False, "reason": "run02 did not complete epoch 5"}
    run01_dir = OUTPUT / "run01_lr1e4_epoch05_snapshot"
    run01_dir.mkdir(parents=True, exist_ok=True)
    snapshot = run01_dir / "checkpoint_epoch_05.pt"
    shutil.copy2(epoch5_checkpoint, snapshot)
    report = {"run_name": "v58_distillation_lr1e4_run01", "status": "snapshot_of_run02_prefix",
              "epochs": 5, "learning_rate": 1e-4,
              "same_trajectory_as": "v58_distillation_lr1e4_run02 first five epochs",
              "no_duplicate_training": True,
              "checkpoint_sha256": hash_file(snapshot),
              "epoch_05_metrics": epoch5,
              "test_rows_deserialized_for_split_filter": True,
              "test_example_content_used_for_training_or_selection": False}
    atomic_json(run01_dir / "run01_report.json", report)
    mlrun = MLflowRun("QuestForgeAI_V5", "v58_distillation_lr1e4_run01", enabled=True,
        tags={"stage": "v58_distillation_baseline_5_epochs",
              "derived_from_run02_prefix": "true", "test_used_for_selection": "false"})
    mlrun.start({"learning_rate": 1e-4, "epochs": 5, "seed": SEED,
                 "snapshot_parent_run": "v58_distillation_lr1e4_run02",
                 "gold_sha256": run02_report["gold_sha256"],
                 "checkpoint_sha256": report["checkpoint_sha256"]})
    metrics = {key: value for key, value in epoch5.items() if isinstance(value, (int, float))}
    mlrun.log_metrics(metrics, step=int(epoch5["step"]))
    mlrun.log_dict(report, "run01_epoch05_snapshot.json")
    mlrun.log_artifact(snapshot, "checkpoints")
    mlrun.end()
    return report


def selection_candidate(run_name: str, report: dict, checkpoint_path: Path) -> dict | None:
    if not checkpoint_path.is_file() or not report.get("history"):
        return None
    epoch = next((row for row in report["history"] if row["epoch"] == report.get("best_epoch")), None)
    if epoch is None:
        return None
    structural = epoch["structural_generation"]
    free = epoch["free_generation"]
    return {"run_name": run_name, "checkpoint": str(checkpoint_path.relative_to(ROOT)),
            "checkpoint_sha256": hash_file(checkpoint_path), "epoch": epoch["epoch"],
            "validation_loss": epoch["validation_loss"],
            "selection_score": epoch["selection_score"],
            "structural_acceptance_rate": structural["automatic_acceptance_rate"],
            "structural_semantic_proxies": {key: structural[key] for key in
                ("type_adherence_proxy_rate", "difficulty_adherence_proxy_rate", "context_overlap_proxy_rate",
                 "grammar_agreement_proxy_rate", "unique_texts")},
            "free_acceptance_rate": free["automatic_acceptance_rate"],
            "human_review_required": True}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true", help="Retoma cada experimento do checkpoint_latest.pt se compatível.")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA/GTX 1650 indisponível; treinamento neural foi bloqueado.")
    device = torch.device("cuda")
    if "GTX 1650" not in torch.cuda.get_device_name(0):
        print(json.dumps({"gpu_warning": torch.cuda.get_device_name(0)}), flush=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    tokenizer = V5ByteBPETokenizer.load(TOKENIZER_PATH)
    integrity = validate_preserved_inputs(tokenizer)
    train_rows, val_rows = read_train_validation()
    train_items = [validate_gold_row(row, tokenizer) for row in train_rows]
    val_items = [validate_gold_row(row, tokenizer) for row in val_rows]
    dev_rows = stratified_dev_sample(val_rows)
    row_by_id = {row["example_id"]: row for row in val_rows}
    dev_items = [next(item for item in val_items if item["row"]["example_id"] == row["example_id"])
                 for row in dev_rows]
    train_vocab = train_vocab_from_train(train_rows)
    train_input_tokens = sum(item["real_input_tokens"] for item in train_items)
    train_target_tokens = sum(item["target_tokens"] for item in train_items)
    train_characters = sum(item["target_characters"] for item in train_items)
    max_combined = max(item["combined_tokens"] for item in train_items + val_items)
    data_hash, checkpoint_hash, tokenizer_hash = hash_file(DATA_PATH), hash_file(CAROLINA), hash_file(TOKENIZER_PATH)
    previous_hash = hash_file(PREVIOUS_FROZEN)
    integrity.update({"previous_frozen_checkpoint_sha256": previous_hash,
                      "train_examples": len(train_items), "validation_examples": len(val_items),
                      "train_tokens_per_epoch": {"real_input_tokens_excluding_padding": train_input_tokens,
                          "response_target_tokens_including_FIM_EOS": train_target_tokens,
                          "target_characters_including_tags": train_characters,
                          "padding_tokens": "calculated from each effective batch during execution",
                          "max_combined_sequence_tokens": max_combined, "block_size": MAX_CONTEXT},
                      "dev_sample": [{"example_id": row["example_id"], "theme": row["theme"],
                                      "mission_type": row["mission_type"], "difficulty": row["difficulty"],
                                      "context_id": row["context_id"]} for row in dev_rows],
                      "test_split_loaded": False, "historical_frozen_result_0_of_14_preserved": True,
                      "training_started": False})
    atomic_json(OUTPUT / "input_integrity_and_token_accounting.json", integrity)
    mlrun0 = MLflowRun("QuestForgeAI_V5", "v58_input_integrity_and_token_accounting", enabled=True,
        tags={"stage": "v58_pretraining_integrity", "test_used": "false"})
    mlrun0.start({"gold_sha256": data_hash, "carolina_sha256": checkpoint_hash,
                  "tokenizer_sha256": tokenizer_hash, "train_examples": len(train_items),
                  "validation_examples": len(val_items), "train_input_tokens_per_epoch": train_input_tokens,
                  "train_target_tokens_per_epoch": train_target_tokens, "seed": SEED})
    mlrun0.log_dict(integrity, "integrity_and_token_accounting.json")
    mlrun0.end()

    # Baseline uses the same fixed validation-only sample for both decoding modes.
    prior_baseline_report = OUTPUT / "baseline_carolina" / "baseline_report.json"
    if args.resume and prior_baseline_report.is_file():
        baseline_report = json.loads(prior_baseline_report.read_text(encoding="utf-8"))
    else:
        model, _, _, _ = load(CAROLINA, map_location=device, restore_optimizer=False)
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        baseline_report = run_baseline(model, tokenizer, val_items, dev_items, train_vocab, device,
                                       integrity["carolina"], data_hash)
        del model
        torch.cuda.empty_cache()

    signal.signal(signal.SIGINT, stop_handler)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, stop_handler)
    reports = {}
    experiments = [
        ("v58_distillation_lr1e4_run02", 1e-4, MAX_EPOCHS, MIN_EPOCHS),
        ("v58_distillation_lr3e4_run03", 3e-4, MAX_EPOCHS, MIN_EPOCHS),
    ]
    for name, lr, maximum, minimum in experiments:
        if stop_requested():
            break
        reports[name] = run_experiment(name=name, learning_rate=lr, max_epochs=maximum,
            min_epochs=minimum, patience=PATIENCE, train_items=train_items,
            val_items=val_items, dev_items=dev_items, tokenizer=tokenizer,
            train_vocab=train_vocab, device=device, checkpoint_hash=checkpoint_hash,
            tokenizer_hash=tokenizer_hash, data_hash=data_hash, resume=args.resume)
        torch.cuda.empty_cache()
    if "v58_distillation_lr1e4_run02" in reports:
        run01 = register_run01(reports["v58_distillation_lr1e4_run02"],
            OUTPUT / "v58_distillation_lr1e4_run02" / "checkpoint_epoch_05.pt")
    else:
        run01 = {"registered": False, "reason": "LR 1e-4 did not finish or resume"}

    candidates = []
    for name in ("v58_distillation_lr1e4_run02", "v58_distillation_lr3e4_run03"):
        report = reports.get(name)
        if report:
            item = selection_candidate(name, report, OUTPUT / name / "checkpoint_best.pt")
            if item:
                candidates.append(item)
    baseline_candidate = {"run_name": "v58_carolina_baseline_dev",
        "checkpoint": str(CAROLINA.relative_to(ROOT)), "checkpoint_sha256": checkpoint_hash,
        "validation_loss": baseline_report["validation_loss"]["loss"],
        "structural_acceptance_rate": baseline_report["structural_generation"]["automatic_acceptance_rate"],
        "free_acceptance_rate": baseline_report["free_generation"]["automatic_acceptance_rate"],
        "selection_score": None, "human_review_required": True}
    candidates.append(baseline_candidate)
    # Trained candidates rank by the predeclared tuple; baseline remains a visible control.
    trained = [candidate for candidate in candidates if candidate["run_name"] != "v58_carolina_baseline_dev"]
    trained.sort(key=lambda item: (tuple(item["selection_score"]), -item["validation_loss"]), reverse=True)
    best_candidate = trained[0] if trained else None
    if best_candidate:
        source = ROOT / best_candidate["checkpoint"]
        shutil.copy2(source, OUTPUT / "checkpoint_candidate_best.pt")
        best_candidate["published_candidate_path"] = "artifacts/v5/mission_distillation/checkpoint_candidate_best.pt"
        best_candidate["published_candidate_sha256"] = hash_file(OUTPUT / "checkpoint_candidate_best.pt")
    result = {"stage": "V5.8 Etapa 3 neural supervised distillation",
              "integrity": integrity, "baseline_carolina": baseline_report,
              "run01_epoch5_snapshot": run01, "runs": reports,
              "candidate_comparison": candidates,
              "best_trained_checkpoint_candidate": best_candidate,
              "selection_rule": "validation-only lexicographic score: structural acceptance, type/difficulty/context/grammar proxies, within-sample uniqueness, free-decoding acceptance/context proxy, then lower target-only validation loss",
              "synthetic_validation_is_weakly_labeled": True,
              "test_rows_deserialized_for_split_filter": True,
              "test_example_content_used_for_training_or_selection": False,
              "historical_frozen_0_of_14_preserved": True,
              "training_started": True,
              "external_api_or_model_used": False,
              "architecture_or_tokenizer_changed": False,
              "limits": ["automatic proxies do not replace human review",
                         "validation set is synthetic and produced by the same engine family",
                         "unseen word forms are a vocabulary novelty proxy, not a confirmed pseudoword label",
                         "structural decoder fixes field tags and therefore does not measure unconstrained structural learning"]}
    atomic_json(OUTPUT / "comparison_report.json", result)
    atomic_json(REPORT_PATH, result)
    if best_candidate:
        final_mlrun = MLflowRun("QuestForgeAI_V5", "v58_distillation_candidate_comparison", enabled=True,
            tags={"stage": "v58_validation_only_checkpoint_comparison", "test_used_for_selection": "false"})
        final_mlrun.start({"gold_sha256": data_hash, "seed": SEED,
                           "selection_rule": result["selection_rule"],
                           "best_candidate": best_candidate["run_name"]})
        final_mlrun.log_dict(result, "comparison_report.json")
        final_mlrun.log_artifact(OUTPUT / "checkpoint_candidate_best.pt", "candidate")
        final_mlrun.end()
    print(json.dumps({"report": str(REPORT_PATH.relative_to(ROOT)),
                      "run_names": list(reports), "run01_snapshot": run01,
                      "best_candidate": best_candidate,
                      "test_rows_deserialized_for_split_filter": True,
                      "test_example_content_used_for_training_or_selection": False,
                      "preserved_checkpoint_hashes": {"carolina": hash_file(CAROLINA),
                          "previous_v5_frozen": hash_file(PREVIOUS_FROZEN),
                          "tokenizer": hash_file(TOKENIZER_PATH)}}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
