"""At most two supervised epochs from Run02, with validation-only selection."""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import torch
import torch.nn.functional as F

from backend.experiment_tracking import MLflowRun
from backend.training.v5_tokenizer import V5ByteBPETokenizer
from backend.v5_mission_runtime import generate_free_detailed, generate_structured_detailed, parse_and_validate, prompt_for
from scripts.prepare_v59_simplified_gold import OUT as GOLD_DIR
from scripts.train_v58_mission_distillation import (
    BETAS, GRAD_CLIP, MAX_CONTEXT, MICRO_BATCH, WEIGHT_DECAY,
    collate, evaluate_loss, generation_quality, make_optimizer,
    validate_gold_row,
)
from scripts.v5_checkpoint import load, save

SOURCE = ROOT / "dataset/gold/combinatorial/supervised_pairs.jsonl"
TOKENIZER_PATH = ROOT / "artifacts/v5/tokenizer/tokenizer.json"
START = ROOT / "artifacts/v5/mission_distillation/v58_distillation_lr1e4_run02/checkpoint_best.pt"
PAIRED_GENERATIONS = ROOT / "reports/v58_decoder_fix_generations_64.jsonl"
PAIRED_SUMMARY = ROOT / "reports/v58_decoder_fix_validation_64.json"
OUT = ROOT / "artifacts/v5/mission_simplification"
RUN_DIR = OUT / "run01_lr1e4_max2"
REPORT = OUT / "finetune_report.json"
STOP_FILE = ROOT / "STOP_TRAINING"
SEED = 5905001
LEARNING_RATE = 1e-4
EPOCHS = 2
EFFECTIVE_BATCH = 4
TEMPERATURE, TOP_K, REPETITION = 0.75, 40, 1.08
MAX_WALL_SECONDS = 30 * 60  # reserve time for paired generation, MLflow finalization and DVC push


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_validation_rows() -> list[dict]:
    rows = []
    with SOURCE.open("r", encoding="utf-8") as stream:
        for line in stream:
            if not re.search(r'"split"\s*:\s*"validation"', line):
                continue
            row = json.loads(line)
            if row.get("split") == "validation":
                rows.append(row)
    if len(rows) != 525:
        raise RuntimeError(f"Expected 525 validation records, got {len(rows)}")
    return rows


def load_paired_rows() -> tuple[list[dict], list[dict]]:
    records = [json.loads(line) for line in PAIRED_GENERATIONS.read_text(encoding="utf-8").splitlines() if line.strip()]
    baseline = [r for r in records if r.get("checkpoint") == "Run02_epoch01" and r.get("mode") == "free"]
    if len(baseline) != 64 or len({r["example_id"] for r in baseline}) != 64:
        raise RuntimeError("The fixed Run02/free 64-prompt baseline is unavailable or malformed")
    summary = json.loads(PAIRED_SUMMARY.read_text(encoding="utf-8"))
    if summary.get("test_rows_loaded") != 0 or summary.get("selected") != 64:
        raise RuntimeError("The paired evaluation manifest does not confirm 64 validation prompts and zero test rows")
    return records, baseline


def aggregate_quality(samples: list[dict]) -> dict:
    n = max(1, len(samples))
    quality = [s["quality_proxies"] for s in samples]
    result = {
        "n": len(samples),
        "schema_complete": sum(bool(q["schema_complete"]) for q in quality),
        "automatic_accepted": sum(bool(q["automatic_accept"]) for q in quality),
        "type_adherence_proxy": sum(bool(q["type_adherence_proxy"]) for q in quality),
        "difficulty_adherence_proxy": sum(bool(q["difficulty_adherence_proxy"]) for q in quality),
        "context_overlap_proxy": sum(bool(q["context_overlap_proxy"]) for q in quality),
        "grammar_agreement_proxy": sum(bool(q["agreement_heuristic_ok"]) for q in quality),
        "repeated_word_heuristic": sum(bool(q["repeated_word_heuristic"]) for q in quality),
        "unique_texts": len({re.sub(r"\s+", " ", s["raw"].casefold()).strip() for s in samples}),
        "mean_latency_seconds": sum(float(s["latency_seconds"]) for s in samples) / n,
        "bureaucratic_sentence_occurrences": sum(int(s["bureaucratic_sentence_occurrences"]) for s in samples),
        "possible_pseudoword_forms": sorted({w for q in quality for w in q["out_of_train_vocab_word_forms_proxy"]}),
    }
    result["exact_repeat_rate"] = 1.0 - result["unique_texts"] / n
    return result


def load_eval_items(val_rows: list[dict], tokenizer: V5ByteBPETokenizer, sample_ids: set[str]) -> dict[str, dict]:
    by_id = {}
    for row in val_rows:
        if row["example_id"] in sample_ids:
            by_id[row["example_id"]] = validate_gold_row(row, tokenizer)
    if set(by_id) != sample_ids:
        raise RuntimeError("One or more of the frozen 64 prompts is not part of validation")
    return by_id


def sample_metrics(raw: str, termination: str, record: dict, gold_row: dict, train_vocab: set[str]) -> dict:
    check = parse_and_validate(raw, record["theme"], record["mission_type"], record["difficulty"],
                               termination_reason=termination, context_in=record["context_in"])
    proxy_row = dict(gold_row)
    proxy_row["context_in"] = "[CONTEXTO_IN] " + record["context_in"]
    quality = generation_quality(raw, check, proxy_row, train_vocab)
    # These repetitions are standard boilerplate removed from the derivative targets.
    folded = fold_text(raw)
    boilerplate_markers = (
        "o plano prev", "se a evid", "se as refer", "sem cobertura confirmada",
        "sem uma salvaguarda verificada", "sem a compara", "sem aprova",
        "as condi", "uma fonte principal dispon",
    )
    return {"quality_proxies": quality, "accepted": check["accepted"],
            "errors": check["errors"], "schema_complete": check["schema_complete"],
            "bureaucratic_sentence_occurrences": sum(folded.count(folded_marker) for folded_marker in boilerplate_markers)}


def fold_text(text: str) -> str:
    import unicodedata
    value = unicodedata.normalize("NFD", text.casefold())
    return "".join(c for c in value if unicodedata.category(c) != "Mn")


def main() -> None:
    started_all = time.monotonic()
    if STOP_FILE.exists():
        raise RuntimeError("STOP_TRAINING exists before run start; refusing to train")
    if not torch.cuda.is_available() or "GTX 1650" not in torch.cuda.get_device_name(0):
        raise RuntimeError("This run requires the available GTX 1650; CPU fallback is disabled")
    device = torch.device("cuda")
    tokenizer = V5ByteBPETokenizer.load(TOKENIZER_PATH)
    model, checkpoint_tokenizer, _, payload = load(START, map_location=device, restore_optimizer=False)
    if tokenizer.to_state() != checkpoint_tokenizer.to_state():
        raise RuntimeError("Run02 checkpoint tokenizer differs from the frozen V5 tokenizer")
    if sum(p.numel() for p in model.parameters()) != 6_975_488 or model.dropout_rate != 0.1:
        raise RuntimeError("Frozen model architecture/dropout contract mismatch")
    original_checkpoint_sha = sha256(START)
    tokenizer_hash = sha256(TOKENIZER_PATH)
    source_hash = sha256(SOURCE)
    gold_path = GOLD_DIR / "train_simplified.jsonl"
    gold_hash = sha256(gold_path)

    train_rows = [json.loads(line) for line in gold_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not train_rows or any(row.get("split") != "train" for row in train_rows):
        raise RuntimeError("Derived Gold contains empty or non-train rows")
    tokenizer_items = [validate_gold_row(row, tokenizer) for row in train_rows]
    val_rows = load_validation_rows()
    val_items = [validate_gold_row(row, tokenizer) for row in val_rows]
    fixed_records, baseline_records = load_paired_rows()
    sample_ids = {r["example_id"] for r in baseline_records}
    eval_by_id = load_eval_items(val_rows, tokenizer, sample_ids)
    train_vocab = set()
    for row in train_rows:
        train_vocab.update(fold_text(word) for word in re.findall(r"[A-Za-zÀ-ÿ]{2,}", row["target"].casefold()))
    optimizer = make_optimizer(model, LEARNING_RATE)
    baseline_index = {r["example_id"]: r for r in baseline_records}
    val_index = {r["row"]["example_id"]: r for r in val_items}
    eight_ids = [r["example_id"] for r in baseline_records[:8]]
    fixed_by_key = {(r["example_id"], r["mode"]): r for r in fixed_records
                    if r.get("checkpoint") == "Run02_epoch01"}

    def score_samples(samples: list[dict]) -> dict:
        quality = aggregate_quality(samples)
        # Keep the same validation tuple used by the V5.8 experiment for epoch selection.
        return (quality["automatic_accepted"] / max(1, quality["n"]),
                quality["type_adherence_proxy"] / max(1, quality["n"]),
                quality["difficulty_adherence_proxy"] / max(1, quality["n"]),
                quality["context_overlap_proxy"] / max(1, quality["n"]),
                quality["grammar_agreement_proxy"] / max(1, quality["n"]),
                1.0 - quality["exact_repeat_rate"])

    def evaluate_paired(model_to_eval, records: list[dict], ids: list[str], *, do_structural: bool) -> dict:
        samples_by_mode = {"free": [], "structural": []} if do_structural else {"free": []}
        for record in records:
            if record["example_id"] not in set(ids):
                continue
            gold_row = val_index[record["example_id"]]["row"]
            prompt = record.get("prompt") or prompt_for(record["theme"], record["mission_type"],
                record["difficulty"], record["context_in"])
            modes = ("free", "structural") if do_structural else ("free",)
            for mode in modes:
                t0 = time.perf_counter()
                decoder = generate_free_detailed if mode == "free" else generate_structured_detailed
                out = decoder(model_to_eval, tokenizer, prompt, seed=int(record["seed"]),
                    temperature=TEMPERATURE, top_k=TOP_K, repetition=REPETITION)
                latency = time.perf_counter() - t0
                measured = sample_metrics(out["raw"], out["termination_reason"], record, gold_row, train_vocab)
                samples_by_mode[mode].append({"example_id": record["example_id"], "seed": record["seed"],
                    "mode": mode, "raw": out["raw"], "tokens": out["tokens"],
                    "termination_reason": out["termination_reason"], "latency_seconds": latency,
                    "quality_proxies": measured["quality_proxies"], "accepted": measured["accepted"],
                    "errors": measured["errors"], "schema_complete": measured["schema_complete"],
                    "bureaucratic_sentence_occurrences": measured["bureaucratic_sentence_occurrences"]})
        return {mode: aggregate_quality(samples) for mode, samples in samples_by_mode.items()}, samples_by_mode

    baseline_8_free = []
    baseline_8_struct = []
    for example_id in eight_ids:
        gold_row = val_index[example_id]["row"]
        for mode, store in (("free", baseline_8_free), ("structural", baseline_8_struct)):
            record = fixed_by_key[(example_id, mode)]
            measured = sample_metrics(record["raw"], record["termination_reason"], record, gold_row, train_vocab)
            store.append({"example_id": example_id, "seed": record["seed"], "mode": mode,
                "raw": record["raw"], "latency_seconds": record["latency_seconds"],
                **measured})
    baseline_loss = evaluate_loss(model, val_items, tokenizer.special_ids["[PAD]"], device)
    baseline_dev = {"free": aggregate_quality(baseline_8_free), "structural": aggregate_quality(baseline_8_struct)}
    baseline_score = (baseline_dev["structural"]["automatic_accepted"] / 8,
        baseline_dev["structural"]["type_adherence_proxy"] / 8,
        baseline_dev["structural"]["difficulty_adherence_proxy"] / 8,
        baseline_dev["structural"]["context_overlap_proxy"] / 8,
        baseline_dev["structural"]["grammar_agreement_proxy"] / 8,
        1 - baseline_dev["structural"]["exact_repeat_rate"],
        baseline_dev["free"]["automatic_accepted"] / 8,
        baseline_dev["free"]["context_overlap_proxy"] / 8,
        -baseline_loss["loss"])

    params = {"learning_rate": LEARNING_RATE, "epochs_cap": EPOCHS, "optimizer": "AdamW",
        "betas": list(BETAS), "weight_decay": WEIGHT_DECAY, "effective_batch_size": EFFECTIVE_BATCH,
        "micro_batch_size": MICRO_BATCH, "gradient_clip": GRAD_CLIP, "precision": "FP32",
        "dropout": 0.1, "block_size": MAX_CONTEXT, "loss": "response tokens only", "seed": SEED,
        "starting_checkpoint": str(START.relative_to(ROOT)), "starting_checkpoint_sha256": original_checkpoint_sha,
        "tokenizer_sha256": tokenizer_hash, "original_gold_sha256": source_hash,
        "simplified_gold_sha256": gold_hash, "simplified_train_examples": len(tokenizer_items),
        "validation_examples": len(val_items), "paired_prompts": 64,
        "paired_generation": {"temperature": TEMPERATURE, "top_k": TOP_K, "repetition_penalty": REPETITION,
                              "modes": ["free"], "same_seeds": True},
        "max_wall_seconds": MAX_WALL_SECONDS, "test_split_deserialized": False}
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    resume_latest = RUN_DIR / "checkpoint_latest.pt"
    is_resume = resume_latest.is_file()
    mlrun = MLflowRun("QuestForgeAI_V5", "v59_deletion_finetune_from_run02_max2" + ("_resume" if is_resume else ""), enabled=True,
        tags={"phase": "V5.9 Phase 5", "starting_checkpoint": "Run02 epoch 1",
              "external_models": "false", "test_used_for_selection": "false",
              "gold_transform": "deletion_only", "candidate_mode": "experimental",
              "continuation_after_saved_epoch": str(is_resume).lower()})
    mlrun.start(params)
    mlrun.log_dict({"baseline_validation_loss": baseline_loss, "baseline_8_prompt_score": list(baseline_score),
        "baseline_64_run02_free": aggregate_quality([{
            "example_id": r["example_id"], "seed": r["seed"], "raw": r["raw"],
            "latency_seconds": r["latency_seconds"], "quality_proxies": sample_metrics(
                r["raw"], r["termination_reason"], r, val_index[r["example_id"]]["row"], train_vocab)["quality_proxies"],
            "bureaucratic_sentence_occurrences": sample_metrics(r["raw"], r["termination_reason"], r,
                val_index[r["example_id"]]["row"], train_vocab)["bureaucratic_sentence_occurrences"]} for r in baseline_records])},
        "baseline_and_protocol.json")

    random_seed = SEED
    random.seed(random_seed)
    torch.manual_seed(random_seed)
    torch.cuda.manual_seed_all(random_seed)
    history = []
    best_score = None
    best_epoch = None
    best_path = RUN_DIR / "checkpoint_best.pt"
    latest_path = RUN_DIR / "checkpoint_latest.pt"
    start_epoch = 1
    step = 0
    if is_resume:
        model, resumed_tokenizer, optimizer, resume_payload = load(latest_path, map_location=device, restore_optimizer=True)
        if resumed_tokenizer.to_state() != tokenizer.to_state():
            raise RuntimeError("Saved partial-run checkpoint tokenizer mismatch")
        if resume_payload.get("config", {}).get("simplified_gold_sha256") != gold_hash:
            raise RuntimeError("Saved partial-run checkpoint was trained on different simplified Gold")
        history = list(resume_payload.get("history", []))
        state = resume_payload.get("training_state", {})
        start_epoch = int(state.get("epoch", len(history))) + 1
        step = int(resume_payload.get("step", 0))
        best_epoch = max((int(item["epoch"]) for item in history if item.get("improved")), default=None)
        best_record = next((item for item in history if item.get("epoch") == best_epoch), None)
        best_score = tuple(best_record["selection_score"]) if best_record else None
        if start_epoch > EPOCHS:
            raise RuntimeError("Saved run already reached the two-epoch limit; refusing another training pass")
    completed = True
    try:
        for epoch in range(start_epoch, EPOCHS + 1):
            epoch_start = time.monotonic()
            model.train()
            order = list(range(len(tokenizer_items)))
            random.Random(SEED + epoch).shuffle(order)
            total_nll = total_tokens = total_input = total_padding = 0
            for offset in range(0, len(order), EFFECTIVE_BATCH):
                if STOP_FILE.exists() or time.monotonic() - started_all > MAX_WALL_SECONDS:
                    completed = False
                    break
                group = [tokenizer_items[i] for i in order[offset:offset + EFFECTIVE_BATCH]]
                target_count = sum(len(item["target_ids"]) for item in group)
                optimizer.zero_grad(set_to_none=True)
                for begin in range(0, len(group), MICRO_BATCH):
                    mini = group[begin:begin + MICRO_BATCH]
                    x, y, mask = collate(mini, tokenizer.special_ids["[PAD]"], device)
                    _, loss = model(x, targets=y, attention_mask=mask)
                    if loss is None or not torch.isfinite(loss):
                        raise RuntimeError("non_finite_training_loss")
                    count = int(y.ne(-100).sum().item())
                    (loss * (count / max(1, target_count))).backward()
                    total_nll += float(loss.detach().item()) * count
                    total_tokens += count
                    total_input += sum(len(item["x"]) for item in mini)
                    total_padding += int(mask.numel() - mask.sum().item())
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                if not torch.isfinite(grad_norm):
                    raise RuntimeError("non_finite_gradient_norm")
                optimizer.step()
                step += 1
            if not completed:
                break
            torch.cuda.synchronize(device)
            val_loss = evaluate_loss(model, val_items, tokenizer.special_ids["[PAD]"], device)
            model.eval()
            proxy_records = [{**baseline_index[eid], "mode": "free"} for eid in eight_ids]
            generation = {"free": [], "structural": []}
            for record in proxy_records:
                row = val_index[record["example_id"]]["row"]
                prompt = record.get("prompt") or prompt_for(record["theme"], record["mission_type"],
                    record["difficulty"], record["context_in"])
                for mode, decoder in (("free", generate_free_detailed), ("structural", generate_structured_detailed)):
                    out = decoder(model, tokenizer, prompt, seed=int(record["seed"]),
                        temperature=TEMPERATURE, top_k=TOP_K, repetition=REPETITION)
                    q = sample_metrics(out["raw"], out["termination_reason"], record, row, train_vocab)
                    generation[mode].append({"example_id": record["example_id"], "seed": record["seed"],
                        "mode": mode, "raw": out["raw"], "tokens": out["tokens"],
                        "termination_reason": out["termination_reason"], "latency_seconds": 0.0, **q})
            free_q, structural_q = aggregate_quality(generation["free"]), aggregate_quality(generation["structural"])
            score = (structural_q["automatic_accepted"] / 8,
                     structural_q["type_adherence_proxy"] / 8,
                     structural_q["difficulty_adherence_proxy"] / 8,
                     structural_q["context_overlap_proxy"] / 8,
                     structural_q["grammar_agreement_proxy"] / 8,
                     1.0 - structural_q["exact_repeat_rate"],
                     free_q["automatic_accepted"] / 8,
                     free_q["context_overlap_proxy"] / 8,
                     -val_loss["loss"])
            improved = best_score is None or score > best_score
            if improved:
                best_score, best_epoch = score, epoch
            epoch_seconds = time.monotonic() - epoch_start
            record = {"epoch": epoch, "step": step, "train_loss": total_nll / max(1, total_tokens),
                "train_response_tokens": total_tokens, "train_input_tokens": total_input,
                "train_padding_tokens": total_padding, "validation_loss": val_loss["loss"],
                "validation_perplexity": val_loss["perplexity"], "validation_bpc": val_loss["bits_per_character_target"],
                "free_8": free_q, "structural_8": structural_q, "selection_score": list(score),
                "improved": improved, "elapsed_seconds": epoch_seconds,
                "cuda_peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 1024**2,
                "cuda_peak_reserved_mib": torch.cuda.max_memory_reserved(device) / 1024**2}
            history.append(record)
            state = {"epoch": epoch, "seed": SEED, "train_examples": len(tokenizer_items),
                     "start_sha256": original_checkpoint_sha, "gold_sha256": gold_hash}
            save(latest_path, model, optimizer, step=step, config={**params, "epoch": epoch},
                 tokenizer=tokenizer, history=history, elapsed_seconds=time.monotonic() - started_all,
                 training_state=state)
            if improved:
                save(best_path, model, optimizer, step=step, config={**params, "epoch": epoch},
                     tokenizer=tokenizer, history=history, elapsed_seconds=time.monotonic() - started_all,
                     training_state=state)
            mlrun.log_metrics({"train_loss": record["train_loss"], "validation_loss": val_loss["loss"],
                "validation_perplexity": val_loss["perplexity"], "validation_bpc": val_loss["bits_per_character_target"],
                "train_response_tokens": total_tokens, "free_8_accepted": free_q["automatic_accepted"],
                "structural_8_accepted": structural_q["automatic_accepted"],
                "cuda_peak_allocated_mib": record["cuda_peak_allocated_mib"]}, step=epoch)
            mlrun.log_dict({"free": generation["free"], "structural": generation["structural"]},
                           f"epoch_{epoch:02d}_8_prompt_generations.json")
            print(json.dumps({"epoch": epoch, "step": step, "train_loss": record["train_loss"],
                "validation_loss": val_loss["loss"], "free_8_accepted": free_q["automatic_accepted"],
                "structural_8_accepted": structural_q["automatic_accepted"],
                "elapsed_seconds": epoch_seconds, "elapsed_total": time.monotonic()-started_all}), flush=True)

        if not best_path.is_file():
            raise RuntimeError("No complete training epoch produced a candidate checkpoint")
        model, tokenizer2, _, best_payload = load(best_path, map_location=device, restore_optimizer=False)
        if tokenizer2.to_state() != tokenizer.to_state():
            raise RuntimeError("Candidate checkpoint tokenizer mismatch")
        val_index = {r["row"]["example_id"]: r for r in val_items}
        paired_quality, paired_raw = evaluate_paired(model, baseline_records, list(sample_ids), do_structural=False)
        candidate_samples = paired_raw["free"]
        baseline_samples = []
        for record in baseline_records:
            measured = sample_metrics(record["raw"], record["termination_reason"], record,
                                      val_index[record["example_id"]]["row"], train_vocab)
            baseline_samples.append({"example_id": record["example_id"], "seed": record["seed"],
                "raw": record["raw"], "latency_seconds": record["latency_seconds"],
                **measured})
        baseline64 = aggregate_quality(baseline_samples)
        candidate64 = paired_quality["free"]
        checks = {
            "automatic_acceptance_strictly_improved": candidate64["automatic_accepted"] > baseline64["automatic_accepted"],
            "schema_completion_not_regressed": candidate64["schema_complete"] >= baseline64["schema_complete"],
            "context_overlap_not_regressed": candidate64["context_overlap_proxy"] >= baseline64["context_overlap_proxy"],
            "type_adherence_not_regressed": candidate64["type_adherence_proxy"] >= baseline64["type_adherence_proxy"],
            "difficulty_adherence_not_regressed": candidate64["difficulty_adherence_proxy"] >= baseline64["difficulty_adherence_proxy"],
            "unique_texts_not_regressed": candidate64["unique_texts"] >= baseline64["unique_texts"],
            "bureaucratic_phrases_reduced": candidate64["bureaucratic_sentence_occurrences"] < baseline64["bureaucratic_sentence_occurrences"],
        }
        candidate_selected = all(checks.values())
        if candidate_selected:
            selected_path = OUT / "checkpoint_selected_candidate.pt"
            shutil.copy2(best_path, selected_path)
        else:
            selected_path = None
        result = {"status": "completed" if completed else "stopped_before_two_epochs",
            "device": torch.cuda.get_device_name(0), "epochs_cap": EPOCHS,
            "completed_epochs": len(history), "elapsed_seconds": time.monotonic() - started_all,
            "starting_checkpoint": str(START.relative_to(ROOT)), "starting_checkpoint_sha256": original_checkpoint_sha,
            "starting_checkpoint_unchanged_sha256": sha256(START), "tokenizer_sha256": tokenizer_hash,
            "source_gold_sha256": source_hash, "simplified_gold_sha256": gold_hash,
            "simplified_train_examples": len(tokenizer_items), "validation_examples": len(val_items),
            "test_split_deserialized": False, "best_epoch_by_existing_validation_tuple": best_epoch,
            "training_seed": SEED,
            "baseline_validation_loss": baseline_loss, "history": history,
            "paired_protocol": "same 64 validation prompts, prompt strings and seeds as Run02/free in Etapa 4.1",
            "baseline_run02_free": baseline64, "candidate_free": candidate64,
            "selection_checks": checks, "candidate_selected": candidate_selected,
            "selected_checkpoint": str(selected_path.relative_to(ROOT)) if selected_path else None,
            "official_api_default_changed": False, "limitations": [
                "synthetic engine-derived targets are weak supervision",
                "automatic quality indicators are proxies and do not replace human review",
                "the 64-prompt sample is validation, not an independent human-quality test",
                "model was not promoted to the official API mode"]}
        (OUT / "finetune_report.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        mlrun.log_metrics({f"paired_baseline_{k}": v for k, v in baseline64.items() if isinstance(v, (int, float))})
        mlrun.log_metrics({f"paired_candidate_{k}": v for k, v in candidate64.items() if isinstance(v, (int, float))})
        mlrun.log_dict(result, "final_evaluation_and_selection.json")
        mlrun.log_dict({"baseline": baseline_samples, "candidate": candidate_samples}, "paired_64_raw_generations.json")
        mlrun.log_artifact(GOLD_DIR / "train_simplified.jsonl", "data")
        mlrun.log_artifact(GOLD_DIR / "preparation_report.json", "data")
        mlrun.log_artifact(best_path, "candidate")
        if selected_path:
            mlrun.log_artifact(selected_path, "selected")
        mlrun.end()
        print(json.dumps({"status": result["status"], "epochs": len(history),
            "elapsed_seconds": result["elapsed_seconds"], "baseline": baseline64,
            "candidate": candidate64, "selection_checks": checks,
            "candidate_selected": candidate_selected,
            "best_checkpoint": str(best_path.relative_to(ROOT)),
            "selected_checkpoint": result["selected_checkpoint"],
            "run02_unchanged": result["starting_checkpoint_sha256"] == result["starting_checkpoint_unchanged_sha256"]},
            ensure_ascii=True, indent=2), flush=True)
    except BaseException:
        mlrun.end("FAILED")
        raise


if __name__ == "__main__":
    main()
