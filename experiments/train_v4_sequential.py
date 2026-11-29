"""Resumable, offline V4 pretraining -> instruction tuning -> mission tuning.

Training data comes only from Etapa 17.5 train/validation artifacts. The 50
mission test records and all ClassiCC quarantine candidates are never opened.
"""

from __future__ import annotations

import argparse
from array import array
from dataclasses import asdict, dataclass
from datetime import datetime
import difflib
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import sys
import time
from typing import Iterable

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.generation.validation import validate_generated_quest
from backend.model.architecture_presets import V4_A
from backend.training.byte_bpe import ByteBPETokenizer
from backend.training.conditioned import encode_conditioned_example
from experiments.prepare_v4_corpora import resolve_pretraining_reference, surface_hash


PILOT_DIR = ROOT / "dataset/processed/v4/etapa_17_5_pilot_2026-11-29_20261129_124738"
TOKENIZER_PATH = ROOT / "artifacts/etapa_11_4_2026-11-26/tokenizer_bpe_4096.json"
TOKENIZER_SHA256 = hashlib.sha256(TOKENIZER_PATH.read_bytes()).hexdigest()
SOURCE_WEIGHTS = {"brazilian_literature": 0.40, "wikipedia_pt": 0.30, "historinhas": 0.30}
FIM_ID = 264
MISSION_TAGS = ("TEMA", "DIFICULDADE", "TIPO", "TITULO", "CONTEXTO", "OBJETIVO", "OBSTACULO", "RECOMPENSA")


def training_data_fingerprint() -> str:
    """Fingerprint only consumed train/validation data; reserved tests are absent."""
    relative = [
        "pretraining_mixture.json",
        "pretraining/train_index.jsonl", "pretraining/validation_index.jsonl",
        "corpora/brazilian_literature/index.jsonl",
        "corpora/wikipedia_pt/train.jsonl", "corpora/wikipedia_pt/validation.jsonl",
        "corpora/historinhas/train.jsonl", "corpora/historinhas/validation.jsonl",
        "supervised/aya_general/train.jsonl", "supervised/aya_general/validation.jsonl",
        "supervised/historinhas_conditioned/train.jsonl", "supervised/historinhas_conditioned/validation.jsonl",
        "supervised/authored_missions/train.jsonl", "supervised/authored_missions/validation.jsonl",
    ]
    digest = hashlib.sha256()
    for item in relative:
        path = PILOT_DIR / item
        digest.update(item.encode("utf-8") + b"\0")
        if not path.exists():
            digest.update(b"MISSING\0")
            continue
        with path.open("rb") as file:
            while block := file.read(1024 * 1024):
                digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class Sample:
    token_ids: tuple[int, ...]
    prompt_tokens: int | None
    task: str
    record_id: str


@dataclass
class WindowPool:
    windows: list[Sample]
    source_tokens: dict[str, int]
    documents: dict[str, int]
    windows_by_group: dict[str, list[Sample]]


def load_tokenizer() -> ByteBPETokenizer:
    tok = ByteBPETokenizer.from_state(json.loads(TOKENIZER_PATH.read_text(encoding="utf-8")))
    if tok.vocab_size != 4096 or tok.special_ids.get("[FIM]") != FIM_ID or tok.decode(tok.encode("Missão — ação.")) != "Missão — ação.":
        raise RuntimeError("Snapshot byte-BPE 4096 incompatível")
    return tok


def _window_tokens(ids: list[int], block_size: int) -> Iterable[tuple[int, ...]]:
    """Chunk each document separately; one-token overlap preserves boundary transitions."""
    if len(ids) < 2:
        return
    start = 0
    while start < len(ids) - 1:
        end = min(start + block_size, len(ids))
        chunk = tuple(ids[start:end])
        if len(chunk) >= 2:
            yield chunk
        if end == len(ids):
            break
        start = end - 1


def _iter_pretraining_rows_fast(split: str):
    """Resolve sorted mixture refs with sequential file reads, not O(N^2) rescans."""
    index = PILOT_DIR / "pretraining" / f"{split}_index.jsonl"
    current_path = None
    current_file = None
    line_number = -1
    try:
        with index.open(encoding="utf-8") as refs:
            for raw_ref in refs:
                if not raw_ref.strip():
                    continue
                reference = json.loads(raw_ref)
                if reference["source"] == "brazilian_literature":
                    yield resolve_pretraining_reference(reference, ROOT)
                    continue
                source_path = (ROOT / reference["source_file"]).resolve()
                if ROOT.resolve() not in source_path.parents:
                    raise ValueError("Mixture source path escapes repository")
                if source_path != current_path:
                    if current_file:
                        current_file.close()
                    current_path = source_path
                    current_file = source_path.open(encoding="utf-8")
                    line_number = -1
                target_line = int(reference["line"])
                if target_line < line_number:
                    current_file.close()
                    current_file = source_path.open(encoding="utf-8")
                    line_number = -1
                while line_number < target_line:
                    raw_row = current_file.readline()
                    if not raw_row:
                        raise IndexError(f"Mixture line {target_line} missing in {source_path}")
                    line_number += 1
                row = json.loads(raw_row)
                if surface_hash(row.get("text", "")) != reference["normalized_sha256"]:
                    raise ValueError(f"Resolved text hash mismatch for {reference.get('record_id')}")
                yield row
    finally:
        if current_file:
            current_file.close()


def load_pretraining_pool(tok, split: str, block_size: int, max_documents_per_source: int | None = None) -> WindowPool:
    groups: dict[str, list[Sample]] = {source: [] for source in SOURCE_WEIGHTS}
    source_tokens = {source: 0 for source in SOURCE_WEIGHTS}
    documents = {source: 0 for source in SOURCE_WEIGHTS}
    for row in _iter_pretraining_rows_fast(split):
        source = row["source"]
        if source not in groups:
            raise ValueError(f"Fonte inesperada na mistura: {source}")
        if max_documents_per_source is not None and documents[source] >= max_documents_per_source:
            continue
        ids = tok.encode(row["text"])
        if len(ids) != int(row["questforge_tokens"]):
            raise ValueError(f"Contagem BPE divergiu para {row.get('id')}")
        source_tokens[source] += len(ids)
        documents[source] += 1
        for index, chunk in enumerate(_window_tokens(ids, block_size)):
            groups[source].append(Sample(chunk, None, source, f"{row.get('id')}:{index}"))
        if max_documents_per_source is not None and all(
            documents[name] >= max_documents_per_source for name in documents
        ):
            break
    if any(not windows for windows in groups.values()):
        raise ValueError(f"Split {split} não tem janelas em todas as fontes: {documents}")
    return WindowPool([sample for values in groups.values() for sample in values], source_tokens, documents, groups)


def _response_units(text: str) -> list[str]:
    # Preserve delimiters/whitespace and create candidate boundaries at sentence
    # endings first, then at clause punctuation for unusually long sentences.
    units = re.findall(r".*?(?:[.!?;:,]+(?:\s+|$)|$)", text, flags=re.DOTALL)
    units = [unit for unit in units if unit]
    if not units or "".join(units) != text:
        return [text]
    return units


def encode_supervised_record(row: dict, tok, block_size: int, task: str) -> tuple[list[Sample], str | None]:
    instruction = row.get("instruction")
    response = row.get("response")
    if not isinstance(instruction, str) or not instruction.strip() or not isinstance(response, str) or not response:
        return [], "empty_instruction_or_response"
    base_prompt = f"TASK={task}\nINSTRUCTION:\n{instruction}\nRESPONSE:\n"
    prompt_ids = tok.encode(base_prompt)
    answer_ids = tok.encode(response)
    if len(prompt_ids) + len(answer_ids) - 1 <= block_size:
        encoded = encode_conditioned_example(
            str(row.get("source_record", "unknown")), task, base_prompt, response, tok.encode, block_size
        )
        return [Sample(encoded.token_ids, encoded.prompt_tokens, task, encoded.record_id)], None

    # Keep the whole answer. Only split at sentence boundaries, repeat the actual
    # instruction and carry the previous sentence as continuation context.
    units = _response_units(response)
    chunks: list[tuple[str, str]] = []
    cursor = 0
    previous_context = ""
    while cursor < len(units):
        prefix = base_prompt if not chunks else base_prompt + "CONTINUATION CONTEXT:\n" + previous_context
        prefix_tokens = len(tok.encode(prefix))
        if prefix_tokens >= block_size and chunks:
            prefix = base_prompt + "CONTINUATION:\n"
            prefix_tokens = len(tok.encode(prefix))
        if prefix_tokens > block_size:
            return [], "prompt_exceeds_context"
        current = ""
        while cursor < len(units):
            candidate = current + units[cursor]
            if len(tok.encode(prefix)) + len(tok.encode(candidate)) - 1 > block_size:
                break
            current = candidate
            cursor += 1
        if not current:
            return [], "sentence_exceeds_context"
        chunks.append((prefix, current))
        previous_context = _response_units(current)[-1]
    if "".join(target for _, target in chunks) != response:
        raise AssertionError("A segmentação alterou texto-alvo supervisionado")
    samples = []
    record_id = str(row.get("source_record", "unknown"))
    for index, (prefix, target) in enumerate(chunks):
        encoded = encode_conditioned_example(f"{record_id}:{index}", task, prefix, target, tok.encode, block_size)
        samples.append(Sample(encoded.token_ids, encoded.prompt_tokens, task, encoded.record_id))
    return samples, None


def load_supervised_pool(tok, paths: list[Path], block_size: int, task: str, max_records: int | None = None) -> tuple[list[Sample], dict]:
    output: list[Sample] = []
    examined = accepted = segmented = 0
    rejected: dict[str, int] = {}
    for path in paths:
        with path.open(encoding="utf-8") as file:
            for line in file:
                row = json.loads(line)
                examined += 1
                if max_records is not None and examined > max_records:
                    break
                samples, reason = encode_supervised_record(row, tok, block_size, task)
                if reason:
                    rejected[reason] = rejected.get(reason, 0) + 1
                else:
                    accepted += 1
                    segmented += len(samples) > 1
                    output.extend(samples)
        if max_records is not None and examined > max_records:
            break
    return output, {"records_examined": min(examined, max_records) if max_records else examined,
                    "records_accepted": accepted, "training_segments": len(output),
                    "records_sentence_segmented": segmented, "rejected_explicitly": rejected}


def build_pretraining_batch(groups: dict[str, list[Sample]], batch_size: int, rng: random.Random,
                            device: torch.device, weights: dict[str, float] = SOURCE_WEIGHTS):
    names = [name for name, values in groups.items() if values]
    probs = [weights[name] for name in names]
    samples = [rng.choices(names, weights=probs, k=1)[0] for _ in range(batch_size)]
    samples = [rng.choice(groups[name]) for name in samples]
    return _collate(samples, device, supervised=False)


def build_supervised_batch(task_pools: dict[str, list[Sample]], batch_size: int, rng: random.Random,
                           device: torch.device, replay_pool: dict[str, list[Sample]] | None = None,
                           replay_probability: float = 0.0):
    task_names = [name for name, values in task_pools.items() if values]
    samples = []
    for _ in range(batch_size):
        if replay_pool and rng.random() < replay_probability:
            sources = [name for name, values in replay_pool.items() if values]
            source = rng.choice(sources)
            samples.append(rng.choice(replay_pool[source]))
        else:
            task = rng.choice(task_names)
            samples.append(rng.choice(task_pools[task]))
    return _collate(samples, device, supervised=True)


def _collate(samples: list[Sample], device: torch.device, supervised: bool):
    width = max(len(sample.token_ids) - 1 for sample in samples)
    inputs = torch.zeros((len(samples), width), dtype=torch.long)
    targets = torch.full((len(samples), width), -100, dtype=torch.long)
    for row, sample in enumerate(samples):
        ids = torch.tensor(sample.token_ids, dtype=torch.long)
        n = len(ids) - 1
        inputs[row, :n] = ids[:-1]
        targets[row, :n] = ids[1:]
        if supervised and sample.prompt_tokens is not None:
            targets[row, :max(0, sample.prompt_tokens - 1)] = -100
    if not (targets != -100).any():
        raise ValueError("Batch não tem tokens-alvo válidos")
    return inputs.to(device), targets.to(device), samples


def _evaluate(model, pools: dict[str, list[Sample]], device, batch_size: int, batches: int, seed: int,
              pretraining: bool, source_weights: dict[str, float] = SOURCE_WEIGHTS):
    model.eval()
    details = {}
    weighted_loss = weighted_count = 0.0
    with torch.no_grad():
        for group, samples in pools.items():
            if not samples:
                continue
            rng = random.Random(seed + sum(ord(ch) for ch in group))
            loss_sum = token_count = 0.0
            for _ in range(batches):
                if pretraining:
                    x, y, _ = build_pretraining_batch({group: samples}, batch_size, rng, device, {group: 1.0})
                else:
                    x, y, _ = _collate([rng.choice(samples) for _ in range(batch_size)], device, supervised=True)
                logits, _ = model(x)
                valid = y != -100
                loss = F.cross_entropy(logits.float().reshape(-1, model.vocab_size), y.reshape(-1), ignore_index=-100, reduction="sum")
                count = int(valid.sum().item())
                loss_sum += float(loss.item())
                token_count += count
            group_loss = loss_sum / max(1, token_count)
            details[group] = {"loss": group_loss, "tokens": int(token_count)}
            weight = source_weights.get(group, 1.0) if pretraining else 1.0
            weighted_loss += group_loss * weight
            weighted_count += weight
    model.train()
    return {"global_loss": weighted_loss / max(weighted_count, 1e-12), "groups": details}


def _scheduled_lr(step: int, total_updates: int, base_lr: float, warmup_fraction: float) -> float:
    warmup = max(1, int(total_updates * warmup_fraction))
    if step < warmup:
        return base_lr * max(1, step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total_updates - warmup))
    return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))


def _continued_lr(step: int, start_step: int, total_updates: int, start_lr: float, end_lr: float) -> float:
    """Cosine continuation from the restored LR; this path never repeats warmup."""
    span = max(1, total_updates - start_step)
    progress = min(1.0, max(0.0, (step - start_step) / span))
    return end_lr + 0.5 * (start_lr - end_lr) * (1.0 + math.cos(math.pi * progress))


def _update_limit(token_budget: int, tokens_seen: int, expected_tokens_per_update: float,
                  safety_factor: float, hard_update_cap: int, requested_limit: int = 0,
                  current_step: int = 0) -> int:
    """A generous independent update ceiling; target-token count remains the stop condition."""
    if requested_limit > 0:
        return min(int(requested_limit), int(hard_update_cap))
    remaining = max(0, int(token_budget) - int(tokens_seen))
    if remaining == 0:
        return int(current_step)
    updates_needed = math.ceil(remaining / max(1.0, expected_tokens_per_update) * safety_factor)
    return min(int(hard_update_cap), int(current_step) + max(1, updates_needed))


def _rng_state(sampler_rng: random.Random) -> dict:
    return {"python": random.getstate(), "sampler": sampler_rng.getstate(), "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def _restore_rng(state: dict, sampler_rng: random.Random) -> None:
    random.setstate(state["python"])
    sampler_rng.setstate(state["sampler"])
    torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and state.get("torch_cuda"):
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def _checkpoint_path(stage_dir: Path, stage: str, step: int, best: bool = False) -> Path:
    kind = "best" if best else "step"
    return stage_dir / "checkpoints" / f"{stage}_{kind}_{step:08d}.pt"


def _save_checkpoint(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Recusando sobrescrever checkpoint: {path}")
    temp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    try:
        torch.save(state, temp)
        with temp.open("rb+") as file:
            os.fsync(file.fileno())
        if path.exists():
            raise FileExistsError(f"Checkpoint apareceu durante salvamento: {path}")
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def _checkpoint_state(model, optimizer, scheduler, phase, step, tokens_seen, best_loss, best_step,
                      sampler_rng, config, parent_checkpoint, dataset_fingerprint, no_improve_evals,
                      schedule_metadata=None):
    return {
        "format": "questforge_v4_sequential_checkpoint",
        "format_version": 1,
        "phase": phase,
        "step": step,
        "tokens_seen": tokens_seen,
        "best_validation_loss": best_loss,
        "best_step": best_step,
        "no_improve_evals": no_improve_evals,
        "architecture": V4_A.to_dict(),
        "tokenizer_sha256": TOKENIZER_SHA256,
        "dataset_fingerprint": dataset_fingerprint,
        "tokenizer": json.loads(TOKENIZER_PATH.read_text(encoding="utf-8")),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "schedule_metadata": schedule_metadata or {},
        "rng_state": _rng_state(sampler_rng),
        "config": config,
        "parent_checkpoint": str(parent_checkpoint) if parent_checkpoint else None,
        "torch_version": torch.__version__,
    }


def _load_parent(path: Path, model, tok, dataset_fingerprint: str) -> None:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("format") != "questforge_v4_sequential_checkpoint":
        raise ValueError(f"Formato de checkpoint incompatível: {path}")
    if checkpoint.get("architecture") != V4_A.to_dict():
        raise ValueError("Checkpoint pai não corresponde ao preset V4-A/contexto 512")
    if checkpoint.get("tokenizer_sha256") != TOKENIZER_SHA256 or checkpoint.get("tokenizer", {}).get("vocab_size") != tok.vocab_size:
        raise ValueError("Tokenizer incompatível com checkpoint pai")
    if checkpoint.get("dataset_fingerprint") != dataset_fingerprint:
        raise ValueError("Dados preparados diferem do checkpoint pai; a fase foi bloqueada")
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)


def _latest_checkpoint(stage_dir: Path, stage: str) -> Path | None:
    files = list((stage_dir / "checkpoints").glob(f"{stage}_step_*.pt"))
    return max(files, key=lambda p: int(re.search(r"_(\d+)\.pt$", p.name).group(1))) if files else None


def _apply_checkpoint_retention(stage_dir: Path, phase: str, protected_paths: set[Path], keep_last: int) -> list[str]:
    """Prune only checkpoints created in this process; pre-existing files are immutable."""
    if keep_last <= 0:
        return []
    removed = []
    folder = stage_dir / "checkpoints"
    for kind in ("step", "best"):
        candidates = [p for p in folder.glob(f"{phase}_{kind}_*.pt") if p.resolve() not in protected_paths]
        candidates.sort(key=lambda p: int(re.search(r"_(\d+)\.pt$", p.name).group(1)), reverse=True)
        for path in candidates[keep_last:]:
            path.unlink()
            try:
                label = str(path.relative_to(ROOT)).replace("\\", "/")
            except ValueError:
                label = str(path)
            removed.append(label)
    return removed


def _read_jsonl(path: Path, limit: int | None = None) -> list[dict]:
    output = []
    with path.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                output.append(json.loads(line))
                if limit and len(output) >= limit:
                    break
    return output


def _measure_pool_tokens(groups: dict[str, list[Sample]]) -> int:
    return sum(sum(len(s.token_ids) - 1 - max(0, (s.prompt_tokens or 1) - 1) for s in values) for values in groups.values())


def _expected_target_tokens_per_update(pools: dict[str, list[Sample]], batch_size: int,
                                       accumulation_steps: int, replay_pool=None,
                                       replay_probability: float = 0.0) -> float:
    means = []
    for samples in pools.values():
        if samples:
            means.append(sum(len(s.token_ids) - 1 - max(0, (s.prompt_tokens or 1) - 1)
                             for s in samples) / len(samples))
    supervised_mean = sum(means) / max(1, len(means))
    if replay_pool and replay_probability:
        replay_means = [sum(len(s.token_ids) - 1 for s in values) / len(values)
                        for values in replay_pool.values() if values]
        replay_mean = sum(replay_means) / max(1, len(replay_means))
        supervised_mean = ((1.0 - replay_probability) * supervised_mean + replay_probability * replay_mean)
    return max(1.0, batch_size * accumulation_steps * supervised_mean)


def _progress_row(stage: str, step: int, tokens_seen: int, elapsed: float, loss: float,
                  lr: float, vram: int, checkpoint: str | None, extra: dict | None = None) -> dict:
    return {"timestamp": datetime.now().astimezone().isoformat(), "phase": stage, "step": step,
            "tokens_seen": tokens_seen, "loss": loss, "learning_rate": lr,
            "tokens_per_second": tokens_seen / max(elapsed, 1e-9),
            "peak_vram_bytes": vram, "checkpoint": checkpoint, **(extra or {})}


def _generate_response(model, tok, instruction: str, seed: int, max_new_tokens: int, device):
    prompt = f"TASK=authored_mission_generation\nINSTRUCTION:\n{instruction}\nRESPONSE:\n"
    ids = tok.encode(prompt)
    tensor = torch.tensor([ids], dtype=torch.long, device=device)
    generator = torch.Generator(device=device).manual_seed(seed)
    model.eval()
    with torch.no_grad():
        for _ in range(max_new_tokens):
            context = tensor[:, -model.block_size:]
            logits, _ = model(context)
            logits = logits[0, -1].float() / 0.8
            values, _ = torch.topk(logits, min(40, logits.numel()))
            logits[logits < values[-1]] = -torch.inf
            probs = torch.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, 1, generator=generator).view(1, 1)
            tensor = torch.cat((tensor, next_id), dim=1)
            if int(next_id.item()) == FIM_ID:
                break
    return tok.decode(tensor[0, len(ids):].tolist())


def _ngrams(text: str, n: int = 3) -> set[tuple[str, ...]]:
    words = re.findall(r"[\wÀ-ÿ]+", text.casefold())
    return {tuple(words[i:i+n]) for i in range(max(0, len(words)-n+1))}


def evaluate_mission_generations(model, tok, run_dir: Path, train_records: list[dict], val_records: list[dict],
                                sample_count: int, min_valid_rate: float, device):
    sample_count = min(sample_count, len(val_records))
    output_path = run_dir / "21_missions" / "evaluation" / "generations_raw.jsonl"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    records, valid = [], 0
    max_similarities = []
    requested_pattern = re.compile(r"Tema:\s*(.*?)\.\s*Tipo:\s*(.*?)\.\s*Dificuldade:\s*(.*?)(?:\.|$)", re.IGNORECASE)
    train_responses = [r["response"] for r in train_records]
    train_grams = [_ngrams(x) for x in train_responses]
    for index, row in enumerate(val_records[:sample_count]):
        raw = _generate_response(model, tok, row["instruction"], 2100 + index, 256, device)
        clean_for_validation = raw
        if "[FIM]" in clean_for_validation:
            clean_for_validation = clean_for_validation[:clean_for_validation.index("[FIM]") + len("[FIM]")]
        structure = validate_generated_quest(clean_for_validation)
        fields = structure.get("fields", {})
        requested = requested_pattern.search(row["instruction"])
        theme_match = bool(requested and fields.get("TEMA", "").strip() == requested.group(1).strip())
        type_match = bool(requested and fields.get("TIPO", "").strip() == requested.group(2).strip())
        difficulty_match = bool(requested and fields.get("DIFICULDADE", "").strip() == requested.group(3).strip())
        generated_grams = _ngrams(clean_for_validation)
        max_similarity = max((len(generated_grams & grams) / max(1, len(generated_grams | grams))
                              for grams in train_grams), default=0.0)
        max_similarities.append(max_similarity)
        valid += structure["valid"]
        record = {"record_id": row.get("source_record"), "seed": 2100 + index,
                  "instruction": row["instruction"], "raw_generation": raw,
                  "structure": structure, "theme_match": theme_match, "type_match": type_match,
                  "difficulty_match": difficulty_match, "max_training_trigram_jaccard": max_similarity}
        records.append(record)
    with output_path.open("w", encoding="utf-8", newline="\n") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
    valid_rate = valid / max(1, sample_count)
    return {"samples": sample_count, "complete_structural": valid,
            "complete_rate": valid_rate, "theme_match_rate": sum(r["theme_match"] for r in records) / max(1, sample_count),
            "type_match_rate": sum(r["type_match"] for r in records) / max(1, sample_count),
            "difficulty_match_rate": sum(r["difficulty_match"] for r in records) / max(1, sample_count),
            "mean_max_training_trigram_jaccard": sum(max_similarities) / max(1, len(max_similarities)),
            "distinct_raw_outputs": len({r["raw_generation"] for r in records}),
            "generation_quality_gate_passed": valid_rate >= min_valid_rate,
            "manual_coherence_review_required": True,
            "raw_outputs_path": str(output_path.relative_to(ROOT)).replace("\\", "/")}


def run_stage(*, phase: str, run_dir: Path, tok, device: torch.device, train_pools: dict,
              val_pools: dict, pool_kind: str, args, parent_checkpoint: Path | None,
              dataset_fingerprint: str,
              replay_pool: dict[str, list[Sample]] | None = None, replay_probability: float = 0.0,
              sample_count_for_approval: tuple[list[dict], list[dict]] | None = None,
              smoke: bool = False):
    phase_dir = run_dir / f"{phase}"
    phase_dir.mkdir(parents=True, exist_ok=True)
    protected_checkpoint_paths = {p.resolve() for p in (phase_dir / "checkpoints").glob("*.pt")}
    model = V4_A.build().to(device)
    if parent_checkpoint:
        _load_parent(parent_checkpoint, model, tok, dataset_fingerprint)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    if pool_kind == "pretraining":
        estimated_tokens_per_update = args.batch_size * args.block_size * args.accumulation_steps
    else:
        estimated_tokens_per_update = _expected_target_tokens_per_update(
            train_pools, args.batch_size, args.accumulation_steps, replay_pool, replay_probability
        )
    sampler_rng = random.Random(args.seed + sum(ord(ch) for ch in phase))
    step = tokens_seen = 0
    best_loss = float("inf")
    best_step = 0
    no_improve = 0
    baseline_eval = None
    latest = _latest_checkpoint(phase_dir, phase)
    resume_state = None
    restored_lrs = None
    if latest:
        if not args.resume:
            raise FileExistsError(f"Existing checkpoints for {phase}; use --resume or another --run-dir")
        # Keep CPU/CUDA RNG tensors on CPU; optimizer/model load_state_dict moves
        # their tensors to the active device without corrupting CPU RNG restore.
        resume_state = torch.load(latest, map_location="cpu", weights_only=False)
        if resume_state.get("tokenizer_sha256") != TOKENIZER_SHA256 or resume_state.get("architecture") != V4_A.to_dict():
            raise ValueError("Resume checkpoint architecture/tokenizer mismatch")
        if resume_state.get("dataset_fingerprint") != dataset_fingerprint:
            raise ValueError("Train/validation corpus changed since checkpoint; refusing resume")
        for field in ("learning_rate", "batch_size", "block_size", "accumulation_steps", "weight_decay", "grad_clip", "warmup_fraction", "seed"):
            if resume_state.get("config", {}).get(field) != vars(args).get(field):
                raise ValueError(f"Resume configuration changed for {field}; use another run-dir")
        model.load_state_dict(resume_state["model_state_dict"], strict=True)
        optimizer.load_state_dict(resume_state["optimizer_state_dict"])
        step = int(resume_state["step"])
        tokens_seen = int(resume_state["tokens_seen"])
        best_loss = float(resume_state["best_validation_loss"])
        best_step = int(resume_state["best_step"])
        no_improve = int(resume_state.get("no_improve_evals", 0))
        restored_lrs = [float(group["lr"]) for group in optimizer.param_groups]
        _restore_rng(resume_state["rng_state"], sampler_rng)
        parent_checkpoint = Path(resume_state["parent_checkpoint"]) if resume_state.get("parent_checkpoint") else parent_checkpoint

    total_updates = _update_limit(args.token_budget, tokens_seen, estimated_tokens_per_update,
                                  args.update_safety_factor, args.hard_update_cap,
                                  args.max_updates_per_phase, step)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda scheduler_step: _scheduled_lr(scheduler_step, total_updates, args.learning_rate, args.warmup_fraction) / args.learning_rate,
    )
    schedule_metadata = {"mode": "warmup_cosine", "total_updates": total_updates,
                         "warmup_fraction": args.warmup_fraction,
                         "update_safety_factor": args.update_safety_factor,
                         "hard_update_cap": args.hard_update_cap}
    if resume_state:
        scheduler.load_state_dict(resume_state["scheduler_state_dict"])
        if int(scheduler.last_epoch) != step:
            raise ValueError(f"Scheduler/update counter mismatch: {scheduler.last_epoch} != {step}")
        for group, lr in zip(optimizer.param_groups, restored_lrs):
            group["lr"] = lr
        scheduler._last_lr = list(restored_lrs)
        restored_lr = restored_lrs[0]
        scheduler_start_step = int(scheduler.last_epoch)
        scheduler_end_lr = min(restored_lr, args.learning_rate * 0.01)
        scheduler.lr_lambdas = [
            lambda current_step, start=scheduler_start_step, end_step=total_updates,
                   start_lr=restored_lr, end_lr=scheduler_end_lr, base=args.learning_rate:
                   _continued_lr(current_step, start, end_step, start_lr, end_lr) / base
            for _ in optimizer.param_groups
        ]
        schedule_metadata = {"mode": "resume_cosine_continuation", "start_step": scheduler_start_step,
                             "total_updates": total_updates, "start_lr": restored_lr,
                             "end_lr": scheduler_end_lr, "warmup_repeated": False,
                             "update_safety_factor": args.update_safety_factor,
                             "hard_update_cap": args.hard_update_cap}
        print(f"[{phase}] resume={latest} step={step} tokens={tokens_seen:,} lr={restored_lr:.8g} update_cap={total_updates}", flush=True)

    eval_batches = args.smoke_eval_batches if smoke else args.eval_batches
    baseline_eval = _evaluate(model, val_pools, device, args.batch_size, eval_batches,
                              args.seed + 900, pool_kind == "pretraining")
    if not math.isfinite(baseline_eval["global_loss"]):
        raise FloatingPointError(f"Validação inicial não finita em {phase}")
    if not math.isfinite(best_loss):
        best_loss = baseline_eval["global_loss"]
    metrics = {"phase": phase, "baseline_validation": baseline_eval,
               "training_pools": {k: len(v) for k, v in train_pools.items()},
               "validation_pools": {k: len(v) for k, v in val_pools.items()},
               "replay_probability": replay_probability, "max_tokens": args.token_budget,
               "max_updates": total_updates, "updates": step, "tokens_seen": tokens_seen,
               "best_validation_loss": best_loss, "best_step": best_step,
               "checkpoint_paths": [], "status": "running", "update_safety_factor": args.update_safety_factor,
               "hard_update_cap": args.hard_update_cap, "schedule": schedule_metadata}
    (phase_dir / "progress.jsonl").parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    stop_reason = ""
    last_losses = []
    torch.cuda.reset_peak_memory_stats(device) if device.type == "cuda" else None
    while tokens_seen < args.token_budget and step < total_updates:
        if args.max_seconds_per_phase and time.monotonic() - start >= args.max_seconds_per_phase:
            stop_reason = "max_seconds_per_phase"
            break
        if pool_kind == "pretraining":
            batch_fn = lambda: build_pretraining_batch(train_pools, args.batch_size, sampler_rng, device)
        else:
            batch_fn = lambda: build_supervised_batch(
                train_pools, args.batch_size, sampler_rng, device, replay_pool, replay_probability
            )
        optimizer.zero_grad(set_to_none=True)
        token_count = 0
        group_token_counts: dict[str, int] = {}
        losses = []
        for _ in range(args.accumulation_steps):
            x, y, samples = batch_fn()
            logits, _ = model(x)
            loss = F.cross_entropy(logits.float().reshape(-1, model.vocab_size), y.reshape(-1), ignore_index=-100)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Loss não finita em {phase}, update {step + 1}")
            (loss / args.accumulation_steps).backward()
            valid_tokens = int((y != -100).sum().item())
            token_count += valid_tokens
            for index, sample in enumerate(samples):
                group = sample.task
                count = int((y[index] != -100).sum().item())
                group_token_counts[group] = group_token_counts.get(group, 0) + count
            losses.append(float(loss.detach().item()))
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        if not torch.isfinite(grad_norm):
            raise FloatingPointError(f"Gradiente não finito em {phase}, update {step + 1}")
        optimizer.step()
        scheduler.step()
        if any(not torch.isfinite(parameter).all() for parameter in model.parameters()):
            raise FloatingPointError(f"Peso não finito após AdamW em {phase}, update {step + 1}")
        tokens_seen += token_count
        step += 1
        last_losses.extend(losses)
        lr = optimizer.param_groups[0]["lr"]
        vram = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
        should_eval = step % args.eval_every == 0 or tokens_seen >= args.token_budget or step >= total_updates
        validation = None
        if should_eval:
            validation = _evaluate(model, val_pools, device, args.batch_size, eval_batches,
                                   args.seed + 900, pool_kind == "pretraining")
            if not math.isfinite(validation["global_loss"]):
                raise FloatingPointError(f"Validação não finita em {phase}, update {step}")
            improved = validation["global_loss"] < best_loss - args.minimum_val_improvement
            if improved:
                best_loss, best_step, no_improve = validation["global_loss"], step, 0
            else:
                no_improve += 1
        save_path = None
        if step % args.checkpoint_every == 0 or should_eval and validation and validation["global_loss"] < best_loss + args.minimum_val_improvement:
            save_path = _checkpoint_path(phase_dir, phase, step)
            _save_checkpoint(save_path, _checkpoint_state(model, optimizer, scheduler, phase, step,
                tokens_seen, best_loss, best_step, sampler_rng, vars(args), parent_checkpoint, dataset_fingerprint,
                no_improve, schedule_metadata))
            metrics["checkpoint_paths"].append(str(save_path.relative_to(ROOT)).replace("\\", "/"))
            metrics.setdefault("retention_removed", []).extend(
                _apply_checkpoint_retention(phase_dir, phase, protected_checkpoint_paths, args.keep_last_checkpoints))
        if should_eval and validation and best_step == step and validation["global_loss"] <= best_loss + args.minimum_val_improvement:
            best_path = _checkpoint_path(phase_dir, phase, step, best=True)
            if not best_path.exists():
                _save_checkpoint(best_path, _checkpoint_state(model, optimizer, scheduler, phase, step,
                    tokens_seen, best_loss, best_step, sampler_rng, vars(args), parent_checkpoint, dataset_fingerprint,
                    no_improve, schedule_metadata))
                metrics["best_checkpoint"] = str(best_path.relative_to(ROOT)).replace("\\", "/")
                metrics.setdefault("retention_removed", []).extend(
                    _apply_checkpoint_retention(phase_dir, phase, protected_checkpoint_paths, args.keep_last_checkpoints))
        row = _progress_row(phase, step, tokens_seen, time.monotonic() - start,
                            sum(last_losses) / max(1, len(last_losses)), lr, vram,
                            str(save_path.relative_to(ROOT)) if save_path else None,
                            {"validation": validation, "grad_norm": float(grad_norm), "replay_probability": replay_probability,
                             "tokens_by_group_this_update": group_token_counts})
        with (phase_dir / "progress.jsonl").open("a", encoding="utf-8", newline="\n") as output:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(json.dumps(row, ensure_ascii=True), flush=True)
        last_losses.clear()
        if no_improve >= args.patience_evals and not smoke:
            print(f"[{phase}] interrupção por ausência de melhora em {no_improve} avaliações", flush=True)
            stop_reason = "validation_patience"
            break

    final_step_path = _checkpoint_path(phase_dir, phase, step)
    if step and not final_step_path.exists():
        _save_checkpoint(final_step_path, _checkpoint_state(model, optimizer, scheduler, phase, step,
            tokens_seen, best_loss, best_step, sampler_rng, vars(args), parent_checkpoint, dataset_fingerprint,
            no_improve, schedule_metadata))
        metrics["checkpoint_paths"].append(str(final_step_path.relative_to(ROOT)).replace("\\", "/"))
        metrics.setdefault("retention_removed", []).extend(
            _apply_checkpoint_retention(phase_dir, phase, protected_checkpoint_paths, args.keep_last_checkpoints))
    best_candidates = sorted((phase_dir / "checkpoints").glob(f"{phase}_best_*.pt"))
    best_checkpoint = max(best_candidates, key=lambda p: int(re.search(r"_(\d+)\.pt$", p.name).group(1))) if best_candidates else None
    budget_complete = tokens_seen >= args.token_budget
    metrics.update({"updates": step, "tokens_seen": tokens_seen, "best_validation_loss": best_loss,
                    "best_step": best_step, "final_validation": _evaluate(model, val_pools, device,
                    args.batch_size, eval_batches, args.seed + 99999, pool_kind == "pretraining"),
                    "elapsed_seconds": time.monotonic() - start, "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
                    "token_budget_complete": budget_complete,
                    "stop_reason": stop_reason or ("token_budget_complete" if budget_complete else
                        "max_updates_per_phase" if args.max_updates_per_phase and step >= args.max_updates_per_phase else
                        "hard_update_cap" if step >= args.hard_update_cap else "safety_update_estimate"),
                    "best_checkpoint": str(best_checkpoint.relative_to(ROOT)).replace("\\", "/") if best_checkpoint else None,
                    "status": "approved" if budget_complete and best_checkpoint and math.isfinite(best_loss) else "not_approved"})
    if smoke:
        metrics["status"] = "smoke_completed_no_promotion"
    if phase == "21_missions" and best_checkpoint and sample_count_for_approval:
        state = torch.load(best_checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state_dict"], strict=True)
        mission_eval = evaluate_mission_generations(model, tok, run_dir, *sample_count_for_approval,
                                                    args.mission_eval_samples, args.mission_min_valid_rate, device)
        metrics["mission_generation_evaluation"] = mission_eval
        if not mission_eval["generation_quality_gate_passed"]:
            metrics["status"] = "not_approved_generation_gate"
    (phase_dir / "phase_report.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return metrics, best_checkpoint, model


def _resolve_run_dir(path: Path) -> Path:
    out = path if path.is_absolute() else ROOT / path
    out = out.resolve()
    allowed = (ROOT / "artifacts").resolve()
    if allowed not in out.parents:
        raise ValueError("run-dir precisa ficar em artifacts/")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("all", "19_pretraining", "20_instruction", "21_missions"), default="all")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--pretrain-tokens", type=int, default=20_000_000)
    parser.add_argument("--instruction-tokens", type=int, default=2_000_000)
    parser.add_argument("--mission-tokens", type=int, default=600_000)
    parser.add_argument("--max-updates-per-phase", type=int, default=0)
    parser.add_argument("--update-safety-factor", type=float, default=2.0,
                        help="Folga sobre updates estimados por tokens-alvo para acomodar padding/masking")
    parser.add_argument("--hard-update-cap", type=int, default=50000,
                        help="Teto independente de seguranca em updates acumulados por fase")
    parser.add_argument("--keep-last-checkpoints", type=int, default=0,
                        help="Retem N checkpoints desta invocacao; 0 preserva todos; checkpoints preexistentes nunca sao removidos")
    parser.add_argument("--max-seconds-per-phase", type=float, default=0.0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--block-size", type=int, default=512)
    parser.add_argument("--accumulation-steps", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--instruction-learning-rate", type=float, default=1e-4)
    parser.add_argument("--mission-learning-rate", type=float, default=3e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--warmup-fraction", type=float, default=0.03)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--checkpoint-every", type=int, default=500)
    parser.add_argument("--eval-batches", type=int, default=20)
    parser.add_argument("--patience-evals", type=int, default=8)
    parser.add_argument("--minimum-val-improvement", type=float, default=1e-4)
    parser.add_argument("--instruction-replay", type=float, default=0.05)
    parser.add_argument("--mission-replay", type=float, default=0.05)
    parser.add_argument("--mission-eval-samples", type=int, default=12)
    parser.add_argument("--mission-min-valid-rate", type=float, default=0.75)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke-updates", type=int, default=4)
    parser.add_argument("--smoke-documents-per-source", type=int, default=4)
    parser.add_argument("--smoke-eval-batches", type=int, default=2)
    args = parser.parse_args()
    if args.block_size != 512:
        parser.error("Nesta etapa o checkpoint V4-A mantém contexto 512; outro contexto é outra arquitetura.")
    if args.smoke_only and args.phase != "19_pretraining":
        parser.error("--smoke-only executa apenas smoke test de pré-treino")
    if not torch.cuda.is_available() and args.device.startswith("cuda"):
        parser.error("CUDA indisponível; use --device cpu para execução lenta de depuração")
    if args.batch_size <= 0 or args.accumulation_steps <= 0:
        parser.error("batch-size e accumulation-steps devem ser positivos")
    if args.update_safety_factor < 1.0:
        parser.error("update-safety-factor must be >= 1.0")
    if args.hard_update_cap <= 0 or args.keep_last_checkpoints < 0 or args.max_updates_per_phase < 0:
        parser.error("update and retention limits must be non-negative; hard-update-cap must be positive")
    if args.max_seconds_per_phase < 0:
        parser.error("max-seconds-per-phase não pode ser negativo")
    if not 0.0 <= args.instruction_replay < 1 or not 0.0 <= args.mission_replay < 1:
        parser.error("proporções de replay devem estar em [0, 1)")

    run_dir = _resolve_run_dir(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    tok = load_tokenizer()
    data_fingerprint = training_data_fingerprint()
    config = {"architecture": V4_A.to_dict(), "tokenizer_sha256": TOKENIZER_SHA256,
              "train_validation_data_fingerprint": data_fingerprint,
              "device": str(device), "batch_size": args.batch_size,
              "effective_batch_size": args.batch_size * args.accumulation_steps,
              "block_size": args.block_size, "source_weights": SOURCE_WEIGHTS,
              "update_safety_factor": args.update_safety_factor, "hard_update_cap": args.hard_update_cap,
              "keep_last_checkpoints": args.keep_last_checkpoints,
              "pretrain_tokens": args.pretrain_tokens, "instruction_tokens": args.instruction_tokens,
              "mission_tokens": args.mission_tokens, "no_test_data": True,
              "classicc_excluded": True, "training_is_neural_not_symbolic_copy": True}
    (run_dir / "pipeline_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pipeline_results = []
    approved: dict[str, Path] = {}

    phases = [args.phase] if args.phase != "all" else ["19_pretraining", "20_instruction", "21_missions"]
    for phase in phases:
        if phase == "19_pretraining":
            max_docs = args.smoke_documents_per_source if args.smoke_only else None
            train = load_pretraining_pool(tok, "train", args.block_size, max_docs)
            valid = load_pretraining_pool(tok, "validation", args.block_size, max_docs)
            phase_args = argparse.Namespace(**{**vars(args), "learning_rate": args.learning_rate,
                "token_budget": (args.smoke_updates * args.batch_size * args.block_size * args.accumulation_steps) if args.smoke_only else args.pretrain_tokens,
                "max_updates_per_phase": args.smoke_updates if args.smoke_only else args.max_updates_per_phase})
            result, checkpoint, _ = run_stage(phase=phase, run_dir=run_dir, tok=tok, device=device,
                train_pools=train.windows_by_group, val_pools=valid.windows_by_group, pool_kind="pretraining",
                args=phase_args, parent_checkpoint=None, dataset_fingerprint=data_fingerprint, smoke=args.smoke_only)
        elif phase == "20_instruction":
            parent = approved.get("19_pretraining") or _best_approved(run_dir / "19_pretraining")
            if not parent:
                raise RuntimeError("Instruction tuning bloqueado: não há checkpoint de pré-treino aprovado")
            train_tasks, val_tasks, reports = _load_instruction_data(tok, args.block_size)
            pre = load_pretraining_pool(tok, "train", args.block_size)
            phase_args = argparse.Namespace(**{**vars(args), "learning_rate": args.instruction_learning_rate,
                "token_budget": args.instruction_tokens})
            result, checkpoint, _ = run_stage(phase=phase, run_dir=run_dir, tok=tok, device=device,
                train_pools=train_tasks, val_pools=val_tasks, pool_kind="supervised", args=phase_args,
                parent_checkpoint=parent, dataset_fingerprint=data_fingerprint, replay_pool=pre.windows_by_group,
                replay_probability=args.instruction_replay)
            result["preprocessing"] = reports
        else:
            parent = approved.get("20_instruction") or _best_approved(run_dir / "20_instruction")
            if not parent:
                raise RuntimeError("Especialização bloqueada: não há checkpoint de instruction tuning aprovado")
            mission_train_rows = _read_jsonl(PILOT_DIR / "supervised/authored_missions/train.jsonl")
            mission_val_rows = _read_jsonl(PILOT_DIR / "supervised/authored_missions/validation.jsonl")
            mission_train, train_report = _encode_records(mission_train_rows, tok, args.block_size, "authored_mission_generation")
            mission_val, val_report = _encode_records(mission_val_rows, tok, args.block_size, "authored_mission_generation")
            instruction_train, _, reports = _load_instruction_data(tok, args.block_size)
            phase_args = argparse.Namespace(**{**vars(args), "learning_rate": args.mission_learning_rate,
                "token_budget": args.mission_tokens})
            result, checkpoint, _ = run_stage(phase=phase, run_dir=run_dir, tok=tok, device=device,
                train_pools={"authored_mission_generation": mission_train},
                val_pools={"authored_mission_generation": mission_val}, pool_kind="supervised",
                args=phase_args, parent_checkpoint=parent, dataset_fingerprint=data_fingerprint, replay_pool=instruction_train,
                replay_probability=args.mission_replay,
                sample_count_for_approval=(mission_train_rows, mission_val_rows))
            result["preprocessing"] = {"mission_train": train_report, "mission_validation": val_report,
                                       "instruction_replay": reports,
                                       "mission_splits": {"train": len(mission_train_rows), "validation": len(mission_val_rows), "reserved_test_records_opened": 0}}

        pipeline_results.append(result)
        if result["status"] == "approved" and checkpoint:
            approved[phase] = checkpoint
        elif args.smoke_only:
            break
        else:
            (run_dir / "pipeline_report.json").write_text(json.dumps({"status": "stopped_checkpoint_not_approved", "completed_phases": pipeline_results}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(f"Pipeline interrompido após {phase}: status={result['status']}; próxima fase não iniciada.", flush=True)
            return 2

    status = "smoke_completed_no_promotion" if args.smoke_only else "completed" if len(pipeline_results) == 3 else "phase_completed"
    report = {"status": status, "config": config, "phases": pipeline_results,
              "reserved_mission_test_records_opened": 0, "aya_test_records_opened": 0,
              "classicc_rows_used": 0, "external_services": False,
              "generated_at": datetime.now().astimezone().isoformat()}
    (run_dir / "pipeline_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def _encode_records(rows: list[dict], tok, block_size: int, task: str):
    samples, rejected, rejected_examples = [], {}, []
    accepted_records = segmented = 0
    for row in rows:
        items, reason = encode_supervised_record(row, tok, block_size, task)
        if reason:
            rejected[reason] = rejected.get(reason, 0) + 1
            rejected_examples.append({"source_record": row.get("source_record"), "reason": reason})
        else:
            accepted_records += 1
            segmented += len(items) > 1
            samples.extend(items)
    return samples, {"records": len(rows), "accepted": accepted_records,
                     "segments": len(samples), "sentence_segmented_records": segmented,
                     "rejected_explicitly": rejected,
                     "rejected_examples": rejected_examples}


def _load_instruction_data(tok, block_size):
    base = PILOT_DIR / "supervised"
    aya_train, aya_report = _encode_records(_read_jsonl(base / "aya_general/train.jsonl"), tok, block_size, "general_instruction")
    aya_val, aya_val_report = _encode_records(_read_jsonl(base / "aya_general/validation.jsonl"), tok, block_size, "general_instruction")
    hist_train, hist_report = _encode_records(_read_jsonl(base / "historinhas_conditioned/train.jsonl"), tok, block_size, "conditioned_narrative_generation")
    hist_val, hist_val_report = _encode_records(_read_jsonl(base / "historinhas_conditioned/validation.jsonl"), tok, block_size, "conditioned_narrative_generation")
    train = {"general_instruction": aya_train, "conditioned_narrative_generation": hist_train}
    validation = {"general_instruction": aya_val, "conditioned_narrative_generation": hist_val}
    report = {"train": {"aya": aya_report, "historinhas": hist_report},
              "validation": {"aya": aya_val_report, "historinhas": hist_val_report},
              "loss_mask": "all instruction/prompt tokens masked; response tokens supervised",
              "test_splits_opened": 0}
    return train, validation, report


def _best_approved(phase_dir: Path) -> Path | None:
    report_path = phase_dir / "phase_report.json"
    if not report_path.exists():
        return None
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("status") != "approved" or not report.get("best_checkpoint"):
        return None
    checkpoint = ROOT / report["best_checkpoint"]
    return checkpoint if checkpoint.is_file() else None


if __name__ == "__main__":
    raise SystemExit(main())
