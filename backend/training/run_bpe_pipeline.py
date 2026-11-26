"""Local byte-BPE pretraining and mission specialization (no external models)."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import random
import sys
import time

import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.model import MiniGPT
from backend.training.byte_bpe import ByteBPETokenizer
from backend.training.checkpoint import capture_rng_state, load_checkpoint, restore_rng_state, save_checkpoint
from backend.training.config import TrainingConfig


RUN = "etapa_11_4_2026-11-26"
ARTIFACTS = PROJECT_ROOT / "artifacts" / RUN
CHECKPOINTS = PROJECT_ROOT / "checkpoints" / RUN
LITERATURE = PROJECT_ROOT / "dataset" / "external" / "brazilian_literature" / "processed"
BLOCK_SIZE = 256


def get_tokenizer():
    state = json.loads((ARTIFACTS / "tokenizer_bpe_4096.json").read_text(encoding="utf-8"))
    return ByteBPETokenizer.from_state(state)


def get_quest_splits(tokenizer):
    raw = (PROJECT_ROOT / "dataset" / "quests.txt").read_text(encoding="utf-8")
    quests = [part.strip() for part in raw.split("\n\n") if part.strip()]
    manifest = json.loads((PROJECT_ROOT / "dataset" / "splits_manifest.json").read_text(encoding="utf-8"))
    if len(quests) != len(manifest["records"]):
        raise ValueError("Dataset de missões e manifesto não correspondem.")
    selected = {"train": [], "validation": []}
    for row in manifest["records"]:
        if row["split"] in selected:
            selected[row["split"]].append(torch.tensor(tokenizer.encode(quests[row["index"]]), dtype=torch.int32))
    return selected


def get_literature_splits(tokenizer):
    manifest = json.loads((LITERATURE / "manifest.json").read_text(encoding="utf-8"))
    result = {"train": [], "validation": []}
    for work in manifest["works"]:
        text = (LITERATURE / work["processed_path"]).read_text(encoding="utf-8")
        result[work["split"]].append(torch.tensor(tokenizer.encode(text), dtype=torch.int32))
    return result


def sample_batch(documents, batch_size, block_size, generator, device, mission=False):
    weights = torch.tensor([max(1, len(doc) - 1) for doc in documents], dtype=torch.double)
    chosen = torch.multinomial(weights, batch_size, replacement=True, generator=generator).tolist()
    xs, ys, valid = [], [], 0
    for doc_index in chosen:
        doc = documents[doc_index]
        transitions = len(doc) - 1
        count = min(block_size, transitions)
        start = int(torch.randint(0, max(1, transitions - count + 1), (1,), generator=generator))
        x = torch.zeros(block_size, dtype=torch.long)
        y = torch.full((block_size,), -100, dtype=torch.long)
        x[:count] = doc[start:start+count].long()
        y[:count] = doc[start+1:start+count+1].long()
        if mission:
            try:
                title_tag = doc.tolist().index(259)  # [TITULO] structural ID in byte-BPE v1.
            except ValueError:
                raise ValueError("Registro de missão sem [TITULO] estrutural.")
            # Targets up to and including [TITULO] are prompt fields; supervise
            # only title/content/reward/FIM. The first title value is next token.
            masked = max(0, min(count, title_tag - start + 1))
            y[:masked] = -100
        xs.append(x); ys.append(y); valid += count
    return torch.stack(xs).to(device), torch.stack(ys).to(device), valid


def evaluate_documents(model, documents, block_size, batch_size, device, max_docs=None, mission=False):
    model.eval()
    docs = documents if max_docs is None else documents[:max_docs]
    chunks = []
    for doc in docs:
        title_tag = doc.tolist().index(259) if mission else -1
        for start in range(0, max(0, len(doc)-1), block_size):
            count = min(block_size, len(doc)-1-start)
            if count <= 0: continue
            x = doc[start:start+count].long()
            y = doc[start+1:start+count+1].long()
            if mission:
                masked = max(0, min(count, title_tag - start + 1))
                y[:masked] = -100
                if int((y != -100).sum()) == 0: continue
            chunks.append((x, y, count))
    total_loss, total_tokens = 0.0, 0
    with torch.inference_mode():
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i+batch_size]
            width = max(len(x) for x, _, _ in batch)
            xs = torch.zeros((len(batch), width), dtype=torch.long)
            ys = torch.full((len(batch), width), -100, dtype=torch.long)
            for j, (x, y, count) in enumerate(batch):
                xs[j, :count] = x; ys[j, :count] = y
            logits, _ = model(xs.to(device))
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), ys.to(device).reshape(-1), ignore_index=-100, reduction="sum")
            valid = int((ys != -100).sum())
            total_loss += float(loss); total_tokens += valid
    model.train()
    return {"loss": total_loss / max(1, total_tokens), "tokens": total_tokens, "documents": len(docs)}


def make_config(vocab_size, batch_size=4):
    return TrainingConfig(batch_size=batch_size, block_size=BLOCK_SIZE, learning_rate=3e-4,
                          max_iters=1, eval_interval=100, eval_iters=20, weight_decay=0.01,
                          grad_clip=1.0, seed=42, dropout=0.1, n_embd=256, n_head=8,
                          n_layer=6, vocab_size=vocab_size, tie_embeddings=True,
                          dtype=torch.float32, device="cuda" if torch.cuda.is_available() else "cpu")


def write_history(stage, history):
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    path = ARTIFACTS / f"{stage}_history.csv"
    keys = sorted({key for row in history for key in row})
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=keys); writer.writeheader(); writer.writerows(history)
    (ARTIFACTS / f"{stage}_history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")


def save_stage_checkpoint(stage, label, model, optimizer, step, config, tokenizer, history, generator=None):
    target = CHECKPOINTS / stage / f"questforge_{stage}_{label}_{step:06d}.pt"
    if target.exists():
        raise FileExistsError(f"Checkpoint já existe; preservado: {target}")
    generators = {"data": generator} if generator is not None else None
    save_checkpoint(target, model, optimizer=optimizer, iteration=step, config=config,
                    history=history, tokenizer_state=tokenizer.to_state(), rng_state=capture_rng_state(generators=generators))
    return target


def train_stage(stage, documents, val_documents, tokenizer, steps, learning_rate, eval_interval, batch_size=4, base_checkpoint=None, resume_checkpoint=None, retention_documents=None, benchmark_first=False):
    if steps <= 0: return None
    resume_state = load_checkpoint(resume_checkpoint, map_location="cpu", restore_optimizer=False) if resume_checkpoint else None
    start_step = resume_state.iteration if resume_state else 0
    total_steps = start_step + steps
    config = make_config(tokenizer.vocab_size, batch_size)
    config = TrainingConfig(**(config.__dict__ | {"learning_rate": learning_rate, "max_iters": total_steps, "eval_interval": eval_interval}))
    random.seed(config.seed); torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed); torch.cuda.reset_peak_memory_stats()
    if resume_state:
        state = load_checkpoint(resume_checkpoint, map_location=config.device, restore_optimizer=False)
        model = state.model
        if model.vocab_size != tokenizer.vocab_size: raise ValueError("Vocab incompatível no checkpoint de retomada.")
    elif base_checkpoint:
        state = load_checkpoint(base_checkpoint, map_location=config.device, restore_optimizer=False)
        model = state.model
        if model.vocab_size != tokenizer.vocab_size: raise ValueError("Vocab incompatível no checkpoint de origem.")
    else:
        model = MiniGPT(vocab_size=config.vocab_size, block_size=config.block_size, n_embd=config.n_embd,
                        n_head=config.n_head, n_layer=config.n_layer, dropout=config.dropout,
                        tie_embeddings=config.tie_embeddings).to(config.device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    if resume_state:
        if resume_state.optimizer_state_dict is None:
            raise ValueError("Checkpoint de retomada não contém estado do otimizador.")
        optimizer.load_state_dict(resume_state.optimizer_state_dict)
    generator = torch.Generator(device="cpu").manual_seed(config.seed + (1 if stage == "pretraining" else 2))
    if resume_state:
        restore_rng_state(resume_state.rng_state, generators={"data": generator})
    history, started = (list(resume_state.history) if resume_state else []), time.perf_counter()
    def evaluate(step):
        mission_stage = stage.startswith("specialization")
        train_eval = evaluate_documents(model, documents, config.block_size, config.batch_size, config.device,
                                        max_docs=min(3, len(documents)) if step == 0 else None, mission=mission_stage)
        val_eval = evaluate_documents(model, val_documents, config.block_size, config.batch_size, config.device, mission=mission_stage)
        row = {"step": step, "train_loss": train_eval["loss"], "train_eval_tokens": train_eval["tokens"],
               "train_eval_documents": train_eval["documents"], "validation_loss": val_eval["loss"],
               "validation_tokens": val_eval["tokens"], "validation_documents": val_eval["documents"],
               "elapsed_seconds": time.perf_counter()-started,
               "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0}
        if retention_documents is not None:
            retention = evaluate_documents(model, retention_documents, config.block_size, config.batch_size, config.device)
            row["literature_validation_loss"] = retention["loss"]
            row["literature_validation_tokens"] = retention["tokens"]
        history.append(row); print(json.dumps({k: row[k] for k in ("step", "train_loss", "validation_loss", "elapsed_seconds", "peak_cuda_memory_bytes")}), flush=True)
        return row
    if not history:
        initial = evaluate(0)
    best = min((r.get("validation_loss", float("inf")) for r in history), default=float("inf"))
    for step in range(start_step + 1, total_steps+1):
        x, y, tokens = sample_batch(documents, config.batch_size, config.block_size, generator, config.device,
                                    mission=stage.startswith("specialization"))
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        if not torch.isfinite(loss): raise RuntimeError(f"Loss não finita no passo {step}.")
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip); optimizer.step()
        if step % eval_interval == 0 or step == total_steps:
            row = evaluate(step)
            row["last_batch_tokens"] = tokens
            save_stage_checkpoint(stage, "step", model, optimizer, step, config, tokenizer, history, generator)
            if row["validation_loss"] < best:
                best = row["validation_loss"]
                save_stage_checkpoint(stage, "best", model, optimizer, step, config, tokenizer, history, generator)
            write_history(stage, history)
    elapsed = time.perf_counter()-started
    summary = {"stage": stage, "steps_this_run": steps, "total_steps": total_steps, "resumed_from_step": start_step,
               "tokens_per_step": config.batch_size*config.block_size,
               "estimated_training_tokens_this_run": steps*config.batch_size*config.block_size,
               "elapsed_seconds_including_evaluation": elapsed,
               "seconds_per_update_including_evaluation": elapsed/steps,
               "updates_per_second_including_evaluation": steps/elapsed,
               "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0,
               "parameter_count": sum(p.numel() for p in model.parameters()),
               "config": {k: str(v) if isinstance(v, (torch.device, torch.dtype)) else v for k,v in config.__dict__.items()},
               "best_validation_loss": min(r["validation_loss"] for r in history), "history": history}
    (ARTIFACTS / f"{stage}_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrain-steps", type=int, default=120)
    parser.add_argument("--finetune-steps", type=int, default=0)
    parser.add_argument("--benchmark", action="store_true", help="benchmark inicial sem checkpoint de modelo")
    parser.add_argument("--resume-checkpoint", type=Path)
    parser.add_argument("--resume-specialization", type=Path)
    parser.add_argument("--specialization-stage", default="specialization_from_best_v3")
    args = parser.parse_args()
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    tokenizer = get_tokenizer()
    literature = get_literature_splits(tokenizer)
    quests = get_quest_splits(tokenizer)
    if args.benchmark:
        summary = train_stage("pretraining", literature["train"], literature["validation"], tokenizer,
                              args.pretrain_steps, 3e-4, max(25, args.pretrain_steps//2), benchmark_first=True)
        return summary
    summary = train_stage("pretraining", literature["train"], literature["validation"], tokenizer,
                          args.pretrain_steps, 3e-4, max(250, args.pretrain_steps//4),
                          resume_checkpoint=args.resume_checkpoint)
    if args.resume_specialization:
        specialization_stage = args.specialization_stage
        mission = train_stage(specialization_stage, quests["train"], quests["validation"], tokenizer,
                              args.finetune_steps, 3e-5, max(200, args.finetune_steps//5),
                              resume_checkpoint=args.resume_specialization,
                              retention_documents=literature["validation"])
        if summary is None: summary = {}
        summary[specialization_stage] = mission
        return summary
    if args.finetune_steps:
        if summary is None:
            summary = {}
        pretrain_summary = json.loads((ARTIFACTS / "pretraining_summary.json").read_text(encoding="utf-8"))
        best_row = min(pretrain_summary["history"], key=lambda row: row["validation_loss"])
        best_pt = CHECKPOINTS / "pretraining" / f"questforge_pretraining_best_{int(best_row['step']):06d}.pt"
        if not best_pt.is_file(): raise RuntimeError(f"Checkpoint melhor de pré-treino não encontrado: {best_pt}")
        specialization_stage = args.specialization_stage
        mission = train_stage(specialization_stage, quests["train"], quests["validation"], tokenizer,
                              args.finetune_steps, 3e-5, max(100, args.finetune_steps//5),
                              base_checkpoint=best_pt, retention_documents=literature["validation"])
        summary["specialization"] = mission
    return summary


if __name__ == "__main__":
    main()
