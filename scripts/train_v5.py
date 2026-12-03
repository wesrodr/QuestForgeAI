"""Timed, resumable Carolina language pre-training for MiniGPT V5."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import signal
import sys
import time
from contextlib import nullcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
import torch
import yaml
from backend.experiment_tracking import MLflowRun
from backend.model.v5_minigpt import MiniGPTV5, trainable_parameter_count
from backend.training.v5_tokenizer import V5ByteBPETokenizer
from scripts.v5_checkpoint import load, save

STOP = False


def stop_handler(_signum, _frame):
    global STOP
    STOP = True
    print("Parada solicitada; concluirei a atualizacao atual e salvarei checkpoint.", flush=True)


def read_u32(path: Path) -> torch.Tensor:
    raw = bytearray(path.read_bytes())
    if len(raw) % 4: raise ValueError(f"Corrupt token stream: {path}")
    return torch.frombuffer(raw, dtype=torch.int32).to(torch.long)


def sample_batch(tokens: torch.Tensor, batch_size: int, block: int, device):
    if len(tokens) <= block + 1: raise ValueError("token stream too small for sequence window")
    starts = torch.randint(0, len(tokens) - block - 1, (batch_size,))
    offsets = torch.arange(block + 1)
    chunk = tokens[starts[:, None] + offsets[None, :]]
    return chunk[:, :-1].to(device), chunk[:, 1:].to(device)


def get_lr(progress: float, peak_lr: float, warmup: float):
    if progress < warmup: return peak_lr * (progress / max(warmup, 1e-8))
    decay = min(1.0, (progress - warmup) / max(1.0 - warmup, 1e-8))
    return peak_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * decay)))


def autocast(precision: str):
    return torch.autocast("cuda", dtype=torch.float16, enabled=precision == "fp16") if torch.cuda.is_available() else nullcontext()


def main():
    global STOP
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/v5_pretraining.yaml")
    parser.add_argument("--minutes", type=float, default=None)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=None)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    arch, tr = cfg["architecture"], cfg["training"]
    minutes = args.minutes if args.minutes is not None else float(tr["time_budget_minutes"])
    if minutes <= 0 or minutes > 60: raise ValueError("Initial GPU budget must be in (0, 60] minutes.")
    torch.manual_seed(int(tr["seed"]))
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(int(tr["seed"]))
    if not torch.cuda.is_available(): raise RuntimeError("V5 pretraining requires the requested CUDA device.")
    device = torch.device("cuda")
    tokenizer_path = ROOT / "artifacts/v5/tokenizer/tokenizer.json"
    data_dir = ROOT / "artifacts/v5/lm_data"
    train_tokens = read_u32(data_dir / "carolina_train.i32")
    val_tokens = read_u32(data_dir / "carolina_validation.i32")
    data_metadata = json.loads((data_dir / "metadata.json").read_text(encoding="utf-8"))
    tokenizer = V5ByteBPETokenizer.load(tokenizer_path)
    data_hash = hashlib.sha256((data_dir / "carolina_train.i32").read_bytes()).hexdigest()
    model = MiniGPTV5(**{k: arch[k] for k in ("vocab_size", "block_size", "n_embd", "n_head", "n_layer", "dropout", "tie_embeddings")}).to(device)
    decay = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": float(tr["weight_decay"])},
                                   {"params": no_decay, "weight_decay": 0.0}],
                                  lr=float(tr["learning_rate"]), betas=tuple(tr["betas"]))
    checkpoint_dir = ROOT / "artifacts/v5/pretraining"
    latest = checkpoint_dir / "checkpoint_latest.pt"
    best_path = checkpoint_dir / "checkpoint_best.pt"
    resume = bool(tr.get("resume", True)) if args.resume is None else args.resume
    start_step, history, elapsed_before, best_val = 0, [], 0.0, float("inf")
    resume_payload = None
    scaler = torch.amp.GradScaler("cuda", enabled=tr.get("precision", "fp32") == "fp16")
    if resume and latest.is_file():
        model, tokenizer, loaded_optimizer, payload = load(latest, map_location=device, restore_optimizer=True)
        resume_payload = payload
        optimizer = loaded_optimizer
        start_step = int(payload["step"]); history = payload.get("history", [])
        elapsed_before = float(payload.get("elapsed_seconds", 0.0))
        best_val = min((float(x["val_loss"]) for x in history if "val_loss" in x), default=float("inf"))
        torch.set_rng_state(payload["torch_rng"].cpu())
        if torch.cuda.is_available() and payload.get("cuda_rng"): torch.cuda.set_rng_state_all(payload["cuda_rng"])
        if payload.get("scaler"): scaler.load_state_dict(payload["scaler"])
        print(f"Retomando checkpoint step={start_step}, elapsed={elapsed_before:.1f}s", flush=True)

    precision_path = ROOT / "reports/v5_precision_benchmark.json"
    precision = tr.get("precision", "fp32")
    if precision == "auto":
        precision = json.loads(precision_path.read_text(encoding="utf-8"))["selected_precision"] if precision_path.is_file() else "fp32"
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")
    if resume_payload and resume_payload.get("scaler"):
        scaler.load_state_dict(resume_payload["scaler"])
    eval_batches = int(tr["eval_batches"]); block = int(tr["block_size"]); micro_batch = int(tr["micro_batch_size"])
    accumulation = int(tr["gradient_accumulation_steps"]); effective_tokens = micro_batch * block * accumulation
    budget_seconds = minutes * 60
    started = time.perf_counter()
    initial_wall = time.time() - elapsed_before
    report_path = checkpoint_dir / "training_report.json"
    metadata = {"architecture": arch, "trainable_parameters": trainable_parameter_count(model),
        "tokenizer_version": tokenizer.version, "tokenizer_sha256": hashlib.sha256(tokenizer_path.read_bytes()).hexdigest(),
        "dvc_version": "3.67.1", "train_data_sha256": data_hash, "train_tokens_including_boundaries": data_metadata["splits"]["train"]["tokens_including_boundaries"],
        "validation_tokens_including_boundaries": data_metadata["splits"]["validation"]["tokens_including_boundaries"],
        "optimizer": "AdamW", "learning_rate_peak": tr["learning_rate"], "betas": tr["betas"],
        "weight_decay_2d": tr["weight_decay"], "weight_decay_1d": 0.0, "gradient_clip": tr["grad_clip"],
        "warmup_fraction": tr["warmup_fraction"], "precision": precision, "seed": tr["seed"],
        "block_size": block, "effective_tokens_per_update": effective_tokens, "budget_minutes": minutes,
        "stage": "stage1_linguistic_pretraining", "dataset": "Carolina approved train only"}
    metadata["torch_version"] = str(torch.__version__)
    metadata["gpu"] = torch.cuda.get_device_name()
    run = MLflowRun("QuestForgeAI_V5", "v5_stage1_carolina_pretraining", enabled=True,
        tags={"version": "V5", "stage": "linguistic_pretraining", "data_partition": "train_only", "resumed": resume and start_step > 0})
    run.start(metadata)
    signal.signal(signal.SIGINT, stop_handler)
    if hasattr(signal, "SIGBREAK"): signal.signal(signal.SIGBREAK, stop_handler)

    def evaluate(step):
        model.eval(); losses=[]
        with torch.inference_mode():
            for _ in range(eval_batches):
                x, y = sample_batch(val_tokens, micro_batch, block, device)
                with autocast(precision): _, loss = model(x, y)
                losses.append(float(loss.float().item()))
        model.train()
        return sum(losses) / len(losses)

    def raw_generation():
        model.eval()
        prompt = torch.tensor([[tokenizer.special_ids["[BOS]"]]], dtype=torch.long, device=device)
        with torch.inference_mode():
            generated = model.generate(prompt, 128, temperature=0.9, top_k=40,
                                       generator=torch.Generator(device=device).manual_seed(int(tr["seed"]) + start_step + len(history)))
        model.train()
        return tokenizer.decode(generated[0, 1:].tolist())

    corpus_tokens = int(data_metadata["splits"]["train"]["tokens_including_boundaries"])
    chars = int(data_metadata["splits"]["validation"]["characters"])
    val_corpus_tokens = int(data_metadata["splits"]["validation"]["tokens_including_boundaries"])
    tokens_processed = start_step * effective_tokens
    rolling_losses=[]; last_eval=time.perf_counter()-float(tr["eval_interval_seconds"]); last_ckpt=time.perf_counter()
    if not history:
        initial_loss = evaluate(start_step)
        entry = {"step": start_step, "train_loss": None, "val_loss": initial_loss,
                 "perplexity": math.exp(min(initial_loss, 20)), "bits_per_character": initial_loss * (val_corpus_tokens / max(1, chars)) / math.log(2),
                 "tokens_processed": tokens_processed, "epoch_equivalents": tokens_processed / max(1, corpus_tokens), "elapsed_seconds": elapsed_before}
        entry["raw_generation"] = raw_generation()
        history.append(entry); run.log_metrics({k:v for k,v in entry.items() if isinstance(v,(int,float)) and v is not None}, step=start_step)
        run.log_text(entry["raw_generation"], "generations/step_00000000_baseline.txt")
        print(json.dumps(entry), flush=True)
        save(latest, model, optimizer, step=start_step, config=cfg, tokenizer=tokenizer, history=history,
             scaler=scaler, elapsed_seconds=elapsed_before)
        if initial_loss < best_val:
            best_val = initial_loss
            save(best_path, model, optimizer, step=start_step, config=cfg, tokenizer=tokenizer, history=history,
                 scaler=scaler, elapsed_seconds=elapsed_before)

    try:
        model.train()
        while (time.perf_counter() - started + elapsed_before) < budget_seconds and not STOP:
            elapsed = time.perf_counter() - started + elapsed_before
            progress = min(1.0, elapsed / budget_seconds)
            lr = get_lr(progress, float(tr["learning_rate"]), float(tr["warmup_fraction"]))
            for group in optimizer.param_groups: group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            losses=[]
            for _ in range(accumulation):
                x, y = sample_batch(train_tokens, micro_batch, block, device)
                with autocast(precision): _, loss = model(x, y)
                if not torch.isfinite(loss): raise RuntimeError("Non-finite training loss.")
                scaler.scale(loss / accumulation).backward()
                losses.append(float(loss.detach().float().item()))
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(tr["grad_clip"]))
            if not torch.isfinite(grad_norm): raise RuntimeError("Non-finite gradient norm.")
            scaler.step(optimizer); scaler.update()
            start_step += 1; tokens_processed += effective_tokens; rolling_losses.extend(losses)
            if start_step == 1 or start_step % 10 == 0:
                print(f"step={start_step} train_loss={sum(losses)/len(losses):.4f} lr={lr:.2e} precision={precision} tokens={tokens_processed:,}", flush=True)
            now=time.perf_counter()
            if now-last_eval >= float(tr["eval_interval_seconds"]):
                val_loss=evaluate(start_step); train_loss=sum(rolling_losses)/len(rolling_losses) if rolling_losses else float("nan"); rolling_losses=[]
                elapsed = time.perf_counter()-started+elapsed_before
                entry={"step":start_step,"train_loss":train_loss,"val_loss":val_loss,"perplexity":math.exp(min(val_loss,20)),
                 "bits_per_character":val_loss*(val_corpus_tokens/max(1,chars))/math.log(2),"tokens_processed":tokens_processed,
                    "tokens_per_second":tokens_processed/max(1,elapsed),"epoch_equivalents":tokens_processed/max(1,corpus_tokens),
                    "elapsed_seconds":elapsed,"vram_peak_mib":torch.cuda.max_memory_allocated()/1024**2,
                    "lr":lr,"grad_norm":float(grad_norm)}
                sample=raw_generation(); entry["raw_generation"] = sample
                history.append(entry); run.log_metrics({k:v for k,v in entry.items() if isinstance(v,(int,float))},step=start_step)
                run.log_text(sample, f"generations/step_{start_step:08d}.txt")
                print(json.dumps({k:v for k,v in entry.items() if k!="raw_generation"}), flush=True)
                if val_loss < best_val:
                    best_val=val_loss
                    save(best_path,model,optimizer,step=start_step,config=cfg,tokenizer=tokenizer,history=history,scaler=scaler,elapsed_seconds=elapsed)
                last_eval=now
            if now-last_ckpt >= float(tr["checkpoint_interval_seconds"]):
                elapsed=time.perf_counter()-started+elapsed_before
                save(latest,model,optimizer,step=start_step,config=cfg,tokenizer=tokenizer,history=history,scaler=scaler,elapsed_seconds=elapsed)
                last_ckpt=now
        elapsed=time.perf_counter()-started+elapsed_before
    except KeyboardInterrupt:
        STOP=True; elapsed=time.perf_counter()-started+elapsed_before
    finally:
        elapsed=time.perf_counter()-started+elapsed_before
        save(latest,model,optimizer,step=start_step,config=cfg,tokenizer=tokenizer,history=history,scaler=scaler,elapsed_seconds=elapsed)
        final={"step":start_step,"tokens_processed":tokens_processed,"tokens_per_second":tokens_processed/max(1,elapsed),
            "epoch_equivalents":tokens_processed/max(1,corpus_tokens),"elapsed_seconds":elapsed,"vram_peak_mib":torch.cuda.max_memory_allocated()/1024**2,
            "stopped_by_signal":STOP,"best_validation_loss":best_val,"precision":precision,"parameters":trainable_parameter_count(model),"data_sha256":data_hash}
        report={"run":metadata,"final":final,"history":history}
        report_path.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
        run.log_metrics({k:v for k,v in final.items() if isinstance(v,(int,float)) and v is not None},step=start_step)
        run.log_dict(report,"training_report.json"); run.end("KILLED" if STOP and elapsed < budget_seconds else "FINISHED")
        print(json.dumps(final),flush=True)


if __name__ == "__main__": main()
