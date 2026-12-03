"""Short FP32/FP16 CUDA microbenchmark; no checkpoint is written."""
from __future__ import annotations
import json
import time
import sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from backend.model.v5_minigpt import MiniGPTV5


def run(precision: str, steps: int = 8):
    device = torch.device("cuda")
    torch.manual_seed(42)
    model = MiniGPTV5().to(device).train()
    decay = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}], lr=6e-4, betas=(0.9, 0.95))
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")
    torch.cuda.reset_peak_memory_stats(device)
    x = torch.randint(0, 8192, (2, 257), device=device)
    y = x.roll(-1, dims=1)
    timings, losses, peak = [], [], 0
    for step in range(steps + 2):
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize(); start = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.float16, enabled=precision == "fp16"):
            _, loss = model(x, y)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer); scaler.update(); torch.cuda.synchronize()
        if step >= 2:
            timings.append(time.perf_counter() - start); losses.append(float(loss.item()))
        peak = max(peak, torch.cuda.max_memory_allocated())
    mean = sum(timings) / len(timings)
    return {"precision": precision, "seconds_per_update": mean,
            "tokens_per_second": 2 * 256 / mean, "peak_vram_mib": peak / 1024**2,
            "loss_finite": all(torch.isfinite(torch.tensor(losses))),
            "grad_norm_finite": bool(torch.isfinite(norm).item()), "losses": losses}


def main():
    if not torch.cuda.is_available(): raise SystemExit("CUDA unavailable; cannot benchmark GPU precision")
    result = {"gpu": torch.cuda.get_device_name(), "results": [run("fp32"), run("fp16")]}
    fp32, fp16 = result["results"]
    result["selected_precision"] = "fp16" if fp16["loss_finite"] and fp16["grad_norm_finite"] and fp16["tokens_per_second"] > fp32["tokens_per_second"] else "fp32"
    path = ROOT / "reports/v5_precision_benchmark.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__": main()
