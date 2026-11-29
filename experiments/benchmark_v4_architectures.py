"""Short synthetic CUDA benchmark for the V3/V4 MiniGPT architecture presets.

No project data, checkpoints, or trained weights are loaded. Runtime is bounded
by --seconds; the benchmark stops after recording every safe measurement found.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
import time

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.model.architecture_presets import PRESETS


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _run_case(preset, batch_size, context, precision, accum_steps, deadline):
    device = torch.device("cuda")
    model = replace(preset, block_size=context).build().to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=(precision == "fp16"))
    dtype = torch.float16
    x = torch.randint(0, preset.vocab_size, (batch_size, context), device=device)
    y = torch.randint(0, preset.vocab_size, (batch_size, context), device=device)

    def update():
        optimizer.zero_grad(set_to_none=True)
        for _ in range(accum_steps):
            with torch.autocast("cuda", dtype=dtype, enabled=(precision == "fp16")):
                logits, _ = model(x)
                loss = torch.nn.functional.cross_entropy(
                    logits.float().reshape(-1, preset.vocab_size), y.reshape(-1)
                ) / accum_steps
            if not torch.isfinite(loss):
                raise FloatingPointError("não finito: loss")
            scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for parameter in model.parameters():
            if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                raise FloatingPointError("não finito: gradiente")
        scaler.step(optimizer)
        scaler.update()
        if any(not torch.isfinite(p).all() for p in model.parameters()):
            raise FloatingPointError("não finito: peso após AdamW")

    torch.cuda.reset_peak_memory_stats(device)
    # One warm-up/update plus five timed updates; no metric uses hidden training data.
    update()
    _sync()
    if time.monotonic() >= deadline:
        raise TimeoutError("limite de tempo atingido após warm-up")
    start = time.perf_counter()
    measured = 0
    for _ in range(5):
        if time.monotonic() >= deadline:
            break
        update()
        _sync()
        measured += 1
    elapsed = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated(device)
    result = {
        "architecture": preset.name,
        "parameters": sum(p.numel() for p in model.parameters()),
        "context": context,
        "batch_size": batch_size,
        "precision": precision,
        "gradient_accumulation_steps": accum_steps,
        "effective_batch_size": batch_size * accum_steps,
        "measured_updates": measured,
        "seconds_per_update": elapsed / measured if measured else None,
        "tokens_per_second": (batch_size * context * accum_steps * measured / elapsed) if elapsed else None,
        "peak_cuda_memory_bytes": peak,
        "finite_loss_gradients_weights": True,
        "status": "ok" if measured else "timed_out",
    }
    del optimizer, model, x, y
    torch.cuda.empty_cache()
    return result


def _profile_stages(preset, context, batch_size, deadline):
    """Approximate isolated FP32 forward/backward/AdamW timing at a safe batch."""
    device = torch.device("cuda")
    model = replace(preset, block_size=context).build().to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    x = torch.randint(0, preset.vocab_size, (batch_size, context), device=device)
    y = torch.randint(0, preset.vocab_size, (batch_size, context), device=device)
    forward_samples, combined_samples, optimizer_samples = [], [], []
    try:
        for _ in range(3):
            optimizer.zero_grad(set_to_none=True)
            _sync()
            start = time.perf_counter()
            with torch.no_grad():
                model(x)
            _sync()
            forward_samples.append(time.perf_counter() - start)
            if time.monotonic() >= deadline:
                break
            optimizer.zero_grad(set_to_none=True)
            _sync()
            start = time.perf_counter()
            logits, _ = model(x)
            loss = torch.nn.functional.cross_entropy(logits.float().reshape(-1, preset.vocab_size), y.reshape(-1))
            loss.backward()
            _sync()
            combined_samples.append(time.perf_counter() - start)
            if not torch.isfinite(loss) or not all(
                parameter.grad is None or torch.isfinite(parameter.grad).all()
                for parameter in model.parameters()
            ):
                raise FloatingPointError("não finito durante perfil das etapas")
            start = time.perf_counter()
            optimizer.step()
            _sync()
            optimizer_samples.append(time.perf_counter() - start)
            if time.monotonic() >= deadline:
                break
    finally:
        del optimizer, model, x, y
        torch.cuda.empty_cache()
    mean = lambda values: (sum(values) / len(values)) if values else None
    forward = mean(forward_samples)
    total_fb = mean(combined_samples)
    return {
        "architecture": preset.name,
        "context": context,
        "batch_size": batch_size,
        "precision": "fp32",
        "forward_seconds": forward,
        "forward_plus_backward_seconds": total_fb,
        "backward_increment_estimate_seconds": max(0.0, total_fb - forward) if total_fb is not None and forward is not None else None,
        "adamw_step_seconds": mean(optimizer_samples),
        "samples_per_stage": min(len(forward_samples), len(combined_samples), len(optimizer_samples)),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=540.0)
    parser.add_argument("--output-dir", default="artifacts/etapa_18_2026-11-29")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA indisponível; nenhum benchmark foi executado.")
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    deadline = started + min(args.seconds, 570.0)
    results = []
    device_info = {
        "python_torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "device": torch.cuda.get_device_name(0),
        "total_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
        "synthetic_tokens_only": True,
        "checkpoints_loaded": False,
        "training_dataset_loaded": False,
        "benchmark_time_limit_seconds": min(args.seconds, 570.0),
    }
    torch.manual_seed(1801)
    torch.cuda.manual_seed_all(1801)

    # Prioritize FP32 coverage of all requested batch sizes; then test FP16.
    cases = []
    for name in ("reference_v3", "v4_a", "v4_b"):
        preset = PRESETS[name]
        context = preset.block_size
        for precision in ("fp32", "fp16"):
            for batch in (1, 2, 4, 8):
                cases.append((preset, batch, context, precision, 1))
        # Compare an effective batch of four with one full batch of four.
        cases.append((preset, 1, context, "fp32", 4))
    # Probe context 1024 at batch 1. It is a feasibility probe, not a prescribed preset.
    for name in ("v4_a", "v4_b"):
        for precision in ("fp32", "fp16"):
            cases.append((PRESETS[name], 1, 1024, precision, 1))

    for preset, batch, context, precision, accumulation in cases:
        if time.monotonic() >= deadline:
            results.append({"architecture": preset.name, "context": context, "batch_size": batch,
                            "precision": precision, "status": "not_run_time_limit"})
            continue
        try:
            results.append(_run_case(preset, batch, context, precision, accumulation, deadline))
        except torch.cuda.OutOfMemoryError as exc:
            torch.cuda.empty_cache()
            results.append({"architecture": preset.name, "context": context, "batch_size": batch,
                            "precision": precision, "gradient_accumulation_steps": accumulation,
                            "status": "oom", "error": str(exc).splitlines()[0]})
        except FloatingPointError as exc:
            torch.cuda.empty_cache()
            results.append({"architecture": preset.name, "context": context, "batch_size": batch,
                            "precision": precision, "gradient_accumulation_steps": accumulation,
                            "status": "unstable", "error": str(exc)})
        except TimeoutError as exc:
            torch.cuda.empty_cache()
            results.append({"architecture": preset.name, "context": context, "batch_size": batch,
                            "precision": precision, "gradient_accumulation_steps": accumulation,
                            "status": "timed_out", "error": str(exc)})
        print(json.dumps(results[-1], ensure_ascii=True), flush=True)
        (output / "benchmark_partial.json").write_text(
            json.dumps({"device": device_info, "results": results}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    stage_timings = []
    for name in ("reference_v3", "v4_a", "v4_b"):
        if time.monotonic() >= deadline:
            break
        profile = _profile_stages(PRESETS[name], PRESETS[name].block_size, 4, deadline)
        stage_timings.append(profile)
        print(json.dumps({"stage_profile": profile}, ensure_ascii=True), flush=True)

    final = {"device": device_info, "elapsed_seconds": time.monotonic() - started,
             "results": results, "stage_timings": stage_timings}
    (output / "benchmark_results.json").write_text(
        json.dumps(final, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
