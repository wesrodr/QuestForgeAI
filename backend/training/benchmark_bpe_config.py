"""Short GPU microbenchmark for batch/tying/precision candidates."""
import json
from pathlib import Path
import sys
import time

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.model import MiniGPT
from backend.training.checkpoint import load_checkpoint


def run(steps=8):
    if not torch.cuda.is_available():
        return {"device": "cpu", "benchmarks": [], "note": "CUDA unavailable; no GPU microbenchmark run."}
    path = PROJECT_ROOT / "checkpoints" / "etapa_11_4_2026-11-26" / "pretraining" / "questforge_pretraining_step_010000.pt"
    state = load_checkpoint(path, map_location="cpu", restore_optimizer=False)
    source = state.model.state_dict()
    c = state.config
    rows = []
    cases = [(2, True, "float32"), (4, True, "float32"), (8, True, "float32"),
             (4, False, "float32"), (4, True, "float16_autocast")]
    for batch_size, tied, precision in cases:
        torch.manual_seed(42)
        model = MiniGPT(vocab_size=c.vocab_size, block_size=c.block_size, n_embd=c.n_embd,
                        n_head=c.n_head, n_layer=c.n_layer, dropout=c.dropout,
                        tie_embeddings=tied).cuda()
        model.load_state_dict(source)
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=c.learning_rate, weight_decay=c.weight_decay)
        torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
        begin = time.perf_counter()
        elapsed_updates = 0
        for step in range(steps + 1):
            x = torch.randint(c.vocab_size, (batch_size, c.block_size), device="cuda")
            y = torch.randint(c.vocab_size, (batch_size, c.block_size), device="cuda")
            optimizer.zero_grad(set_to_none=True)
            use_half = precision == "float16_autocast"
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_half):
                _, loss = model(x, y)
            loss.float().backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if step == 0:
                torch.cuda.synchronize(); begin = time.perf_counter()
            else:
                elapsed_updates += 1
        torch.cuda.synchronize(); elapsed = time.perf_counter() - begin
        rows.append({"batch_size": batch_size, "tie_embeddings": tied, "precision": precision,
                     "steps_measured": elapsed_updates, "seconds": elapsed,
                     "tokens_per_second": elapsed_updates*batch_size*c.block_size/max(elapsed,1e-9),
                     "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(),
                     "parameter_count": sum(p.numel() for p in model.parameters())})
        del model, optimizer
        torch.cuda.empty_cache()
    result = {"device": torch.cuda.get_device_name(0), "torch_version": str(torch.__version__),
              "block_size": c.block_size, "n_embd": c.n_embd, "n_layer": c.n_layer,
              "n_head": c.n_head, "vocab_size": c.vocab_size, "warmup_steps_per_case": 1,
              "measured_steps_per_case": steps, "benchmarks": rows,
              "note": "Synthetic random tokens, identical checkpoint initialization, no saved/update checkpoint weights; short noisy benchmark only."}
    target = PROJECT_ROOT / "artifacts" / "etapa_11_4_2026-11-26" / "gpu_microbenchmark.json"
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
