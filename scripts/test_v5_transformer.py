"""Essential pre-training checks for V5 (runs on CUDA when available)."""
from __future__ import annotations
import json
import tempfile
import os
from pathlib import Path
import sys
import torch
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from backend.model.v5_minigpt import MiniGPTV5, trainable_parameter_count
from backend.training.v5_tokenizer import V5ByteBPETokenizer, SPECIAL_TOKENS
from scripts.v5_checkpoint import save, load


def main():
    results = {"device": "cuda" if torch.cuda.is_available() else "cpu", "checks": {}}
    device = torch.device(results["device"])
    tokenizer = V5ByteBPETokenizer()
    original = "Ação e café: [OBJETIVO] 😀 e\u0301"
    ids = tokenizer.encode(original)
    assert tokenizer.decode(ids) == "Ação e café: [OBJETIVO] 😀 é"
    assert ids.count(tokenizer.special_ids["[OBJETIVO]"]) == 1
    assert tokenizer.special_ids == {t: 256 + i for i, t in enumerate(SPECIAL_TOKENS)}
    assert len(tokenizer.token_bytes) == 256 + len(SPECIAL_TOKENS)
    results["checks"]["tokenizer_roundtrip_nfc_byte_fallback_special_ids"] = True

    torch.manual_seed(42)
    model = MiniGPTV5().to(device)
    count = trainable_parameter_count(model)
    assert count == 6_975_488, count
    model.eval()
    x = torch.randint(0, 8192, (2, 16), device=device)
    x2 = x.clone(); x2[:, 9] = (x2[:, 9] + 1) % 8192
    with torch.no_grad():
        a, _ = model(x); b, _ = model(x2)
    assert torch.allclose(a[:, :9], b[:, :9], atol=1e-6, rtol=1e-5)
    results["checks"]["causal_attention"] = True

    padded = torch.tensor([[1, 50, 51, tokenizer.special_ids["[PAD]"], tokenizer.special_ids["[PAD]"]]], device=device, dtype=torch.long)
    mask = torch.tensor([[True, True, True, False, False]], device=device)
    shifted_targets = torch.tensor([[50, 51, 2, -100, -100]], device=device, dtype=torch.long)
    model.train(); _, masked_loss = model(padded, shifted_targets, attention_mask=mask)
    assert torch.isfinite(masked_loss)
    results["checks"]["shifted_targets_padding_mask_and_loss_mask"] = True

    model = MiniGPTV5().to(device).train()
    sample = torch.tensor([[tokenizer.special_ids["[BOS]"], *tokenizer.encode("oi"), tokenizer.special_ids["[EOS]"]]], device=device)
    inputs, targets = sample[:, :-1], sample[:, 1:]
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    before = model.token_embedding.embedding.weight.detach().clone()
    _, loss = model(inputs, targets); loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)
    optimizer.step(); optimizer.zero_grad(set_to_none=True)
    assert not torch.equal(before, model.token_embedding.embedding.weight.detach())
    initial = loss.item()
    for _ in range(24):
        _, loss = model(inputs, targets); loss.backward(); optimizer.step(); optimizer.zero_grad(set_to_none=True)
    assert torch.isfinite(loss) and loss.item() < initial, (initial, loss.item())
    results["checks"]["cuda_forward_backward_finite_gradients_update_and_memorization"] = True
    results["memorization_loss"] = {"initial": initial, "final": loss.item()}

    with tempfile.TemporaryDirectory(prefix="v5-checkpoint-") as directory:
        path = Path(directory) / "tiny.pt"
        save(path, model, optimizer, step=25, config={"test": True}, tokenizer=tokenizer, history=[])
        restored, tok2, _, payload = load(path, map_location=device)
        assert payload["step"] == 25 and tok2.encode("ação") == tokenizer.encode("ação")
        model.eval(); restored.eval()
        with torch.no_grad():
            expected, _ = model(inputs); actual, _ = restored(inputs)
        assert torch.equal(expected, actual)
        generated = restored.generate(torch.tensor([[tok2.special_ids["[BOS]"]]], device=device), 3,
                                      generator=torch.Generator(device=device).manual_seed(42))
        assert generated.shape == (1, 4)
    results["checks"]["checkpoint_roundtrip_and_autoregressive_generation"] = True
    results["trainable_parameters"] = count
    results["passed"] = True
    output = Path(os.environ.get("QUESTFORGE_V5_SMOKE_REPORT", ROOT / "reports/v5_transformer_smoke.json"))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__": main()
