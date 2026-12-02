"""Atomic checkpoint helpers for the separate QuestForgeAI V5 model."""
from __future__ import annotations
import os
from pathlib import Path
import tempfile
import torch
from backend.model.v5_minigpt import MiniGPTV5
from backend.training.v5_tokenizer import V5ByteBPETokenizer


def save(path: Path, model: MiniGPTV5, optimizer, *, step: int, config: dict,
         tokenizer: V5ByteBPETokenizer, history: list, scaler=None, elapsed_seconds: float = 0.0,
         training_state: dict | None = None):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"format": "questforge_v5_minigpt", "format_version": 1,
        "model_config": {"vocab_size": model.vocab_size, "block_size": model.block_size,
            "n_embd": model.n_embd, "n_head": model.n_head, "n_layer": model.n_layer,
            "dropout": model.dropout_rate, "tie_embeddings": model.tie_embeddings},
        "model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step,
        "elapsed_seconds": elapsed_seconds,
        "config": config, "tokenizer": tokenizer.to_state(), "history": history,
        "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "scaler": scaler.state_dict() if scaler else None,
        "training_state": training_state or {}}
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w+b", prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, delete=False) as f:
            tmp = Path(f.name); torch.save(payload, f); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp and tmp.exists(): tmp.unlink()


def load(path: Path, *, map_location="cpu", restore_optimizer=False):
    payload = torch.load(path, map_location=map_location, weights_only=True)
    if payload.get("format") != "questforge_v5_minigpt" or payload.get("format_version") != 1:
        raise ValueError("Not a supported V5 checkpoint")
    tokenizer = V5ByteBPETokenizer.from_state(payload["tokenizer"])
    model = MiniGPTV5(**payload["model_config"]).to(map_location)
    model.load_state_dict(payload["model"], strict=True)
    optimizer = None
    if restore_optimizer:
        decay = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
        no_decay = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
        optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}], lr=6e-4, betas=(0.9, 0.95))
        optimizer.load_state_dict(payload["optimizer"])
    return model, tokenizer, optimizer, payload
