"""Salvamento e restauração versionados e atômicos de checkpoints do MiniGPT."""

from dataclasses import asdict, dataclass
import os
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional, Union

import torch

from backend.model import MiniGPT
from backend.training.config import DEFAULT_CONFIG, TrainingConfig
from backend.training.tokenizer import chars, itos, stoi, vocab_size


FORMAT_NAME = "questforge_minigpt_checkpoint"
FORMAT_VERSION = 1
CheckpointPath = Union[str, os.PathLike]


@dataclass
class CheckpointState:
    """Estado organizado devolvido por :func:`load_checkpoint`."""

    model: MiniGPT
    optimizer: Optional[torch.optim.Optimizer]
    optimizer_state_dict: Optional[dict]
    iteration: int
    config: TrainingConfig
    history: List[Dict[str, Any]]
    train_losses: List[float]
    val_losses: List[float]
    tokenizer: Dict[str, Any]


def _config_to_dict(config: TrainingConfig) -> Dict[str, Any]:
    payload = asdict(config)
    payload["device"] = str(config.device)
    payload["dtype"] = str(config.dtype).removeprefix("torch.")
    return payload


def _config_from_dict(payload: Dict[str, Any], device_override=None) -> TrainingConfig:
    values = dict(payload)
    values["dtype"] = getattr(torch, values.get("dtype", "float32"), None)
    if values["dtype"] is None:
        raise ValueError("Checkpoint contém um dtype desconhecido na configuração.")
    if device_override is not None:
        if isinstance(device_override, (str, torch.device)):
            values["device"] = torch.device(device_override)
    return TrainingConfig(**values)


def _tokenizer_snapshot() -> Dict[str, Any]:
    return {
        "chars": list(chars),
        "vocab_size": int(vocab_size),
        "stoi": dict(stoi),
        "itos": {int(index): character for index, character in itos.items()},
    }


def save_checkpoint(
    path: CheckpointPath,
    model: MiniGPT,
    optimizer: Optional[torch.optim.Optimizer] = None,
    iteration: int = 0,
    config: TrainingConfig = DEFAULT_CONFIG,
    history: Optional[List[Dict[str, Any]]] = None,
    tokenizer_state: Optional[Dict[str, Any]] = None,
    overwrite: bool = False,
) -> Path:
    """Salva checkpoint usando arquivo temporário e publicação atômica.

    Por padrão, um caminho existente nunca é sobrescrito. Para uma substituição
    intencional, passe ``overwrite=True``; ``os.replace`` publica atomicamente
    o arquivo completo no mesmo volume.
    """
    destination = Path(path)
    if not isinstance(iteration, int) or isinstance(iteration, bool) or iteration < 0:
        raise ValueError("iteration deve ser um inteiro não negativo.")
    if destination.exists() and not overwrite:
        raise FileExistsError(f"O destino do checkpoint já existe: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)

    records = list(history or [])
    payload = {
        "format": FORMAT_NAME,
        "format_version": FORMAT_VERSION,
        # torch.__version__ may be a TorchVersion subclass; store a safe string
        # primitive so weights_only=True can load the checkpoint.
        "torch_version": str(torch.__version__),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "iteration": iteration,
        "config": _config_to_dict(config),
        "history": records,
        "train_losses": [float(item["train_loss"]) for item in records if "train_loss" in item],
        "val_losses": [float(item["val_loss"]) for item in records if "val_loss" in item],
        "tokenizer": tokenizer_state if tokenizer_state is not None else _tokenizer_snapshot(),
    }

    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w+b", prefix=f".{destination.name}.", suffix=".tmp",
            dir=destination.parent, delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            torch.save(payload, temporary)
            temporary.flush()
            os.fsync(temporary.fileno())

        if overwrite:
            os.replace(temporary_path, destination)
        else:
            # Hard-link publication is atomic and fails if destination exists,
            # avoiding a check-then-replace race that could overwrite user data.
            os.link(temporary_path, destination)
            temporary_path.unlink()
        return destination
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def load_checkpoint(
    path: CheckpointPath,
    model: Optional[MiniGPT] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    map_location: Any = "cpu",
    restore_optimizer: bool = False,
) -> CheckpointState:
    """Carrega e valida checkpoint; reconstrói modelo se nenhum for passado.

    O carregamento usa ``weights_only=True``. Se ``restore_optimizer=True`` e
    não for fornecido um otimizador, um AdamW compatível é criado e restaurado.
    O estado bruto do otimizador também é retornado para retomada personalizada.
    """
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Checkpoint não encontrado: {source}")
    try:
        payload = torch.load(source, map_location=map_location, weights_only=True)
    except Exception as exc:
        raise ValueError(f"Não foi possível carregar o checkpoint {source}: {exc}") from exc

    if not isinstance(payload, dict) or payload.get("format") != FORMAT_NAME:
        raise ValueError("Arquivo inválido: formato de checkpoint QuestForge não reconhecido.")
    if payload.get("format_version") != FORMAT_VERSION:
        raise ValueError(
            f"Versão incompatível do checkpoint: {payload.get('format_version')!r}; "
            f"suportada: {FORMAT_VERSION}."
        )
    required = ("model_state_dict", "iteration", "config", "history", "tokenizer")
    missing = [key for key in required if key not in payload]
    if missing:
        raise ValueError(f"Checkpoint incompleto; campos ausentes: {', '.join(missing)}.")
    if not isinstance(payload["config"], dict):
        raise ValueError("Checkpoint inválido: configuração deve ser um dicionário.")
    if not isinstance(payload["iteration"], int) or payload["iteration"] < 0:
        raise ValueError("Checkpoint inválido: iteration deve ser inteiro não negativo.")
    if not isinstance(payload["history"], list) or not isinstance(payload["tokenizer"], dict):
        raise ValueError("Checkpoint inválido: histórico ou dados do tokenizador têm formato incorreto.")

    try:
        config = _config_from_dict(payload["config"], device_override=map_location)
    except Exception as exc:
        raise ValueError(f"Configuração inválida no checkpoint: {exc}") from exc

    if model is None:
        model = MiniGPT(
            vocab_size=config.vocab_size,
            block_size=config.block_size,
            n_embd=config.n_embd,
            n_head=config.n_head,
            n_layer=config.n_layer,
            dropout=config.dropout,
        )
        target_device = map_location if isinstance(map_location, (str, torch.device)) else "cpu"
        model = model.to(device=target_device, dtype=config.dtype)
    try:
        model.load_state_dict(payload["model_state_dict"], strict=True)
    except Exception as exc:
        raise ValueError(f"Pesos do checkpoint incompatíveis com a arquitetura do modelo: {exc}") from exc

    optimizer_state = payload.get("optimizer_state_dict")
    restored_optimizer = optimizer
    if restore_optimizer:
        if optimizer_state is None:
            raise ValueError("Checkpoint não contém estado do otimizador para restaurar.")
        if restored_optimizer is None:
            restored_optimizer = torch.optim.AdamW(
                model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
            )
        try:
            restored_optimizer.load_state_dict(optimizer_state)
        except Exception as exc:
            raise ValueError(f"Estado do otimizador incompatível: {exc}") from exc

    history = payload["history"]
    return CheckpointState(
        model=model,
        optimizer=restored_optimizer,
        optimizer_state_dict=optimizer_state,
        iteration=payload["iteration"],
        config=config,
        history=history,
        train_losses=list(payload.get("train_losses", [])),
        val_losses=list(payload.get("val_losses", [])),
        tokenizer=payload["tokenizer"],
    )

