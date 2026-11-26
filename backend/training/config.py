"""Configuração central do futuro treinamento do QuestForge MiniGPT."""

from dataclasses import dataclass, field
import math

import torch

from backend.training.tokenizer import vocab_size as TOKENIZER_VOCAB_SIZE


def _default_device() -> torch.device:
    """Seleciona CUDA quando disponível e CPU nos demais casos."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass(frozen=True)
class TrainingConfig:
    """Hiperparâmetros do modelo e do futuro processo de treinamento.

    Cada instância é independente e pode ser personalizada por argumentos,
    sem modificar os valores da instância padrão.
    """

    batch_size: int = 16
    block_size: int = 64
    learning_rate: float = 0.0003
    max_iters: int = 500
    eval_interval: int = 50
    eval_iters: int = 20
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    seed: int = 42
    dropout: float = 0.1
    n_embd: int = 128
    n_head: int = 4
    n_layer: int = 4
    vocab_size: int = TOKENIZER_VOCAB_SIZE
    tie_embeddings: bool = False
    optimizer_name: str = "AdamW"
    dtype: torch.dtype = torch.float32
    device: torch.device = field(default_factory=_default_device)

    def __post_init__(self) -> None:
        positive_ints = (
            "batch_size", "block_size", "max_iters", "eval_interval",
            "eval_iters", "n_embd", "n_head", "n_layer", "vocab_size",
        )
        for name in positive_ints:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} deve ser um inteiro maior que zero.")

        if self.n_embd % self.n_head != 0:
            raise ValueError("n_embd deve ser divisível por n_head para o MiniGPT.")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed deve ser um inteiro não negativo.")

        for name in ("learning_rate", "weight_decay", "grad_clip", "dropout"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} deve ser um número finito.")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate deve ser maior que zero.")
        if self.weight_decay < 0:
            raise ValueError("weight_decay não pode ser negativo.")
        if self.grad_clip <= 0:
            raise ValueError("grad_clip deve ser maior que zero.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout deve estar no intervalo [0, 1).")
        if self.dtype is not torch.float32:
            raise ValueError("Esta etapa fixa a precisão em FP32 (torch.float32).")
        if not isinstance(self.tie_embeddings, bool):
            raise TypeError("tie_embeddings deve ser booleano.")
        if not isinstance(self.device, (str, torch.device)):
            raise TypeError("device deve ser uma string ou torch.device.")
        object.__setattr__(self, "device", torch.device(self.device))
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA foi solicitada, mas não está disponível neste ambiente.")


DEFAULT_CONFIG = TrainingConfig()

