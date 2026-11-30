"""Bloco Transformer decoder-only com normalização Pre-LN."""

import torch
import torch.nn as nn

from backend.model.attention import MultiHeadAttention
from backend.model.feedforward import FeedForward


class TransformerBlock(nn.Module):
    """Atenção causal e rede feedforward com conexões residuais (B, T, C)."""

    def __init__(
        self,
        n_embd: int = 128,
        n_head: int = 4,
        block_size: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        if n_embd <= 0 or n_head <= 0 or n_embd % n_head != 0:
            raise ValueError("n_embd e n_head devem ser positivos e n_embd divisível por n_head.")
        if block_size <= 0 or not 0.0 <= dropout < 1.0:
            raise ValueError("block_size deve ser positivo e dropout deve estar em [0, 1).")
        self.n_embd = n_embd
        self.block_size = block_size
        self.ln1 = nn.LayerNorm(n_embd)
        self.attention = MultiHeadAttention(n_embd, n_head, block_size, dropout)
        self.ln2 = nn.LayerNorm(n_embd)
        self.feedforward = FeedForward(n_embd, dropout)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor = None) -> torch.Tensor:
        if x.dim() != 3 or x.size(-1) != self.n_embd:
            raise ValueError(f"Esperado tensor (B, T, {self.n_embd}), recebido {tuple(x.shape)}.")
        if x.size(1) == 0 or x.size(1) > self.block_size:
            raise ValueError(f"T deve estar entre 1 e block_size ({self.block_size}).")
        x = x + self.attention(self.ln1(x), attention_mask=attention_mask)
        x = x + self.feedforward(self.ln2(x))
        return x
