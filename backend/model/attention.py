"""
attention.py - Mecanismo Multi-Head Self-Attention Causal (QuestForge)

Implementa a autoatenção com múltiplas cabeças e máscara causal triangular
inferior, garantindo que cada posição da sequência acesse apenas o próprio
token e tokens anteriores (sem vazamento de informações futuras).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    """
    Multi-Head Causal Self-Attention via Scaled Dot-Product Attention.
    """

    def __init__(
        self,
        n_embd: int = 128,
        n_head: int = 4,
        block_size: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        if n_embd % n_head != 0:
            raise ValueError(
                f"n_embd ({n_embd}) deve ser divisível por n_head ({n_head})."
            )

        self.n_embd = n_embd
        self.n_head = n_head
        self.head_size = n_embd // n_head
        self.block_size = block_size

        # Projeções lineares separadas para Query, Key e Value
        self.q_proj = nn.Linear(n_embd, n_embd)
        self.k_proj = nn.Linear(n_embd, n_embd)
        self.v_proj = nn.Linear(n_embd, n_embd)

        # Projeção final após concatenação das cabeças
        self.out_proj = nn.Linear(n_embd, n_embd)

        # Regularização
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        # Máscara causal triangular inferior armazenada como buffer (não é parâmetro treinável)
        self.register_buffer(
            "tril",
            torch.tril(torch.ones(block_size, block_size)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor de entrada com shape (B, T, C), onde C == n_embd.

        Returns:
            Tensor de saída com shape (B, T, C).
        """
        B, T, C = x.shape
        if T > self.block_size:
            raise ValueError(
                f"Comprimento da sequência ({T}) excede block_size ({self.block_size})."
            )

        # 1. Projeções lineares Q, K, V -> (B, T, C)
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # 2. Divisão em múltiplas cabeças: (B, T, n_head, head_size) -> (B, n_head, T, head_size)
        q = q.view(B, T, self.n_head, self.head_size).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_size).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_size).transpose(1, 2)

        # 3. Scaled Dot-Product Attention: (B, n_head, T, T)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_size))

        # 4. Aplicação da máscara causal (posições futuras recebem -inf antes do softmax)
        att = att.masked_fill(self.tril[:T, :T] == 0, float("-inf"))

        # 5. Softmax para obter pesos de probabilidade + Dropout
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)

        # 6. Ponderação dos Values -> (B, n_head, T, head_size)
        out = att @ v

        # 7. Reunião (concatenação) das cabeças -> (B, T, C)
        out = out.transpose(1, 2).contiguous().view(B, T, C)

        # 8. Projeção linear de saída + Dropout residual
        out = self.resid_dropout(self.out_proj(out))
        return out
