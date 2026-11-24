"""
feedforward.py - Rede FeedForward Position-Wise (QuestForge)

Implementa a rede neural densa aplicada de forma independente a cada posição
da sequência após a camada de atenção, utilizando expansão 4x e ativação GELU.
"""

import torch
import torch.nn as nn


class FeedForward(nn.Module):
    """
    Rede FeedForward: Linear(n_embd -> 4*n_embd) -> GELU -> Linear(4*n_embd -> n_embd) -> Dropout.
    """

    def __init__(self, n_embd: int = 128, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor de formato (B, T, n_embd).

        Returns:
            Tensor de formato (B, T, n_embd).
        """
        return self.net(x)
