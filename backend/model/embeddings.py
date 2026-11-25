"""
embeddings.py - Camadas de Token Embedding e Positional Embedding (QuestForge)

Este módulo implementa as duas camadas iniciais do MiniGPT responsáveis por
converter índices inteiros de caracteres em vetores densos contínuos e injetar
informação de ordem posicional na sequência.
"""

from typing import Optional, Union

import torch
import torch.nn as nn

from backend.training.tokenizer import vocab_size as TOKENIZER_VOCAB_SIZE


class TokenEmbedding(nn.Module):
    """
    Converte índices inteiros de tokens (B, T) em vetores densos (B, T, C),
    onde C = n_embd.
    """

    def __init__(self, vocab_size: int = TOKENIZER_VOCAB_SIZE, n_embd: int = 128):
        super().__init__()
        if vocab_size <= 0 or n_embd <= 0:
            raise ValueError("vocab_size e n_embd devem ser maiores que zero.")
        self.vocab_size = vocab_size
        self.n_embd = n_embd
        self.embedding = nn.Embedding(vocab_size, n_embd)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """
        Args:
            idx: Tensor inteiro de formato (B, T) com valores em [0, vocab_size - 1].

        Returns:
            Tensor float de formato (B, T, n_embd) no mesmo dispositivo da entrada.
        """
        if idx.dim() != 2:
            raise ValueError(
                f"TokenEmbedding espera tensor 2D (B, T), recebido shape {tuple(idx.shape)}."
            )
        if idx.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
            raise TypeError(f"TokenEmbedding espera tensor inteiro, recebido {idx.dtype}.")

        if idx.numel() > 0:
            min_val = int(idx.min().item())
            max_val = int(idx.max().item())
            if min_val < 0 or max_val >= self.vocab_size:
                raise ValueError(
                    f"Índices fora do vocabulário [0, {self.vocab_size - 1}]: "
                    f"min={min_val}, max={max_val}."
                )

        return self.embedding(idx)


class PositionalEmbedding(nn.Module):
    """
    Gera embeddings posicionais aprendíveis para sequências de comprimento até block_size.
    """

    def __init__(self, block_size: int = 64, n_embd: int = 128):
        super().__init__()
        if block_size <= 0 or n_embd <= 0:
            raise ValueError("block_size e n_embd devem ser maiores que zero.")
        self.block_size = block_size
        self.n_embd = n_embd
        self.embedding = nn.Embedding(block_size, n_embd)

    def forward(
        self,
        seq_len: Union[int, torch.Tensor],
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        """
        Args:
            seq_len: Comprimento T da sequência (int) ou tensor 2D (B, T) do qual T é extraído.
            device: Dispositivo de destino. Se None, usa o dispositivo dos pesos da camada.

        Returns:
            Tensor float de formato (T, n_embd), compatível para soma (broadcast) com (B, T, n_embd).
        """
        if isinstance(seq_len, torch.Tensor):
            if seq_len.dim() != 2:
                raise ValueError(
                    f"Quando um tensor é passado, espera-se 2D (B, T), recebido {tuple(seq_len.shape)}."
                )
            if device is None:
                device = seq_len.device
            t_len = seq_len.size(1)
        else:
            t_len = int(seq_len)

        if t_len <= 0:
            raise ValueError(f"O comprimento da sequência deve ser > 0, recebido: {t_len}.")
        if t_len > self.block_size:
            raise ValueError(
                f"Comprimento da sequência ({t_len}) excede block_size ({self.block_size})."
            )

        target_device = device if device is not None else self.embedding.weight.device
        positions = torch.arange(t_len, device=target_device, dtype=torch.long)
        return self.embedding(positions)
