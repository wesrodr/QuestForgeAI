"""Arquitetura de linguagem MiniGPT, sem treinamento ou geração."""

import torch
import torch.nn as nn

from backend.model.embeddings import PositionalEmbedding, TokenEmbedding
from backend.model.transformer_block import TransformerBlock
from backend.training.tokenizer import vocab_size as TOKENIZER_VOCAB_SIZE


_INTEGER_DTYPES = (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)


class MiniGPT(nn.Module):
    """Prediz logits do próximo token em cada posição da entrada."""

    def __init__(
        self,
        vocab_size: int = TOKENIZER_VOCAB_SIZE,
        block_size: int = 64,
        n_embd: int = 128,
        n_head: int = 4,
        n_layer: int = 4,
        dropout: float = 0.1,
        tie_embeddings: bool = False,
    ):
        super().__init__()
        if vocab_size <= 0 or block_size <= 0 or n_embd <= 0 or n_head <= 0 or n_layer <= 0:
            raise ValueError("vocab_size, block_size, n_embd, n_head e n_layer devem ser positivos.")
        if n_embd % n_head != 0:
            raise ValueError(f"n_embd ({n_embd}) deve ser divisível por n_head ({n_head}).")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout deve estar em [0, 1).")
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.n_embd = n_embd
        self.token_embedding = TokenEmbedding(vocab_size, n_embd)
        self.position_embedding = PositionalEmbedding(block_size, n_embd)
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(n_embd, n_head, block_size, dropout) for _ in range(n_layer)]
        )
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)
        self.tie_embeddings = bool(tie_embeddings)
        if self.tie_embeddings:
            self.lm_head.weight = self.token_embedding.embedding.weight
            # Tied embeddings feed both the residual stream and the softmax.
            # A standard unit-scale nn.Embedding makes initial logits explode
            # when vocab_size is in the thousands; use the GPT-style small init.
            nn.init.normal_(self.token_embedding.embedding.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.position_embedding.embedding.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor = None, attention_mask: torch.Tensor = None):
        if not isinstance(idx, torch.Tensor) or idx.dim() != 2:
            raise ValueError("idx deve ser um tensor de tokens com formato (B, T).")
        if idx.dtype not in _INTEGER_DTYPES:
            raise TypeError(f"idx deve ter tipo inteiro, recebido {idx.dtype}.")
        batch, seq_len = idx.shape
        if batch == 0 or seq_len == 0:
            raise ValueError("idx não pode ter batch ou sequência vazios.")
        if seq_len > self.block_size:
            raise ValueError(f"Sequência ({seq_len}) excede block_size ({self.block_size}).")
        # Reutiliza a validação de faixa já implementada pelo TokenEmbedding.
        x = self.token_embedding(idx)
        if attention_mask is not None:
            if attention_mask.shape != (batch, seq_len) or attention_mask.dtype != torch.bool:
                raise ValueError("attention_mask deve ser bool com shape (B, T), True para tokens válidos.")
            if attention_mask.device != idx.device or not bool(attention_mask.any(dim=1).all()):
                raise ValueError("attention_mask deve estar no dispositivo de idx e cada sequência precisa de token válido.")
        if targets is not None:
            if not isinstance(targets, torch.Tensor) or targets.dim() != 2:
                raise ValueError("targets deve ser um tensor com formato (B, T).")
            if targets.shape != idx.shape:
                raise ValueError(f"targets deve ter shape {tuple(idx.shape)}, recebido {tuple(targets.shape)}.")
            if targets.dtype not in _INTEGER_DTYPES:
                raise TypeError(f"targets deve ter tipo inteiro, recebido {targets.dtype}.")
            if targets.device != idx.device:
                raise ValueError("idx e targets devem estar no mesmo dispositivo.")
            valid_targets = targets != -100
            if not valid_targets.any().item():
                raise ValueError("targets deve conter ao menos uma posição válida.")
            if valid_targets.any().item() and (
                int(targets[valid_targets].min().item()) < 0
                or int(targets[valid_targets].max().item()) >= self.vocab_size
            ):
                raise ValueError(f"targets deve estar no intervalo [0, {self.vocab_size - 1}] ou usar ignore_index=-100.")

        if attention_mask is not None:
            positions = (attention_mask.long().cumsum(dim=1) - 1).clamp_min(0)
            positional = self.position_embedding.embedding(positions)
        else:
            positional = self.position_embedding(seq_len, device=idx.device)
        x = self.dropout(x + positional)
        for block in self.blocks:
            x = block(x, attention_mask=attention_mask)
        logits = self.lm_head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = nn.functional.cross_entropy(
                logits.reshape(batch * seq_len, self.vocab_size),
                targets.reshape(batch * seq_len).long(),
                ignore_index=-100,
            )
        return logits, loss
