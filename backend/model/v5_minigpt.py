"""Independent V5 decoder-only model using the project's authored GPT blocks."""
from __future__ import annotations

import torch
from torch import nn

from backend.model.embeddings import PositionalEmbedding, TokenEmbedding
from backend.model.transformer_block import TransformerBlock


class MiniGPTV5(nn.Module):
    def __init__(self, vocab_size: int = 8192, block_size: int = 512, n_embd: int = 256,
                 n_head: int = 4, n_layer: int = 6, dropout: float = 0.1,
                 tie_embeddings: bool = True):
        super().__init__()
        if vocab_size != 8192 or (block_size, n_embd, n_head, n_layer) != (512, 256, 4, 6):
            raise ValueError("MiniGPT V5 configuration is frozen to the approved 8192/512/256/4/6 design.")
        self.vocab_size, self.block_size, self.n_embd = vocab_size, block_size, n_embd
        self.n_head, self.n_layer, self.dropout_rate = n_head, n_layer, dropout
        self.token_embedding = TokenEmbedding(vocab_size, n_embd)
        self.position_embedding = PositionalEmbedding(block_size, n_embd)
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([TransformerBlock(n_embd, n_head, block_size, dropout) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)
        self.tie_embeddings = tie_embeddings
        if tie_embeddings:
            self.lm_head.weight = self.token_embedding.embedding.weight
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None: nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None,
                attention_mask: torch.Tensor | None = None):
        batch, length = idx.shape
        if length == 0 or length > self.block_size:
            raise ValueError("Input sequence length must be in [1, block_size].")
        x = self.token_embedding(idx)
        if attention_mask is not None:
            if attention_mask.shape != idx.shape or attention_mask.dtype != torch.bool:
                raise ValueError("attention_mask must be boolean with input shape.")
            positions = (attention_mask.long().cumsum(1) - 1).clamp_min(0)
            pos = self.position_embedding.embedding(positions)
        else:
            pos = self.position_embedding(length, idx.device)
        x = self.dropout(x + pos)
        for block in self.blocks: x = block(x, attention_mask=attention_mask)
        logits = self.lm_head(self.ln_f(x))
        loss = None
        if targets is not None:
            if targets.shape != idx.shape:
                raise ValueError("targets must be shifted externally and have the input shape.")
            if not targets.ne(-100).any():
                raise ValueError("targets must contain at least one non-masked token.")
            loss = nn.functional.cross_entropy(logits.reshape(-1, self.vocab_size), targets.reshape(-1).long(), ignore_index=-100)
        return logits, loss

    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 64, *, temperature: float = 1.0,
                 top_k: int | None = None, generator: torch.Generator | None = None) -> torch.Tensor:
        if input_ids.ndim != 2: raise ValueError("input_ids must have shape (batch, time).")
        for _ in range(max_new_tokens):
            context = input_ids[:, -self.block_size:]
            logits, _ = self(context)
            next_logits = logits[:, -1] / max(temperature, 1e-5)
            if top_k is not None:
                cutoff = torch.topk(next_logits, min(top_k, next_logits.size(-1)), dim=-1).values[:, -1:]
                next_logits = next_logits.masked_fill(next_logits < cutoff, -torch.inf)
            probabilities = torch.softmax(next_logits, dim=-1)
            token = torch.multinomial(probabilities, 1, generator=generator)
            input_ids = torch.cat((input_ids, token), dim=1)
        return input_ids


def trainable_parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
