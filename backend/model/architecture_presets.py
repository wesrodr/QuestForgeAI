"""Presets reproduziveis para comparar MiniGPT sem alterar o modelo ativo."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from backend.model.minigpt import MiniGPT
# V3/V4 language-model checkpoints use the existing authored Byte-BPE snapshot,
# not the legacy 157-character tokenizer imported by MiniGPT's default args.
BYTE_BPE_VOCAB_SIZE = 4096


@dataclass(frozen=True)
class ArchitecturePreset:
    name: str
    n_layer: int
    n_embd: int
    n_head: int
    block_size: int
    vocab_size: int = BYTE_BPE_VOCAB_SIZE
    dropout: float = 0.1
    tie_embeddings: bool = True
    feedforward_multiplier: int = 4

    def __post_init__(self) -> None:
        if self.vocab_size != BYTE_BPE_VOCAB_SIZE:
            raise ValueError("Presets V4 devem preservar o vocabulário Byte-BPE existente.")
        if self.n_embd % self.n_head:
            raise ValueError("n_embd deve ser divisível por n_head.")
        if self.feedforward_multiplier != 4:
            raise ValueError("Esta implementação MiniGPT usa feed-forward 4x.")

    def build(self) -> MiniGPT:
        return MiniGPT(
            vocab_size=self.vocab_size,
            block_size=self.block_size,
            n_embd=self.n_embd,
            n_head=self.n_head,
            n_layer=self.n_layer,
            dropout=self.dropout,
            tie_embeddings=self.tie_embeddings,
        )

    def parameter_count_formula(self) -> int:
        """Conta embeddings, bias de saída, Pre-LN, atenção e MLP do MiniGPT."""
        d, v, c, layers = self.n_embd, self.vocab_size, self.block_size, self.n_layer
        embeddings = v * d + c * d
        output = v if self.tie_embeddings else v * d + v
        transformer_layers = layers * (12 * d * d + 13 * d)
        final_norm = 2 * d
        return embeddings + output + transformer_layers + final_norm

    def to_dict(self) -> dict:
        return asdict(self) | {"expected_parameters": self.parameter_count_formula()}


REFERENCE_V3 = ArchitecturePreset("reference_v3", 6, 256, 8, 256)
V4_A = ArchitecturePreset("v4_a", 8, 384, 8, 512)
V4_B = ArchitecturePreset("v4_b", 8, 512, 8, 512)

PRESETS = {p.name: p for p in (REFERENCE_V3, V4_A, V4_B)}
