"""Target-only causal batches for instruction-conditioned MiniGPT training."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import torch


@dataclass(frozen=True)
class EncodedConditionedExample:
    record_id: str
    variant: str
    token_ids: tuple[int, ...]
    prompt_tokens: int

    @property
    def input_tokens(self) -> int:
        return len(self.token_ids) - 1

    @property
    def target_tokens(self) -> int:
        return len(self.token_ids) - self.prompt_tokens


def encode_conditioned_example(
    record_id: str,
    variant: str,
    prompt: str,
    target: str,
    encode: Callable[[str], Sequence[int]],
    block_size: int,
) -> EncodedConditionedExample:
    """Encode prompt+answer without truncation, rejecting overlong records."""
    if not prompt.strip() or not target:
        raise ValueError("Prompt e alvo devem ser não vazios.")
    if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size <= 0:
        raise ValueError("block_size deve ser um inteiro positivo.")
    prompt_ids = tuple(int(x) for x in encode(prompt))
    target_ids = tuple(int(x) for x in encode(target))
    if not prompt_ids or not target_ids:
        raise ValueError("Prompt e alvo devem produzir tokens.")
    ids = prompt_ids + target_ids
    if len(ids) - 1 > block_size:
        raise ValueError(
            f"Exemplo {record_id}/{variant} excede a janela: "
            f"{len(ids)-1}>{block_size}; nenhum token foi truncado."
        )
    return EncodedConditionedExample(record_id, variant, ids, len(prompt_ids))


def collate_conditioned(
    examples: Sequence[EncodedConditionedExample],
    indices: Sequence[int],
    device: torch.device | str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create shifted causal inputs and answer-only labels; padding is ignored."""
    if not examples or not indices:
        raise ValueError("O lote deve conter ao menos um exemplo.")
    selected = [examples[int(i)] for i in indices]
    width = max(example.input_tokens for example in selected)
    x = torch.zeros((len(selected), width), dtype=torch.long)
    y = torch.full((len(selected), width), -100, dtype=torch.long)
    for row, example in enumerate(selected):
        ids = torch.tensor(example.token_ids, dtype=torch.long)
        length = len(ids) - 1
        x[row, :length] = ids[:-1]
        y[row, :length] = ids[1:]
        # Input positions before the final prompt token cannot carry loss.
        answer_start = example.prompt_tokens - 1
        y[row, :answer_start] = -100
    if not bool((y != -100).any()):
        raise ValueError("O lote não contém tokens de resposta supervisionados.")
    return x.to(device), y.to(device)


def supervised_token_count(examples: Sequence[EncodedConditionedExample]) -> int:
    return sum(example.target_tokens for example in examples)
