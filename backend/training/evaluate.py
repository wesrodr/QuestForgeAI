"""Avaliação das perdas do MiniGPT nos splits de treino e validação."""

from typing import Callable, Dict, List, Optional, Tuple

import torch
from torch import nn

from backend.training.config import DEFAULT_CONFIG, TrainingConfig
from backend.training.prepare_data import get_batch


BatchFunction = Callable[..., Tuple[torch.Tensor, torch.Tensor]]


def evaluate_model(
    model: nn.Module,
    datasets: Dict[str, List[torch.Tensor]],
    config: TrainingConfig = DEFAULT_CONFIG,
    batch_fn: BatchFunction = get_batch,
    generator: Optional[torch.Generator] = None,
) -> Dict[str, float]:
    """Retorna perda média para train e val sem alterar pesos ou modo final.

    A função assume que modelo e lotes usam ``config.device``. O gerador
    opcional deve ser compatível com o gerador CPU usado por ``get_batch``.
    """
    if not isinstance(datasets, dict) or not all(k in datasets for k in ("train", "val")):
        raise ValueError("datasets deve conter os splits 'train' e 'val'.")
    previous_training = model.training
    losses: Dict[str, float] = {}
    try:
        model.eval()
        with torch.no_grad():
            for split in ("train", "val"):
                split_losses = []
                for _ in range(config.eval_iters):
                    x, targets = batch_fn(
                        split,
                        datasets=datasets,
                        batch_size=config.batch_size,
                        block_size=config.block_size,
                        device=config.device,
                        generator=generator,
                    )
                    _, loss = model(x, targets)
                    if loss is None or loss.ndim != 0 or not torch.isfinite(loss).item():
                        raise RuntimeError(f"Loss inválida durante avaliação do split {split!r}.")
                    split_losses.append(loss.detach())
                losses[split] = torch.stack(split_losses).mean().item()
    finally:
        model.train(previous_training)
    return losses

