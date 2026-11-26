"""Avaliação das perdas do MiniGPT nos splits de treino e validação."""

from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from backend.training.config import DEFAULT_CONFIG, TrainingConfig
from backend.training.prepare_data import get_batch
from backend.training.prepare_data import PADDING_TOKEN_ID
from backend.training.tokenizer import CharacterTokenizer, _default_tokenizer


BatchFunction = Callable[..., Tuple[torch.Tensor, torch.Tensor]]
FIELD_TAGS = ("TEMA", "DIFICULDADE", "TIPO", "TITULO", "CONTEXTO", "OBJETIVO", "OBSTACULO", "RECOMPENSA")


def _target_categories(token_ids: torch.Tensor, tokenizer: CharacterTokenizer) -> List[str]:
    text = tokenizer.decode(token_ids.tolist())
    labels = ["delimiter"] * len(text)
    offset = 0
    for line in text.splitlines(keepends=True):
        body = line[:-1] if line.endswith("\n") else line
        category = "structural_tag"
        for tag in FIELD_TAGS:
            prefix = f"[{tag}] "
            if body.startswith(prefix):
                labels[offset : offset + len(prefix)] = ["structural_tag"] * len(prefix)
                labels[offset + len(prefix) : offset + len(body)] = [f"field_{tag}"] * (len(body) - len(prefix))
                break
        offset += len(body) + (1 if line.endswith("\n") else 0)
    return labels


def evaluate_split_full(
    model: nn.Module,
    sequences: List[torch.Tensor],
    block_size: int,
    batch_size: int,
    device,
    tokenizer: CharacterTokenizer = _default_tokenizer,
) -> Dict[str, object]:
    """Avalia cada transição uma vez, em ordem, com contexto reiniciado nos blocos.

    Janelas não atravessam missões. Nas últimas janelas de cada registro, somente
    as entradas são completadas à direita; targets -100 não entram nas métricas.
    Loss agregada é a soma das perdas dividida pelo total de targets válidos.
    """
    if block_size <= 0 or batch_size <= 0:
        raise ValueError("block_size e batch_size devem ser positivos.")
    examples = []
    expected_tokens = 0
    for sequence in sequences:
        if len(sequence) < 2:
            raise ValueError("Cada registro avaliado precisa ter ao menos uma transição.")
        categories = _target_categories(sequence, tokenizer)
        expected_tokens += len(sequence) - 1
        for start in range(0, len(sequence) - 1, block_size):
            count = min(block_size, len(sequence) - 1 - start)
            x = torch.full((block_size,), PADDING_TOKEN_ID, dtype=torch.long)
            y = torch.full((block_size,), -100, dtype=torch.long)
            x[:count] = sequence[start : start + count]
            y[:count] = sequence[start + 1 : start + count + 1]
            labels = categories[start + 1 : start + count + 1] + [None] * (block_size - count)
            examples.append((x, y, labels))

    category_totals: Dict[str, Dict[str, float]] = {}
    total_loss = 0.0
    total_correct = 0
    total_tokens = 0
    previous_training = model.training
    try:
        model.eval()
        with torch.inference_mode():
            for begin in range(0, len(examples), batch_size):
                batch = examples[begin : begin + batch_size]
                x = torch.stack([item[0] for item in batch]).to(device)
                targets = torch.stack([item[1] for item in batch]).to(device)
                logits, _ = model(x)
                losses = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    targets.reshape(-1), ignore_index=-100, reduction="none",
                ).reshape_as(targets)
                predictions = logits.argmax(dim=-1)
                for row, (_, target, labels) in enumerate(batch):
                    valid = target.ne(-100).to(device)
                    row_loss = losses[row]
                    row_correct = predictions[row].eq(target.to(device))
                    count = int(valid.sum().item())
                    total_loss += float(row_loss[valid].sum().item())
                    total_correct += int(row_correct[valid].sum().item())
                    total_tokens += count
                    for position, category in enumerate(labels):
                        if category is None:
                            continue
                        aggregate = category_totals.setdefault(category, {"loss_sum": 0.0, "correct": 0, "count": 0})
                        aggregate["loss_sum"] += float(row_loss[position].item())
                        aggregate["correct"] += int(row_correct[position].item())
                        aggregate["count"] += 1
    finally:
        model.train(previous_training)
    if total_tokens != expected_tokens or total_tokens == 0:
        raise RuntimeError(f"Cobertura de avaliação inconsistente: {total_tokens} targets para {expected_tokens} esperados.")
    categories = {
        name: {
            "count": int(values["count"]),
            "mean_cross_entropy": values["loss_sum"] / values["count"],
            "top1_accuracy": values["correct"] / values["count"],
        }
        for name, values in category_totals.items()
    }
    return {
        "loss": total_loss / total_tokens,
        "top1_accuracy": total_correct / total_tokens,
        "records": len(sequences),
        "tokens": total_tokens,
        "windows": len(examples),
        "categories": categories,
    }


def evaluate_complete_splits(
    model: nn.Module,
    datasets: Dict[str, List[torch.Tensor]],
    config: TrainingConfig,
    tokenizer: CharacterTokenizer = _default_tokenizer,
    batch_fn: Optional[BatchFunction] = None,
    generator: Optional[torch.Generator] = None,
) -> Dict[str, object]:
    """Avaliação determinística completa de train e validation, sem usar test."""
    if not isinstance(datasets, dict) or not all(k in datasets for k in ("train", "val")):
        raise ValueError("datasets deve conter os splits 'train' e 'val'.")
    result: Dict[str, object] = {}
    for split in ("train", "val"):
        metrics = evaluate_split_full(
            model, datasets[split], config.block_size, config.batch_size,
            config.device, tokenizer=tokenizer,
        )
        result[split] = metrics["loss"]
        result[f"{split}_metrics"] = metrics
    return result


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

