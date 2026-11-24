"""Ciclo de treinamento FP32 do MiniGPT, sem checkpoint ou geração."""

from dataclasses import dataclass
import random
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import torch
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.model import MiniGPT
from backend.training.config import DEFAULT_CONFIG, TrainingConfig
from backend.training.evaluate import evaluate_model
from backend.training.prepare_data import get_batch, prepare_data


BatchFunction = Callable[..., Tuple[torch.Tensor, torch.Tensor]]
EvaluationFunction = Callable[..., Dict[str, float]]


@dataclass
class TrainingResult:
    """Saída em memória de uma execução curta ou completa de treinamento."""

    model: MiniGPT
    history: List[Dict[str, float]]
    optimizer: torch.optim.Optimizer
    iteration: int
    config: TrainingConfig


def set_seed(seed: int) -> None:
    """Inicializa geradores Python e PyTorch para reprodutibilidade."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(config: TrainingConfig = DEFAULT_CONFIG) -> MiniGPT:
    """Cria MiniGPT com arquitetura e tipo definidos na configuração."""
    model = MiniGPT(
        vocab_size=config.vocab_size,
        block_size=config.block_size,
        n_embd=config.n_embd,
        n_head=config.n_head,
        n_layer=config.n_layer,
        dropout=config.dropout,
    )
    return model.to(device=config.device, dtype=config.dtype)


def train_model(
    config: TrainingConfig = DEFAULT_CONFIG,
    datasets: Optional[Dict[str, List[torch.Tensor]]] = None,
    model: Optional[MiniGPT] = None,
    batch_fn: BatchFunction = get_batch,
    evaluation_fn: EvaluationFunction = evaluate_model,
    log_interval: int = 1,
    start_iteration: int = 0,
    optimizer_state_dict: Optional[dict] = None,
    history: Optional[List[Dict[str, float]]] = None,
) -> TrainingResult:
    """Treina e avalia o MiniGPT por ``config.max_iters`` atualizações.

    ``config`` pode ser uma instância personalizada para execuções curtas. A
    história inclui a avaliação inicial (step 0), avaliações periódicas e a
    avaliação final quando ela não coincide com um intervalo já registrado.
    """
    if isinstance(log_interval, bool) or not isinstance(log_interval, int) or log_interval <= 0:
        raise ValueError("log_interval deve ser um inteiro maior que zero.")
    if isinstance(start_iteration, bool) or not isinstance(start_iteration, int) or not 0 <= start_iteration <= config.max_iters:
        raise ValueError("start_iteration deve estar entre zero e max_iters.")
    set_seed(config.seed)
    if datasets is None:
        datasets = prepare_data(seed=config.seed)
    if not isinstance(datasets, dict) or not all(k in datasets for k in ("train", "val")):
        raise ValueError("datasets deve conter os splits 'train' e 'val'.")

    if model is None:
        model = build_model(config)
    else:
        model = model.to(device=config.device, dtype=config.dtype)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    if optimizer_state_dict is not None:
        optimizer.load_state_dict(optimizer_state_dict)
    batch_generator = torch.Generator(device="cpu").manual_seed(config.seed)
    evaluation_generator = torch.Generator(device="cpu").manual_seed(config.seed + 1)
    history = list(history) if history is not None else []

    def record_evaluation(step: int) -> None:
        metrics = evaluation_fn(
            model,
            datasets,
            config=config,
            batch_fn=batch_fn,
            generator=evaluation_generator,
        )
        entry = {
            "step": step,
            "train_loss": float(metrics["train"]),
            "val_loss": float(metrics["val"]),
        }
        if not all(torch.isfinite(torch.tensor(entry[k])).item() for k in ("train_loss", "val_loss")):
            raise RuntimeError("A avaliação retornou uma perda não finita.")
        history.append(entry)
        print(
            f"step {step:>4}/{config.max_iters} | "
            f"train loss {entry['train_loss']:.4f} | val loss {entry['val_loss']:.4f}",
            flush=True,
        )

    model.train()
    if not history or history[-1].get("step") != start_iteration:
        record_evaluation(start_iteration)
    for step in range(start_iteration + 1, config.max_iters + 1):
        x, targets = batch_fn(
            "train",
            datasets=datasets,
            batch_size=config.batch_size,
            block_size=config.block_size,
            device=config.device,
            generator=batch_generator,
        )
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(x, targets)
        if loss is None or loss.ndim != 0 or not torch.isfinite(loss).item():
            raise RuntimeError(f"Loss de treinamento inválida na iteração {step}.")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        optimizer.step()

        if step % config.eval_interval == 0:
            record_evaluation(step)
        elif step % log_interval == 0:
            print(f"step {step:>4}/{config.max_iters} | train loss {loss.item():.4f}", flush=True)

    if not history or history[-1]["step"] != config.max_iters:
        record_evaluation(config.max_iters)
    return TrainingResult(
        model=model,
        history=history,
        optimizer=optimizer,
        iteration=config.max_iters,
        config=config,
    )


if __name__ == "__main__":
    train_model()

