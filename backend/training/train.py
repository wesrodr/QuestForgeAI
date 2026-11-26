"""Ciclo FP32 de treinamento do MiniGPT com checkpoints opcionais/automáticos."""

from dataclasses import dataclass
import random
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import torch
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.model import MiniGPT
from backend.training.checkpoint import capture_rng_state, restore_rng_state, save_checkpoint
from backend.training.config import DEFAULT_CONFIG, TrainingConfig
from backend.training.evaluate import evaluate_model
from backend.training.prepare_data import DEFAULT_TOKENIZER, get_batch, prepare_data
from backend.training.tokenizer import CharacterTokenizer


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
    rng_state: Dict[str, Any]
    memory_history: List[Dict[str, Any]]
    sampling_coverage: Dict[str, Any]
    timing_history: List[Dict[str, float]]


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
        tie_embeddings=config.tie_embeddings,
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
    auto_checkpoint: bool = True,
    checkpoint_dir: Union[str, Path] = "checkpoints",
    checkpoint_interval: int = 50,
    rng_state: Optional[Dict[str, Any]] = None,
    tokenizer: Optional[CharacterTokenizer] = None,
) -> TrainingResult:
    """Treina e avalia o MiniGPT por ``config.max_iters`` atualizações.

    ``config`` pode ser uma instância personalizada para execuções curtas. A
    história inclui a avaliação inicial (step 0), avaliações periódicas e a
    avaliação final quando ela não coincide com um intervalo já registrado.
    """
    if tokenizer is None:
        tokenizer = DEFAULT_TOKENIZER
    if config.vocab_size != tokenizer.vocab_size:
        raise ValueError(
            f"config.vocab_size ({config.vocab_size}) não corresponde ao "
            f"tokenizador {tokenizer.version} ({tokenizer.vocab_size})."
        )
    if isinstance(log_interval, bool) or not isinstance(log_interval, int) or log_interval <= 0:
        raise ValueError("log_interval deve ser um inteiro maior que zero.")
    if isinstance(start_iteration, bool) or not isinstance(start_iteration, int) or not 0 <= start_iteration <= config.max_iters:
        raise ValueError("start_iteration deve estar entre zero e max_iters.")
    if isinstance(checkpoint_interval, bool) or not isinstance(checkpoint_interval, int) or checkpoint_interval <= 0:
        raise ValueError("checkpoint_interval deve ser um inteiro maior que zero.")
    if rng_state is None:
        set_seed(config.seed)
    if datasets is None:
        datasets = prepare_data(seed=config.seed, tokenizer=tokenizer)
    if not isinstance(datasets, dict) or not all(k in datasets for k in ("train", "val")):
        raise ValueError("datasets deve conter os splits 'train' e 'val'.")

    if model is None:
        model = build_model(config)
    else:
        if model.vocab_size != tokenizer.vocab_size:
            raise ValueError(
                f"O modelo usa vocab_size={model.vocab_size}, mas o tokenizador "
                f"{tokenizer.version} usa {tokenizer.vocab_size}."
            )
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
    generators = {"batch": batch_generator, "evaluation": evaluation_generator}
    restore_rng_state(rng_state, generators)
    history = list(history) if history is not None else []
    best_val_loss = min(
        (float(item["val_loss"]) for item in history if "val_loss" in item),
        default=float("inf"),
    )
    memory_history: List[Dict[str, Any]] = []
    timing_history: List[Dict[str, float]] = []
    run_started = time.perf_counter()
    sampling_coverage: Dict[str, Any] = {
        "record_sample_counts": [0] * len(datasets["train"]),
        "sampled_missions": 0,
        "real_target_tokens": 0,
    }
    last_checkpoint_iteration: Optional[int] = None

    if config.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(config.device)

    def record_memory(step: int) -> None:
        if config.device.type == "cuda" and torch.cuda.is_available():
            memory_history.append({
                "step": step,
                "device": str(config.device),
                "allocated_bytes": int(torch.cuda.memory_allocated(config.device)),
                "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(config.device)),
                "reserved_bytes": int(torch.cuda.memory_reserved(config.device)),
            })
        else:
            memory_history.append({
                "step": step,
                "device": str(config.device),
                "allocated_bytes": None,
                "peak_allocated_bytes": None,
                "reserved_bytes": None,
            })

    def save_auto_checkpoint(step: int) -> None:
        nonlocal last_checkpoint_iteration
        directory = Path(checkpoint_dir)
        directory.mkdir(parents=True, exist_ok=True)
        base_name = f"questforge_iter_{step:04d}"
        suffix = 0
        while True:
            name = f"{base_name}.pt" if suffix == 0 else f"{base_name}_{suffix:03d}.pt"
            target = directory / name
            try:
                save_checkpoint(
                    target,
                    model,
                    optimizer=optimizer,
                    iteration=step,
                    config=config,
                    history=history,
                    tokenizer_state=tokenizer.to_state(),
                    rng_state=capture_rng_state(generators=generators),
                )
                last_checkpoint_iteration = step
                print(f"checkpoint salvo: {target}", flush=True)
                return
            except FileExistsError:
                suffix += 1

    def record_evaluation(step: int) -> None:
        nonlocal best_val_loss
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
        for key, value in metrics.items():
            if key not in {"train", "val"}:
                entry[key] = value
        if not all(torch.isfinite(torch.tensor(entry[k])).item() for k in ("train_loss", "val_loss")):
            raise RuntimeError("A avaliação retornou uma perda não finita.")
        history.append(entry)
        print(
            f"step {step:>4}/{config.max_iters} | "
            f"train loss {entry['train_loss']:.4f} | val loss {entry['val_loss']:.4f}",
            flush=True,
        )
        record_memory(step)
        elapsed = time.perf_counter() - run_started
        timing_history.append({
            "step": float(step),
            "elapsed_seconds": elapsed,
            "mean_seconds_per_iteration_including_evaluation": elapsed / max(1, step - start_iteration),
        })
        if auto_checkpoint and entry["val_loss"] < best_val_loss:
            best_val_loss = entry["val_loss"]
            directory = Path(checkpoint_dir)
            directory.mkdir(parents=True, exist_ok=True)
            base_name = f"questforge_best_val_iter_{step:04d}"
            suffix = 0
            while True:
                name = f"{base_name}.pt" if suffix == 0 else f"{base_name}_{suffix:03d}.pt"
                target = directory / name
                try:
                    save_checkpoint(
                        target,
                        model,
                        optimizer=optimizer,
                        iteration=step,
                        config=config,
                        history=history,
                        tokenizer_state=tokenizer.to_state(),
                        rng_state=capture_rng_state(generators=generators),
                    )
                    print(f"melhor checkpoint de validação salvo: {target}", flush=True)
                    break
                except FileExistsError:
                    suffix += 1

    model.train()
    if not history or history[-1].get("step") != start_iteration:
        record_evaluation(start_iteration)
    for step in range(start_iteration + 1, config.max_iters + 1):
        batch_kwargs = {
            "datasets": datasets,
            "batch_size": config.batch_size,
            "block_size": config.block_size,
            "device": config.device,
            "generator": batch_generator,
        }
        if batch_fn is get_batch:
            batch_kwargs["coverage_tracker"] = sampling_coverage
        x, targets = batch_fn("train", **batch_kwargs)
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

        if auto_checkpoint and step < config.max_iters and step % checkpoint_interval == 0:
            save_auto_checkpoint(step)

    if not history or history[-1]["step"] != config.max_iters:
        record_evaluation(config.max_iters)
    if auto_checkpoint and last_checkpoint_iteration != config.max_iters:
        save_auto_checkpoint(config.max_iters)
    return TrainingResult(
        model=model,
        history=history,
        optimizer=optimizer,
        iteration=config.max_iters,
        config=config,
        rng_state=capture_rng_state(generators=generators),
        memory_history=memory_history,
        sampling_coverage=sampling_coverage,
        timing_history=timing_history,
    )


if __name__ == "__main__":
    train_model()

