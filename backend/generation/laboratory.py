"""Interface interativa de terminal para experimentar o MiniGPT treinado."""

from pathlib import Path
import time
from typing import Callable, Optional, Union

import torch

from backend.generation.generator import DEFAULT_CHECKPOINT, generate_text, load_generator


def _choose_device(input_fn: Callable[[str], str], output_fn: Callable[[str], None]) -> str:
    cuda_available = torch.cuda.is_available()
    default = "cuda:0" if cuda_available else "cpu"
    while True:
        selection = input_fn(
            f"Dispositivo [1=CUDA{', 2=CPU' if cuda_available else ' indisponível; 2=CPU'}; Enter={default}]: "
        ).strip().lower()
        if not selection:
            return default
        if selection in {"1", "cuda", "cuda:0"}:
            if cuda_available:
                return "cuda:0"
            output_fn("CUDA não está disponível neste ambiente. Escolha CPU.")
        elif selection in {"2", "cpu"}:
            return "cpu"
        else:
            output_fn("Opção inválida. Digite 1 para CUDA ou 2 para CPU.")


def _read_temperature(input_fn: Callable[[str], str], output_fn: Callable[[str], None]) -> float:
    while True:
        raw = input_fn("Temperatura (> 0) [0.8]: ").strip()
        if not raw:
            return 0.8
        try:
            value = float(raw)
            if value > 0 and value != float("inf") and value == value:
                return value
        except ValueError:
            pass
        output_fn("Temperatura inválida. Informe um número finito maior que zero.")


def _read_token_limit(input_fn: Callable[[str], str], output_fn: Callable[[str], None]) -> int:
    while True:
        raw = input_fn("Máximo de novos tokens [200]: ").strip()
        if not raw:
            return 200
        try:
            value = int(raw)
            if value >= 0:
                return value
        except ValueError:
            pass
        output_fn("Quantidade inválida. Informe um inteiro não negativo.")


def run_laboratory(
    checkpoint_path: Union[str, Path] = DEFAULT_CHECKPOINT,
    input_fn: Optional[Callable[[str], str]] = None,
    output_fn: Optional[Callable[[str], None]] = None,
) -> None:
    """Executa o laboratório; o modelo é carregado uma vez por sessão."""
    input_fn = input if input_fn is None else input_fn
    output_fn = print if output_fn is None else output_fn

    output_fn("=" * 64)
    output_fn("QUESTFORGE | LABORATÓRIO DE TESTES")
    output_fn("Geração experimental com o MiniGPT treinado")
    output_fn("=" * 64)
    device = _choose_device(input_fn, output_fn)
    checkpoint = Path(checkpoint_path)
    if not checkpoint.is_file():
        output_fn(f"Checkpoint não encontrado: {checkpoint}")
        return
    try:
        model, tokenizer = load_generator(checkpoint, device=device)
    except Exception as exc:
        output_fn(f"Falha ao carregar o checkpoint/modelo: {exc}")
        return

    output_fn(f"Checkpoint carregado: {checkpoint}")
    output_fn("Referência: iteração 500")
    output_fn(f"Dispositivo: {device}")
    prompt: Optional[str] = None
    temperature = 0.8
    max_new_tokens = 200

    while True:
        output_fn("\n1. Nova geração (digitar prompt)")
        output_fn("2. Alterar temperatura e limite de tokens")
        output_fn("3. Alterar prompt")
        output_fn("4. Gerar novamente com o prompt atual")
        output_fn("0. Sair")
        choice = input_fn("Escolha: ").strip()

        if choice == "0":
            output_fn("Laboratório encerrado.")
            return
        if choice == "1" or choice == "3":
            entered = input_fn("Prompt em português: ")
            if not entered.strip():
                output_fn("O prompt não pode estar vazio.")
                continue
            prompt = entered
            if choice == "3":
                continue
        elif choice == "2":
            temperature = _read_temperature(input_fn, output_fn)
            max_new_tokens = _read_token_limit(input_fn, output_fn)
            output_fn(f"Parâmetros atualizados: temperatura={temperature}, novos tokens={max_new_tokens}.")
            continue
        elif choice == "4":
            if prompt is None:
                output_fn("Digite um prompt primeiro usando a opção 1.")
                continue
        else:
            output_fn("Opção inválida.")
            continue

        output_fn(f"Prompt: {prompt}")
        output_fn(f"Temperatura: {temperature} | Máximo de novos tokens: {max_new_tokens}")
        output_fn(f"Dispositivo: {device}")
        started = time.perf_counter()
        try:
            generated = generate_text(
                model,
                tokenizer,
                prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
            )
        except Exception as exc:
            output_fn(f"Falha durante a geração: {exc}")
            continue
        elapsed = time.perf_counter() - started
        output_fn(f"Tempo de geração: {elapsed:.3f} s")
        output_fn("--- Texto gerado ---")
        output_fn(generated)
        output_fn("--------------------")


if __name__ == "__main__":
    run_laboratory()
