"""Carregamento e geração autoregressiva para o MiniGPT do QuestForge."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Union

import torch

from backend.training.checkpoint import load_checkpoint
from backend.training.tokenizer import LEGACY_TOKENIZER_VERSION, UNICODE_NORMALIZATION


DEFAULT_CHECKPOINT = (
    Path(__file__).resolve().parents[2]
    / "checkpoints"
    / "questforge_iter_0500.pt"
)


@dataclass(frozen=True)
class CheckpointTokenizer:
    """Tokenizador de caracteres reconstruído com os mapas do checkpoint."""

    stoi: Dict[str, int]
    itos: Dict[int, str]
    version: str = LEGACY_TOKENIZER_VERSION
    normalization: str = "legacy-unspecified"

    @classmethod
    def from_state(cls, state: dict) -> "CheckpointTokenizer":
        if state.get("version") == "questforge-byte-bpe-v1":
            from backend.training.byte_bpe import ByteBPETokenizer
            return ByteBPETokenizer.from_state(state)
        try:
            stoi = {str(char): int(index) for char, index in state["stoi"].items()}
            itos = {int(index): str(char) for index, char in state["itos"].items()}
        except (KeyError, AttributeError, TypeError, ValueError) as exc:
            raise ValueError("O checkpoint não contém mapas de tokenizador válidos.") from exc
        if not stoi or len(stoi) != len(itos):
            raise ValueError("Os mapas do tokenizador do checkpoint estão vazios ou inconsistentes.")
        expected_stoi = {char: index for index, char in sorted(itos.items())}
        if sorted(itos) != list(range(len(itos))) or stoi != expected_stoi:
            raise ValueError("Os mapas do tokenizador do checkpoint não são contíguos ou bijetivos.")
        version = state.get("version", LEGACY_TOKENIZER_VERSION)
        normalization = state.get("normalization", UNICODE_NORMALIZATION if version != LEGACY_TOKENIZER_VERSION else "legacy-unspecified")
        return cls(stoi=stoi, itos=itos, version=version, normalization=normalization)

    def encode(self, text: str) -> List[int]:
        try:
            return [self.stoi[char] for char in text]
        except KeyError as exc:
            char = exc.args[0]
            raise KeyError(
                f"Caractere não suportado pelo vocabulário {self.version}: "
                f"{char!r} (U+{ord(char):04X})."
            ) from exc

    def decode(self, ids: List[int]) -> str:
        try:
            return "".join(self.itos[int(index)] for index in ids)
        except (KeyError, ValueError, TypeError) as exc:
            raise KeyError(f"ID de token desconhecido: {exc.args[0]!r}") from exc


def load_generator(
    checkpoint_path: Union[str, Path] = DEFAULT_CHECKPOINT,
    device: Union[str, torch.device] = "cuda:0" if torch.cuda.is_available() else "cpu",
) -> Tuple[torch.nn.Module, CheckpointTokenizer]:
    """Carrega pesos e vocabulário do checkpoint, sem restaurar o otimizador."""
    target_device = torch.device(device)
    if target_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"Dispositivo CUDA solicitado, mas indisponível: {target_device}.")
    state = load_checkpoint(checkpoint_path, map_location=target_device, restore_optimizer=False)
    tokenizer = CheckpointTokenizer.from_state(state.tokenizer)
    tokenizer_size = getattr(tokenizer, "vocab_size", len(getattr(tokenizer, "stoi", {})))
    if tokenizer_size != state.model.vocab_size:
        raise ValueError("O vocabulário do checkpoint não corresponde ao MiniGPT.")
    state.model.eval()
    return state.model, tokenizer


def generate_text(
    model: torch.nn.Module,
    tokenizer,
    prompt: str,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int = None,
    stop_marker: str = None,
    greedy: bool = False,
) -> str:
    """Gera texto amostrando um token por passo e devolve prompt mais continuação."""
    if not isinstance(prompt, str):
        raise TypeError("prompt deve ser uma string.")
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 0:
        raise ValueError("max_new_tokens deve ser um inteiro não negativo.")
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
        raise TypeError("temperature deve ser um número maior que zero.")
    if not torch.isfinite(torch.tensor(float(temperature))) or temperature <= 0:
        raise ValueError("temperature deve ser finita e maior que zero.")
    if top_k is not None and (
        isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0
    ):
        raise ValueError("top_k deve ser um inteiro positivo ou None.")
    if not isinstance(greedy, bool):
        raise TypeError("greedy deve ser booleano.")
    stop_ids = tokenizer.encode(stop_marker) if stop_marker is not None else None
    if stop_ids is not None and not stop_ids:
        raise ValueError("stop_marker não pode ser vazio.")

    encoded = tokenizer.encode(prompt)
    if not encoded:
        raise ValueError("O contexto inicial não pode estar vazio.")
    try:
        device = next(model.parameters()).device
    except StopIteration:
        device = torch.device("cpu")
    sequence = torch.tensor([encoded], dtype=torch.long, device=device)
    block_size = getattr(model, "block_size", sequence.size(1))

    with torch.inference_mode():
        for _ in range(max_new_tokens):
            context = sequence[:, -block_size:]
            output = model(context)
            logits = output[0] if isinstance(output, (tuple, list)) else output
            next_logits = logits[:, -1, :] / float(temperature)
            if top_k is not None:
                k = min(top_k, next_logits.size(-1))
                threshold = torch.topk(next_logits, k=k, dim=-1).values[:, -1, None]
                next_logits = next_logits.masked_fill(next_logits < threshold, float("-inf"))
            if greedy:
                next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                probabilities = torch.softmax(next_logits, dim=-1)
                next_token = torch.multinomial(probabilities, num_samples=1)
            sequence = torch.cat((sequence, next_token), dim=1)
            if stop_ids is not None and sequence.size(1) >= len(stop_ids):
                if sequence[0, -len(stop_ids):].tolist() == stop_ids:
                    break

    return tokenizer.decode(sequence[0].tolist())

