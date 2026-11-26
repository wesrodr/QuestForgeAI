"""
prepare_data.py - Preparação dos Dados para o MiniGPT (QuestForge)

Este módulo é responsável por carregar as 150 missões do dataset próprio,
dividi-las de forma reprodutível entre treino e validação por missão completa
(evitando vazamento de dados), codificá-las usando o tokenizador por caracteres
existente e gerar lotes (batches) de entrada (x) e alvo (y) para o MiniGPT.
"""

import json
import hashlib
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import torch

# Garante importação absoluta caso o script seja executado diretamente
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.training.tokenizer import (
    DATASET_PATH,
    CharacterTokenizer,
    _default_tokenizer,
    load_dataset,
)

DEFAULT_TOKENIZER = _default_tokenizer

# ==============================================================================
# Configurações iniciais padrão (ajustáveis para experimentos futuros, ex: 128)
# ==============================================================================
BLOCK_SIZE: int = 64
BATCH_SIZE: int = 32
TRAIN_SPLIT: float = 0.9
SEED: int = 42
DEFAULT_DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"
SPLIT_MANIFEST_PATH = PROJECT_ROOT / "dataset" / "splits_manifest.json"
PADDING_TOKEN_ID = 0  # ID válido; targets -100 identificam somente posições de padding.


def load_quests(file_path: Union[str, Path] = DATASET_PATH) -> List[str]:
    """
    Carrega o arquivo do dataset utilizando a função oficial do tokenizador
    e separa os registros em missões individuais completas.

    Args:
        file_path: Caminho para o arquivo de missões.

    Returns:
        List[str]: Lista com o texto integral de cada missão.
    """
    raw_text = load_dataset(file_path)
    # As missões são separadas por uma linha em branco (\n\n)
    quests = [block.strip() for block in raw_text.split("\n\n") if block.strip()]
    if not quests:
        raise ValueError(f"Nenhuma missão encontrada em: {file_path}")
    return quests


def split_quests(
    quests: List[str],
    train_split: float = TRAIN_SPLIT,
    seed: int = SEED,
) -> Tuple[List[str], List[str]]:
    """
    Divide a lista de missões em conjuntos de treino e validação por missão completa,
    garantindo reprodutibilidade via semente fixa e evitando vazamento entre divisões.

    Args:
        quests: Lista de missões completas em texto.
        train_split: Proporção destinada ao treinamento (padrão: 0.9).
        seed: Semente fixa para embaralhamento determinístico.

    Returns:
        Tuple[List[str], List[str]]: Listas (train_quests, val_quests).
    """
    if not 0.0 < train_split < 1.0:
        raise ValueError(f"train_split deve estar entre 0 e 1, recebido: {train_split}")

    indices = list(range(len(quests)))
    rng = random.Random(seed)
    rng.shuffle(indices)

    split_idx = int(len(quests) * train_split)
    if split_idx == 0 or split_idx == len(quests):
        raise ValueError("A divisão resultou em conjunto de treino ou validação vazio.")

    train_quests = [quests[i] for i in indices[:split_idx]]
    val_quests = [quests[i] for i in indices[split_idx:]]
    return train_quests, val_quests


def encode_quests(
    quests: List[str], tokenizer: CharacterTokenizer = DEFAULT_TOKENIZER
) -> List[torch.Tensor]:
    """
    Codifica cada missão individualmente usando o tokenizador existente (encode)
    e converte os índices para tensores 1D do tipo torch.long, preservando
    os limites individuais de cada registro.

    Args:
        quests: Lista de missões em texto.

    Returns:
        List[torch.Tensor]: Lista de tensores 1D (dtype=torch.long), um por missão.
    """
    encoded_tensors: List[torch.Tensor] = []
    for quest in quests:
        token_ids = tokenizer.encode(quest)
        tensor = torch.tensor(token_ids, dtype=torch.long)
        encoded_tensors.append(tensor)
    return encoded_tensors


def prepare_data(
    file_path: Union[str, Path] = DATASET_PATH,
    train_split: float = TRAIN_SPLIT,
    seed: int = SEED,
    tokenizer: CharacterTokenizer = DEFAULT_TOKENIZER,
) -> Dict[str, List[torch.Tensor]]:
    """
    Executa o pipeline completo de preparação: carregamento, divisão por missão
    e codificação em tensores torch.long.

    Args:
        file_path: Caminho do dataset.
        train_split: Proporção de treino.
        seed: Semente para reprodutibilidade.

    Returns:
        Dict[str, List[torch.Tensor]]: Dicionário com chaves 'train' e 'val'.
    """
    quests = load_quests(file_path)
    manifest_path = Path(file_path).resolve().parent / "splits_manifest.json"
    if Path(file_path).resolve() == DATASET_PATH.resolve() and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        records = manifest.get("records", [])
        digest = hashlib.sha256(Path(file_path).read_bytes()).hexdigest()
        if (
            len(records) != len(quests)
            or any(item.get("index") != i for i, item in enumerate(records))
            or manifest.get("source_sha256") != digest
        ):
            raise ValueError("Manifesto de divisao nao corresponde ao dataset atual.")
        train_quests = [quests[item["index"]] for item in records if item["split"] == "train"]
        val_quests = [quests[item["index"]] for item in records if item["split"] == "validation"]
    else:
        train_quests, val_quests = split_quests(quests, train_split=train_split, seed=seed)
    return {
        "train": encode_quests(train_quests, tokenizer=tokenizer),
        "val": encode_quests(val_quests, tokenizer=tokenizer),
    }


def get_batch(
    split: str,
    datasets: Optional[Dict[str, List[torch.Tensor]]] = None,
    batch_size: int = BATCH_SIZE,
    block_size: int = BLOCK_SIZE,
    device: Union[str, torch.device] = DEFAULT_DEVICE,
    generator: Optional[torch.Generator] = None,
    coverage_tracker: Optional[Dict[str, object]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Amostra missões uniformemente e produz pares (x, y) isolados por registro.
    Sequências curtas recebem padding à direita no x e targets -100 no padding;
    janelas de registros longos são escolhidas uniformemente.

    Args:
        split: 'train' ou 'val'.
        datasets: Dicionário retornado por prepare_data(). Se None, carrega o padrão.
        batch_size: Quantidade de sequências no lote.
        block_size: Tamanho da janela de contexto (quantidade de caracteres).
        device: Dispositivo de destino ('cpu' ou 'cuda').
        generator: Gerador opcional de números aleatórios do PyTorch.
        coverage_tracker: Contador opcional dos registros e targets reais sorteados.

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: Tensores (x, y) com shape (batch_size, block_size).
    """
    if split not in ("train", "val"):
        raise ValueError(f"split deve ser 'train' ou 'val', recebido: {split!r}")

    if datasets is None:
        datasets = prepare_data()

    quest_tensors = datasets[split]
    if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size <= 0:
        raise ValueError("block_size deve ser um inteiro positivo.")
    # A missão é a unidade de amostragem: todas com ao menos uma transição são elegíveis.
    valid_quests = [(i, q) for i, q in enumerate(quest_tensors) if len(q) >= 2]
    if not valid_quests:
        raise ValueError(
            f"Nenhuma missão no split '{split}' possui uma transição previsível."
        )

    x_list: List[torch.Tensor] = []
    y_list: List[torch.Tensor] = []

    num_quests = len(valid_quests)
    quest_indices = torch.randint(
        0, num_quests, (batch_size,), generator=generator
    ).tolist()

    for q_idx in quest_indices:
        record_index, q_tensor = valid_quests[q_idx]
        transition_count = len(q_tensor) - 1
        max_start = max(0, transition_count - block_size)
        start = int(torch.randint(0, max_start + 1, (1,), generator=generator).item())
        valid_count = min(block_size, transition_count - start)
        x_real = q_tensor[start : start + valid_count]
        y_real = q_tensor[start + 1 : start + valid_count + 1]
        x = torch.full((block_size,), PADDING_TOKEN_ID, dtype=torch.long)
        y = torch.full((block_size,), -100, dtype=torch.long)
        x[:valid_count] = x_real
        y[:valid_count] = y_real
        x_list.append(x)
        y_list.append(y)
        if coverage_tracker is not None:
            counts = coverage_tracker.setdefault("record_sample_counts", [0] * len(quest_tensors))
            counts[record_index] += 1
            coverage_tracker["sampled_missions"] = int(coverage_tracker.get("sampled_missions", 0)) + 1
            coverage_tracker["real_target_tokens"] = int(coverage_tracker.get("real_target_tokens", 0)) + valid_count

    x = torch.stack(x_list).to(device)
    y = torch.stack(y_list).to(device)
    return x, y


if __name__ == "__main__":
    data = prepare_data()
    print("=" * 60)
    print("QuestForge — Preparação de Dados (Etapa 5.2)")
    print("=" * 60)
    print(f"Dispositivo padrão: {DEFAULT_DEVICE}")
    print(f"Missões em treino:  {len(data['train'])}")
    print(f"Missões em val:     {len(data['val'])}")
    x_sample, y_sample = get_batch("train", datasets=data)
    print(f"Shape x: {tuple(x_sample.shape)} | dtype: {x_sample.dtype} | device: {x_sample.device}")
    print(f"Shape y: {tuple(y_sample.shape)} | dtype: {y_sample.dtype} | device: {y_sample.device}")
    print("=" * 60)
