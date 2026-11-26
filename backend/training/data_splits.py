"""Divisão determinística por famílias narrativas do QuestForge."""

from collections import Counter, defaultdict
import random
from typing import Dict, Iterable, List, Tuple


DEFAULT_SEED = 20261125
DEFAULT_SEARCH_COUNT = 3000
SPLITS = ("train", "validation", "test")
TARGET_COUNTS = {"train": 400, "validation": 50, "test": 50}
BALANCE_FIELDS = ("theme", "type", "difficulty")


def _candidate_assignment(records: List[dict], groups: list, seed: int):
    ordered = list(groups)
    random.Random(seed).shuffle(ordered)
    counts = {name: 0 for name in SPLITS}
    assignment: Dict[int, str] = {}

    for _family, indices in ordered:
        available = [
            name for name in SPLITS
            if counts[name] + len(indices) <= TARGET_COUNTS[name]
        ]
        if not available:
            available = list(SPLITS)
        selected = max(
            available,
            key=lambda name: (
                (TARGET_COUNTS[name] - counts[name]) / TARGET_COUNTS[name],
                -SPLITS.index(name),
            ),
        )
        counts[selected] += len(indices)
        assignment.update((index, selected) for index in indices)

    if counts != TARGET_COUNTS:
        return None
    return assignment


def _balance_score(records: List[dict], assignment: Dict[int, str]) -> float:
    totals = {field: Counter(record[field] for record in records) for field in BALANCE_FIELDS}
    score = 0.0
    for split in SPLITS:
        ratio = TARGET_COUNTS[split] / len(records)
        selected = [records[i] for i in range(len(records)) if assignment[i] == split]
        for field, total in totals.items():
            observed = Counter(record[field] for record in selected)
            for category, count in total.items():
                target = count * ratio
                score += ((observed[category] - target) / max(1, target)) ** 2
    return score


def reproduce_family_split(
    records: Iterable[dict], seed: int = DEFAULT_SEED,
    search_count: int = DEFAULT_SEARCH_COUNT,
) -> Tuple[Dict[int, str], int, float]:
    """Busca uma alocação reproduzível sem separar famílias.

    ``records`` deve seguir a ordem do dataset e conter ``index``, ``family``,
    ``theme``, ``type`` e ``difficulty``. Retorna mapa de índice para split,
    seed do melhor candidato e pontuação marginal.
    """
    rows = list(records)
    if len(rows) != sum(TARGET_COUNTS.values()):
        raise ValueError("A busca de produção exige exatamente 500 registros.")
    if search_count <= 0:
        raise ValueError("search_count deve ser positivo.")
    if any(row.get("index") != i for i, row in enumerate(rows)):
        raise ValueError("Os índices do manifesto devem ser consecutivos e ordenados.")

    grouped = defaultdict(list)
    for row in rows:
        grouped[row["family"]].append(row["index"])
    groups = list(grouped.items())

    best = None
    for candidate_seed in range(seed, seed + search_count):
        assignment = _candidate_assignment(rows, groups, candidate_seed)
        if assignment is None:
            continue
        score = _balance_score(rows, assignment)
        if best is None or score < best[0]:
            best = (score, assignment, candidate_seed)
    if best is None:
        raise ValueError("Nenhum candidato respeitou as proporções e grupos.")
    return best[1], best[2], best[0]
