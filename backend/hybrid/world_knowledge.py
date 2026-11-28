"""Leitura e consulta de conhecimento narrativo extensível em JSON local."""

from __future__ import annotations

import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

DATA_PATH = Path(__file__).with_name("world_knowledge.json")


def _normalize(value: str) -> str:
    value = unicodedata.normalize("NFC", value).casefold()
    value = "".join(ch for ch in unicodedata.normalize("NFD", value) if unicodedata.category(ch) != "Mn")
    return " ".join(re.findall(r"[a-z0-9]+", value))


@lru_cache(maxsize=8)
def load_knowledge(path: Path = DATA_PATH) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema") != "questforge-world-knowledge-v1":
        raise ValueError("Versão incompatível da base de conhecimento narrativo.")
    return data


def match_domains(text: str, knowledge: dict | None = None) -> list[dict]:
    data = knowledge or load_knowledge()
    normalized = f" {_normalize(text)} "
    found = []
    for domain in data["domains"]:
        aliases = [domain["label"], *domain["aliases"]]
        score = sum(f" {_normalize(alias)} " in normalized for alias in aliases)
        if score:
            found.append((score, domain))
    return [domain for _, domain in sorted(found, key=lambda item: (-item[0], item[1]["id"]))]


def concepts_and_relations(knowledge: dict | None = None) -> tuple[int, int]:
    data = knowledge or load_knowledge()
    concepts = sum(1 + sum(len(domain[key]) for key in ("roles", "places", "objects", "events", "risks")) for domain in data["domains"])
    relations = sum(sum(len(domain[key]) for key in ("roles", "places", "objects", "events", "risks")) for domain in data["domains"])
    return concepts, relations


def contextual_plan_values(domain: dict, intent: str, rng) -> tuple[str, str]:
    """Compatibility wrapper over the current coherent frame composer."""
    from backend.hybrid.semantic_planner import build_semantic_plan

    bundle = build_semantic_plan(
        theme=domain.get("label", domain.get("id", "tema")), mission_type=intent,
        difficulty="Média", description="", universe="", constraints="", intent=intent,
        rng=rng, knowledge={"domains": [domain]},
    )
    return bundle["plan"].target, bundle["narrative"]["event"]



def custom_contextual_plan_values(description: str, intent: str, rng) -> tuple[str, str]:
    """Compatibility wrapper that derives targets from the user's event description."""
    from backend.hybrid.semantic_planner import build_semantic_plan

    bundle = build_semantic_plan(
        theme="Tema livre", mission_type=intent, difficulty="Média", description=description,
        universe="", constraints="", intent=intent, rng=rng, knowledge={"domains": []},
    )
    return bundle["plan"].target, bundle["narrative"]["event"]
