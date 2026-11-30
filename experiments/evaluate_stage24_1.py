"""Pareto eval for custom descriptions in Etapa 24.1; uses frozen v2 inference only."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "etapa_24_1_2026-11-29"
sys.path.insert(0, str(ROOT))

from backend.hybrid.generator import MissionRequest, QuestForgeHybrid
from backend.hybrid.neural_model import load_planner
from backend.hybrid.world_knowledge import load_knowledge
SEEDS = (1938090099059097787, 1938090099059097788, 1938090099059097789)

# One prompt for every official theme/type pair; includes all eight reported
# cases and twelve separate probes, including short and multi-clause descriptions.
CASES = (
    ("Fantasia", "Diplomacia e intriga social", "Médio", "Os mágicos são bravos"),
    ("Fantasia", "Combate", "Difícil", "Um dragão destruiu uma aldeia durante a noite."),
    ("Fantasia", "Investigação", "Médio", "O medalhão da rainha apareceu rachado e ninguém sabe quando isso aconteceu."),
    ("Fantasia", "Exploração", "Fácil", "Um portal surgiu atrás da cachoeira e emite luz azul."),
    ("Fantasia", "Sobrevivência", "Difícil", "A geada mágica cobriu a trilha e a caravana ainda está na floresta."),
    ("Medieval", "Diplomacia e intriga social", "Difícil", "Dois cavaleiros disputam o trono."),
    ("Medieval", "Combate", "Difícil", "Salteadores bloquearam a estrada usada pelos mercadores."),
    ("Medieval", "Investigação", "Médio", "O rei desapareceu misteriosamente."),
    ("Medieval", "Exploração", "Fácil", "Um mapa antigo revelou uma passagem sob as muralhas do castelo."),
    ("Medieval", "Sobrevivência", "Difícil", "A enchente isolou a aldeia antes da colheita e as provisões estão diminuindo."),
    ("Ficção científica", "Exploração", "Médio", "Uma nave perdeu contato com a Terra."),
    ("Ficção científica", "Investigação", "Médio", "Uma criatura desconhecida foi encontrada em Marte."),
    ("Ficção científica", "Combate", "Difícil", "Uma sonda alienígena atacou o habitat orbital."),
    ("Ficção científica", "Sobrevivência", "Difícil", "O sistema de oxigênio falhou na estação; a equipe tem poucas horas para encontrar a causa e manter o módulo habitável."),
    ("Ficção científica", "Diplomacia e intriga social", "Médio", "Duas colônias disputam o acesso à mesma fonte de água."),
    ("Futurista", "Combate", "Difícil", "Os robôs se rebelaram contra seus criadores."),
    ("Futurista", "Sobrevivência", "Médio", "Uma inteligência artificial controla a cidade."),
    ("Futurista", "Investigação", "Médio", "A engenheira encontrou o código de acesso alterado no servidor municipal."),
    ("Futurista", "Exploração", "Fácil", "Um drone mapeou um distrito abandonado, mas perdeu o sinal perto da torre central."),
    ("Futurista", "Diplomacia e intriga social", "Difícil", "Duas megacorporações reivindicam os direitos sobre os dados de uma comunidade."),
)


def fold(value: str) -> str:
    value = unicodedata.normalize("NFD", value.casefold())
    return "".join(ch for ch in value if unicodedata.category(ch) != "Mn")


def evaluate(phase: str) -> dict:
    model = load_planner(ROOT / "checkpoints/hybrid/narrative_planner_best_v2.pt")
    engine = QuestForgeHybrid(model)
    knowledge = load_knowledge(ROOT / "backend/hybrid/world_knowledge.json")
    rows = []
    for index, (theme, mission_type, difficulty, description) in enumerate(CASES):
        for seed in SEEDS:
            request = MissionRequest(theme, mission_type, difficulty, description=description, seed=seed)
            started = time.perf_counter()
            try:
                result = engine.generate_one(request, mode="neural")
                fields = result["fields"]
                target = result["plan"].get("target", "")
                text = result["text"]
                folded_description = fold(description.rstrip(" ."))
                rows.append({
                    "phase": phase, "case_id": index + 1, "theme": theme,
                    "type": mission_type, "difficulty": difficulty, "description": description,
                    "seed": seed, "raw_generation": text, "fields": fields,
                    "intent": result["plan"].get("intent"), "target": target,
                    "event_facts": result["context"].get("event_facts"),
                    "narrative_plan": result.get("narrative_plan"),
                    "neural_probabilities": result.get("neural_intent_probabilities"),
                    "structural_valid": result["validation"]["valid"],
                    "causal_valid": result["causal_validation"]["valid"],
                    "semantic_valid": result["semantic_validation"]["valid"],
                    "description_in_context": folded_description in fold(fields.get("CONTEXTO", "")),
                    "whole_description_used_as_target": folded_description in fold(target),
                    "whole_description_used_in_title": folded_description in fold(fields.get("TITULO", "")),
                    "latency_seconds": time.perf_counter() - started,
                    "error": None,
                })
            except Exception as exc:  # Keep rejected inputs in the report.
                rows.append({
                    "phase": phase, "case_id": index + 1, "theme": theme,
                    "type": mission_type, "difficulty": difficulty, "description": description,
                    "seed": seed, "raw_generation": None, "fields": {}, "intent": None,
                    "target": None, "event_facts": None, "narrative_plan": None,
                    "neural_probabilities": None, "structural_valid": False,
                    "causal_valid": False, "semantic_valid": False,
                    "description_in_context": False, "whole_description_used_as_target": False,
                    "whole_description_used_in_title": False,
                    "latency_seconds": time.perf_counter() - started,
                    "error": f"{type(exc).__name__}: {exc}",
                })

    valid = [row for row in rows if row["raw_generation"]]
    texts = [row["raw_generation"] for row in valid]
    skeletons = {(row["event_facts"].get("event_kind"), row["target"], row["intent"]) for row in valid}
    summary = {
        "phase": phase, "checkpoint": "checkpoints/hybrid/narrative_planner_best_v2.pt",
        "checkpoint_sha256": "a24318a60d281ac662e39515dafe84972716e325f74824fb4af1e7cb4e9164b8",
        "model_eval_mode": not model.training, "parameters": sum(p.numel() for p in model.parameters()),
        "cases": len(CASES), "seeds_per_case": len(SEEDS), "requests": len(rows),
        "attended": len(valid), "rejected": len(rows) - len(valid),
        "structural_valid": sum(row["structural_valid"] for row in rows),
        "causal_valid": sum(row["causal_valid"] for row in rows),
        "semantic_valid": sum(row["semantic_valid"] for row in rows),
        "description_in_context": sum(row["description_in_context"] for row in rows),
        "description_as_target": sum(row["whole_description_used_as_target"] for row in rows),
        "description_in_title": sum(row["whole_description_used_in_title"] for row in rows),
        "distinct_texts": len(set(texts)), "distinct_titles": len({row["fields"].get("TITULO") for row in valid}),
        "distinct_skeletons": len(skeletons),
        "exact_repeats": len(texts) - len(set(texts)),
        "mean_latency_seconds": sum(row["latency_seconds"] for row in rows) / len(rows),
        "intent_distribution": dict(Counter(row["intent"] for row in valid)),
        "by_theme": {theme: {"n": sum(row["theme"] == theme for row in rows),
                              "valid": sum(row["theme"] == theme and row["structural_valid"] and row["causal_valid"] and row["semantic_valid"] for row in rows)}
                     for theme in dict.fromkeys(case[0] for case in CASES)},
        "by_type": {mission_type: {"n": sum(row["type"] == mission_type for row in rows),
                                    "valid": sum(row["type"] == mission_type and row["structural_valid"] and row["causal_valid"] and row["semantic_valid"] for row in rows)}
                    for mission_type in dict.fromkeys(case[1] for case in CASES)},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{phase}_raw.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    (OUT / f"{phase}_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("before", "after"), required=True)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.phase), ensure_ascii=False, indent=2))
