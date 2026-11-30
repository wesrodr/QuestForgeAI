"""Reproducible offline matrix evaluation for the specialized QuestForgeAI."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from backend.hybrid.generator import MissionRequest, QuestForgeHybrid
from backend.hybrid.neural_model import load_planner

CHECKPOINT = ROOT / "checkpoints" / "hybrid" / "narrative_planner_best_v2.pt"
OUTPUT = ROOT / "artifacts" / "etapa_23_24_2026-11-29"
THEMES = ("Fantasia", "Medieval", "Ficção científica", "Futurista")
TYPES = ("Exploração", "Combate", "Investigação", "Sobrevivência", "Diplomacia e intriga social")
DIFFICULTIES = ("Fácil", "Médio", "Difícil")
SEEDS = (23001, 23002, 23003)


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def row_for(engine: QuestForgeHybrid, theme: str, mission_type: str, difficulty: str, seed: int, mode: str,
            description: str = "", universe: str = "", constraints: str = "") -> dict:
    request = MissionRequest(theme, mission_type, difficulty, description, universe, constraints, seed)
    started = time.perf_counter()
    try:
        result = engine.generate_one(request, mode=mode)
        elapsed = time.perf_counter() - started
        fields = result["fields"]
        return {
            "theme": theme, "type": mission_type, "difficulty": difficulty, "seed": seed,
            "mode": mode, "description": description, "universe": universe,
            "constraints": constraints, "raw_generation": result["text"], "fields": fields,
            "intent": result["plan"]["intent"], "neural_probabilities": result["neural_intent_probabilities"],
            "frame_id": result["narrative_plan"].get("frame_id"),
            "domain_id": result["narrative_plan"].get("domain_id"),
            "structural_valid": bool(result["validation"]["valid"]),
            "causal_valid": bool(result["causal_validation"]["valid"]),
            "semantic_valid": bool(result["semantic_validation"]["valid"]),
            "context": result.get("context", {}), "latency_seconds": elapsed, "error": None,
            "neural_scores_available": bool(result["neural_intent_probabilities"]),
        }
    except Exception as exc:  # preserve failed request for honest rates and diagnosis
        return {"theme": theme, "type": mission_type, "difficulty": difficulty,
                "seed": seed, "mode": mode, "description": description, "universe": universe,
                "constraints": constraints, "raw_generation": None, "fields": {},
                "intent": None, "neural_probabilities": None, "frame_id": None, "domain_id": None,
                "structural_valid": False, "causal_valid": False, "semantic_valid": False,
                "context": {}, "latency_seconds": time.perf_counter() - started,
                "error": f"{type(exc).__name__}: {exc}", "neural_scores_available": False}


def evaluate_phase(phase: str) -> dict:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    planner = load_planner(CHECKPOINT)
    planner.eval()
    engine = QuestForgeHybrid(planner)
    modes = ("neural",) if phase == "baseline" else ("neural", "random_weights", "uniform")
    results = []
    for mode in modes:
        for theme, mission_type, difficulty, seed in itertools.product(THEMES, TYPES, DIFFICULTIES, SEEDS):
            results.append(row_for(engine, theme, mission_type, difficulty, seed, mode))
    raw_path = OUTPUT / f"{phase}_matrix_raw.jsonl"
    raw_path.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in results), encoding="utf-8")

    summary: dict = {"phase": phase, "checkpoint_sha256": digest(CHECKPOINT),
                     "trained_planner_eval_mode": not engine.planner.training,
                     "samples": len(results), "seeds": list(SEEDS), "themes": list(THEMES),
                     "types": list(TYPES), "difficulties": list(DIFFICULTIES), "by_mode": {}}
    for mode in modes:
        rows = [item for item in results if item["mode"] == mode]
        valid = [item for item in rows if item["structural_valid"]]
        per_theme = {}
        for theme in THEMES:
            block = [item for item in rows if item["theme"] == theme]
            per_theme[theme] = {"n": len(block), "valid": sum(item["structural_valid"] for item in block),
                                "causal": sum(item["causal_valid"] for item in block),
                                "semantic": sum(item["semantic_valid"] for item in block)}
        per_type = {}
        for mission_type in TYPES:
            block = [item for item in rows if item["type"] == mission_type]
            per_type[mission_type] = {"n": len(block), "valid": sum(item["structural_valid"] for item in block),
                                      "causal": sum(item["causal_valid"] for item in block)}
        per_difficulty = {}
        for difficulty in DIFFICULTIES:
            block = [item for item in rows if item["difficulty"] == difficulty]
            per_difficulty[difficulty] = {"n": len(block), "valid": sum(item["structural_valid"] for item in block),
                                          "causal": sum(item["causal_valid"] for item in block)}
        intents = Counter(item["intent"] for item in valid)
        skeletons = Counter((item["domain_id"], item["frame_id"], item["intent"]) for item in valid)
        texts = [item["raw_generation"] for item in valid]
        summary["by_mode"][mode] = {
            "n": len(rows), "structural_complete": len(valid),
            "structural_rate": len(valid) / len(rows) if rows else 0,
            "causal_valid": sum(item["causal_valid"] for item in rows),
            "semantic_valid": sum(item["semantic_valid"] for item in rows),
            "generation_failures": sum(item["error"] is not None for item in rows),
            "distinct_texts": len(set(texts)),
            "distinct_skeletons": len(skeletons),
            "repeated_text_count": len(texts) - len(set(texts)),
            "intent_distribution": dict(intents),
            "mean_latency_seconds": statistics.mean(item["latency_seconds"] for item in rows),
            "by_theme": per_theme, "by_type": per_type, "by_difficulty": per_difficulty,
            "probability_rows": sum(item["neural_scores_available"] for item in rows),
        }
    if phase == "final":
        indexed = {(item["mode"], item["theme"], item["type"], item["difficulty"], item["seed"]): item
                   for item in results}
        paired = {}
        for comparator in ("random_weights", "uniform"):
            overlap = [item for item in results if item["mode"] == "neural"
                       and (comparator, item["theme"], item["type"], item["difficulty"], item["seed"]) in indexed]
            paired[comparator] = {
                "n": len(overlap),
                "intent_agreement_with_trained": sum(
                    item["intent"] == indexed[(comparator, item["theme"], item["type"], item["difficulty"], item["seed"])]["intent"]
                    for item in overlap
                ),
                "intent_differences_from_trained": sum(
                    item["intent"] != indexed[(comparator, item["theme"], item["type"], item["difficulty"], item["seed"])]["intent"]
                    for item in overlap
                ),
            }
        summary["paired_intent_comparison"] = paired
        # Re-run the same 60 prompts through the trained planner to verify exact
        # reproducibility without changing model/session state.
        repeated = []
        for theme, mission_type, difficulty, seed in itertools.product(THEMES, TYPES, DIFFICULTIES, (SEEDS[0],)):
            first = indexed[("neural", theme, mission_type, difficulty, seed)]["raw_generation"]
            second = row_for(engine, theme, mission_type, difficulty, seed, "neural")["raw_generation"]
            repeated.append(first == second)
        summary["reproducibility_same_seed"] = {"n": len(repeated), "identical": sum(repeated)}
        varied = 0
        for theme, mission_type, difficulty in itertools.product(THEMES, TYPES, DIFFICULTIES):
            samples = [indexed[("neural", theme, mission_type, difficulty, seed)]["raw_generation"] for seed in SEEDS]
            varied += len(set(samples)) > 1
        summary["different_seed_variation"] = {
            "request_combinations": len(THEMES) * len(TYPES) * len(DIFFICULTIES),
            "combinations_with_multiple_texts": varied,
        }
        supplements = [
            MissionRequest("Fantasia", "Investigação", "Médio",
                "A curandeira encontrou símbolos novos junto à fonte encantada.", "Um bosque de um reino mágico",
                "Não danificar a fonte e confirmar as marcas com duas testemunhas.", 24001),
            MissionRequest("Medieval", "Diplomacia e intriga social", "Difícil",
                "A mensageira descobriu duas cartas com selos diferentes sobre o limite da vila.", "Um condado feudal",
                "Não declarar culpado sem comparar os registros da corte.", 24002),
            MissionRequest("Ficção científica", "Exploração", "Fácil",
                "A geóloga encontrou uma fissura sob o gelo e registrou as coordenadas.", "Lua oceânica sob uma crosta de gelo",
                "Conservar oxigênio suficiente para retornar à sonda.", 24003),
            MissionRequest("Futurista", "Sobrevivência", "Médio",
                "A técnica encontrou o módulo de energia desligado durante o bloqueio do distrito.", "Uma megacidade cyberpunk",
                "Manter a rota de evacuação aberta e não expor os dados dos moradores.", 24004),
        ]
        supplementary_rows = []
        for request in supplements:
            item = row_for(engine, request.theme, request.mission_type, request.difficulty, request.seed,
                           "neural", request.description, request.universe, request.constraints)
            supplementary_rows.append(item)
        (OUTPUT / "personalized_context_raw.jsonl").write_text(
            "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in supplementary_rows), encoding="utf-8")
        summary["personalized_context"] = {
            "n": len(supplementary_rows),
            "structural_valid": sum(item["structural_valid"] for item in supplementary_rows),
            "causal_valid": sum(item["causal_valid"] for item in supplementary_rows),
            "semantic_valid": sum(item["semantic_valid"] for item in supplementary_rows),
            "failures": [item["error"] for item in supplementary_rows if item["error"]],
        }
    summary_path = OUTPUT / f"{phase}_matrix_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("baseline", "final"), required=True)
    args = parser.parse_args()
    summary = evaluate_phase(args.phase)
    print(json.dumps(summary["by_mode"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
