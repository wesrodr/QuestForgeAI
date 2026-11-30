"""Avalia os 32 contextos oficiais e o caminho aleatório sem dados reservados."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from backend.api.settings import DEFAULT_CHECKPOINT
from backend.hybrid.generator import MissionRequest, QuestForgeHybrid
from backend.hybrid.neural_model import load_planner
from backend.hybrid.predefined_contexts import CONTEXTS_BY_THEME
from backend.product_scope import DIFFICULTIES, MISSION_TYPES, THEMES


def run(output: Path) -> dict:
    engine = QuestForgeHybrid(load_planner(DEFAULT_CHECKPOINT))
    output.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    selected_valid = Counter()
    random_valid = Counter()
    for theme_index, theme in enumerate(THEMES):
        for context_index, context in enumerate(CONTEXTS_BY_THEME[theme]):
            for type_index, mission_type in enumerate(MISSION_TYPES):
                index = len(records)
                difficulty = DIFFICULTIES[(context_index + type_index + theme_index) % len(DIFFICULTIES)]
                request = MissionRequest(theme, mission_type, difficulty, seed=720000 + index * 37, context_id=context["id"])
                result = engine.generate_one(request)
                fields = result["fields"]
                valid = all((result[name]["valid"] for name in ("validation", "causal_validation", "semantic_validation")))
                target = result["plan"]["target"]
                forbidden = context["label"].casefold()
                target_or_title_leaks = forbidden in target.casefold() or forbidden in fields["TITULO"].casefold()
                object_tokens = {word.casefold() for word in context["object"].split() if len(word) > 3}
                context_tokens = {word.strip(".,;:!?()[]").casefold() for word in fields["CONTEXTO"].split()}
                anchor_present = bool(object_tokens & context_tokens)
                selected_valid["valid"] += int(valid)
                selected_valid["context_anchor"] += int(anchor_present)
                selected_valid["label_leak"] += int(target_or_title_leaks)
                records.append({
                    "group": "contexto_predefinido",
                    "request": {"tema": theme, "tipo": mission_type, "dificuldade": difficulty,
                                "contexto_id": context["id"], "seed": request.seed},
                    "mission": fields,
                    "context_id_returned": result["context_id"],
                    "plan_target": target,
                    "validation": result["validation"],
                    "causal_validation": result["causal_validation"],
                    "semantic_validation": result["semantic_validation"],
                    "context_anchor_automated_proxy": anchor_present,
                    "label_as_target_or_title": target_or_title_leaks,
                })
    for theme_index, theme in enumerate(THEMES):
        for type_index, mission_type in enumerate(MISSION_TYPES):
            for difficulty_index, difficulty in enumerate(DIFFICULTIES):
                index = len(records)
                request = MissionRequest(theme, mission_type, difficulty, seed=910000 + index * 41)
                result = engine.generate_one(request)
                valid = all(result[name]["valid"] for name in ("validation", "causal_validation", "semantic_validation"))
                random_valid["valid"] += int(valid)
                records.append({
                    "group": "contexto_aleatorio",
                    "request": {"tema": theme, "tipo": mission_type, "dificuldade": difficulty,
                                "contexto_id": None, "seed": request.seed},
                    "mission": result["fields"],
                    "context_id_returned": result["context_id"],
                    "validation": result["validation"],
                    "causal_validation": result["causal_validation"],
                    "semantic_validation": result["semantic_validation"],
                })
    raw_path = output / "generations_raw.jsonl"
    raw_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records), encoding="utf-8")
    titles = [row["mission"]["TITULO"] for row in records if row["group"] == "contexto_predefinido"]
    texts = [json.dumps(row["mission"], ensure_ascii=False, sort_keys=True) for row in records if row["group"] == "contexto_predefinido"]
    repeated_context = len(texts) - len(set(texts))
    repeatability_request = MissionRequest(THEMES[0], MISSION_TYPES[0], DIFFICULTIES[0], context_id=CONTEXTS_BY_THEME[THEMES[0]][0]["id"], seed=994421)
    repeat_a = engine.generate_one(repeatability_request)["text"]
    repeat_b = engine.generate_one(repeatability_request)["text"]
    summary = {
        "checkpoint": str(DEFAULT_CHECKPOINT),
        "checkpoint_sha256": __import__("hashlib").sha256(DEFAULT_CHECKPOINT.read_bytes()).hexdigest(),
        "device": str(next(engine.planner.parameters()).device),
        "planner_eval_mode": not engine.planner.training,
        "planner_parameters": sum(parameter.numel() for parameter in engine.planner.parameters()),
        "predefined_context_count": sum(len(items) for items in CONTEXTS_BY_THEME.values()),
        "predefined_generations": 160,
        "predefined_structural_causal_semantic_valid": selected_valid["valid"],
        "predefined_context_anchor_proxy_pass": selected_valid["context_anchor"],
        "description_label_leaks_into_target_or_title": selected_valid["label_leak"],
        "predefined_distinct_titles": len(set(titles)),
        "predefined_exact_repeats": repeated_context,
        "random_basic_generations": 60,
        "random_basic_structural_causal_semantic_valid": random_valid["valid"],
        "same_seed_reproducible": repeat_a == repeat_b,
        "generation_data_source": "32 contextos da fonte local x 5 tipos; sem contexto: 4 temas x 5 tipos x 3 dificuldades",
        "reserved_test_set_opened": False,
    }
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("artifacts/etapa_24_2_2026-11-29"))
    args = parser.parse_args()
    print(json.dumps(run(args.output), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
