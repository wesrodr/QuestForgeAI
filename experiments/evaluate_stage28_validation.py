"""Seed-novel quality, coverage and reproducibility audit for Etapa 28."""
from __future__ import annotations

import json
import random
import re
import sys
import time
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.hybrid.generator import MissionRequest, QuestForgeHybrid
from backend.hybrid.neural_model import load_planner
from backend.hybrid.predefined_contexts import CONTEXTS_BY_THEME
from backend.product_scope import DIFFICULTIES, MISSION_TYPES, THEMES

OUT = ROOT / "dataset/processed/etapa_28_validation"
CKPT = ROOT / "checkpoints/hybrid/narrative_planner_best_v2.pt"
SEED_BASE = 800_000


def fold(value: str) -> str:
    value = unicodedata.normalize("NFD", value.casefold())
    return "".join(c for c in value if unicodedata.category(c) != "Mn")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    engine = QuestForgeHybrid(load_planner(CKPT), composition_mode="combinatorial")
    rows = []
    started = time.perf_counter()
    idx = 0
    for theme, contexts in CONTEXTS_BY_THEME.items():
        for context in contexts:
            for mission_type in MISSION_TYPES:
                for difficulty in DIFFICULTIES:
                    seed = SEED_BASE + idx
                    idx += 1
                    request = MissionRequest(theme, mission_type, difficulty, seed=seed, context_id=context["id"])
                    try:
                        result = engine.generate_one(request)
                        rows.append({"theme": theme, "context_id": context["id"], "type": mission_type,
                                     "difficulty": difficulty, "seed": seed, "result": result,
                                     "error": None})
                    except Exception as exc:
                        rows.append({"theme": theme, "context_id": context["id"], "type": mission_type,
                                     "difficulty": difficulty, "seed": seed, "result": None,
                                     "error": f"{type(exc).__name__}: {exc}"})
    # Random-context path: no predefined context_id, each official parameter set.
    random_rows = []
    for theme_i, theme in enumerate(THEMES):
        for type_i, mission_type in enumerate(MISSION_TYPES):
            for diff_i, difficulty in enumerate(DIFFICULTIES):
                seed = SEED_BASE + 10_000 + theme_i * 100 + type_i * 10 + diff_i
                try:
                    result = engine.generate_one(MissionRequest(theme, mission_type, difficulty, seed=seed))
                    random_rows.append({"theme": theme, "type": mission_type, "difficulty": difficulty,
                                        "seed": seed, "result": result, "error": None})
                except Exception as exc:
                    random_rows.append({"theme": theme, "type": mission_type, "difficulty": difficulty,
                                        "seed": seed, "result": None, "error": f"{type(exc).__name__}: {exc}"})
    # Reproducibility and consecutive generation, one case per type/difficulty.
    reproducibility = []
    consecutive = []
    for i, (mission_type, difficulty) in enumerate((t, d) for t in MISSION_TYPES for d in DIFFICULTIES):
        theme = THEMES[i % len(THEMES)]
        context = CONTEXTS_BY_THEME[theme][i % len(CONTEXTS_BY_THEME[theme])]
        seed = SEED_BASE + 20_000 + i
        req = MissionRequest(theme, mission_type, difficulty, seed=seed, context_id=context["id"])
        try:
            first = engine.generate_one(req)
            second = engine.generate_one(req)
            reproducibility.append({"same_seed_same_text": first["text"] == second["text"],
                                    "same_seed_same_intent": first["plan"]["intent"] == second["plan"]["intent"],
                                    "type": mission_type, "difficulty": difficulty, "context_id": context["id"]})
            batch = engine.generate(req, 3)
            consecutive.append({"count": len(batch), "seeds": [x["seed"] for x in batch],
                                "distinct_texts": len({fold(x["text"]) for x in batch}),
                                "dedup_status": [x["deduplication"]["status"] for x in batch]})
        except Exception as exc:
            reproducibility.append({"same_seed_same_text": False, "same_seed_same_intent": False,
                                    "type": mission_type, "difficulty": difficulty,
                                    "context_id": context["id"], "error": f"{type(exc).__name__}: {exc}"})

    # Hold seed/context/type fixed and vary difficulty to check substantive effect.
    difficulty_effect = []
    for theme in THEMES:
        for context in CONTEXTS_BY_THEME[theme][:2]:
            for mission_type in MISSION_TYPES:
                outputs = []
                for difficulty in DIFFICULTIES:
                    try:
                        r = engine.generate_one(MissionRequest(theme, mission_type, difficulty,
                            seed=SEED_BASE + 30_000, context_id=context["id"]))
                        outputs.append((difficulty, r["fields"]))
                    except Exception as exc:
                        outputs.append((difficulty, {"ERROR": f"{type(exc).__name__}: {exc}"}))
                fields = [tuple(x[1].get(k, "") for k in ("OBJETIVO", "OBSTACULO", "RECOMPENSA")) for x in outputs]
                difficulty_effect.append({"theme": theme, "context_id": context["id"], "type": mission_type,
                    "difficulty_labels": [x[0] for x in outputs], "distinct_goal_obstacle_reward_sets": len(set(fields)),
                    "outputs": outputs})

    def summarize(items):
        valid = [x for x in items if x.get("result")]
        return {"requests": len(items), "generated": len(valid), "errors": len(items)-len(valid),
            "structural_valid": sum(bool(x["result"].get("validation", {}).get("valid")) for x in valid),
            "causal_valid": sum(bool(x["result"].get("causal_validation", {}).get("valid")) for x in valid),
            "semantic_valid": sum(bool(x["result"].get("semantic_validation", {}).get("valid")) for x in valid),
            "combinatorial_valid": sum(bool(x["result"].get("combinatorial_validation", {}).get("valid")) for x in valid),
            "contexts_preserved": sum(x["result"].get("context_id") == x["context_id"] for x in valid if x.get("context_id")),
            "distinct_intents": sorted({x["result"].get("plan", {}).get("intent") for x in valid}),
            "distinct_texts": len({fold(x["result"]["text"]) for x in valid}),
            "distinct_causal_routes": len({tuple(x["result"].get("causal_plan", {}).get("causal_route", [])) for x in valid})}

    # Human-inspection packet stratified over all themes/types/difficulties.
    samples = []
    for i, theme in enumerate(THEMES):
        contexts = CONTEXTS_BY_THEME[theme]
        for j, mission_type in enumerate(MISSION_TYPES):
            for k, difficulty in enumerate(DIFFICULTIES):
                context = contexts[(j + k) % len(contexts)]
                row = next(x for x in rows if x["context_id"] == context["id"] and x["type"] == mission_type and x["difficulty"] == difficulty)
                if row["result"]:
                    fields = row["result"]["fields"]
                    samples.append({"theme": theme, "context_id": context["id"], "type": mission_type,
                        "difficulty": difficulty, "seed": row["seed"], "fields": fields,
                        "intent": row["result"]["plan"]["intent"],
                        "strategy": row["result"].get("composition", {}).get("strategy"),
                        "validation": row["result"].get("combinatorial_validation")})
    (OUT / "predefined_480.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False)+"\n" for x in rows), encoding="utf-8")
    (OUT / "random_context_60.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False)+"\n" for x in random_rows), encoding="utf-8")
    (OUT / "qualitative_samples_60.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False)+"\n" for x in samples), encoding="utf-8")
    summary = {"seed_policy": "unseen seeds beginning at 800000; one per context/type/difficulty",
        "predefined": summarize(rows), "random_context": summarize(random_rows),
        "reproducibility": reproducibility, "reproducibility_passed": sum(x["same_seed_same_text"] for x in reproducibility),
        "consecutive": consecutive, "consecutive_all_three_distinct": sum(x["distinct_texts"] == 3 for x in consecutive),
        "difficulty_effect": difficulty_effect,
        "difficulty_effect_cases_with_content_change": sum(x["distinct_goal_obstacle_reward_sets"] > 1 for x in difficulty_effect),
        "elapsed_seconds": time.perf_counter()-started,
        "checkpoint_sha256": __import__("hashlib").sha256(CKPT.read_bytes()).hexdigest()}
    (OUT / "validation_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({k:v for k,v in summary.items() if k != "difficulty_effect" and k != "consecutive" and k != "reproducibility"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
