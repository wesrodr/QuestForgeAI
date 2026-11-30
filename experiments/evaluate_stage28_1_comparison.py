"""Paired quality and diversity protocols for Etapa 28.1 (never loads Aurora)."""
from __future__ import annotations

import importlib.util
import json
import re
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "dataset/processed/etapa_28_1_quality"
CHECKPOINT = ROOT / "checkpoints/hybrid/narrative_planner_best_v2.pt"
SEED_NOVEL = 880_000


def fold(value: str) -> str:
    value = unicodedata.normalize("NFD", str(value).casefold())
    return "".join(ch for ch in value if unicodedata.category(ch) != "Mn")


def text_signature(row: dict) -> str:
    return fold(row.get("text", ""))


def causal_signature(row: dict) -> str:
    p, n, c = row.get("plan", {}), row.get("narrative_plan", {}), row.get("causal_plan", {})
    acts = tuple(a.get("name", "") for a in c.get("actions", []))
    route = tuple(c.get("causal_route", ()))
    facts = n.get("facts", {}) or {}
    return "|".join((row.get("context_id", ""), p.get("intent", ""),
                     facts.get("event_kind", ""), "/".join(route or acts)))


def difficulty_differentiation(rows: list[dict]) -> dict:
    grouped = {}
    for row in rows:
        grouped.setdefault((row["theme"], row["context_id"], row["type"], row["seed"]), {})[row["difficulty"]] = row
    pair_counts = Counter()
    for levels in grouped.values():
        for low, high in (("Fácil", "Médio"), ("Médio", "Difícil"), ("Fácil", "Difícil")):
            if low not in levels or high not in levels:
                continue
            a, b = levels[low], levels[high]
            na, nb = a.get("narrative_plan", {}), b.get("narrative_plan", {})
            da, db = na.get("difficulty_plan", {}), nb.get("difficulty_plan", {})
            pair_counts["pairs"] += 1
            pair_counts["objective_changed"] += int(a.get("fields", {}).get("OBJETIVO") != b.get("fields", {}).get("OBJETIVO"))
            pair_counts["obstacle_changed"] += int(a.get("fields", {}).get("OBSTACULO") != b.get("fields", {}).get("OBSTACULO"))
            plan_changed = any(da.get(k) != db.get(k) for k in ("step_count", "obstacle_count", "risk", "required_resources", "failure_consequence", "requirements"))
            pair_counts["operational_plan_changed"] += int(plan_changed)
            pair_counts["multi_field_differentiated"] += int(
                a.get("fields", {}).get("OBJETIVO") != b.get("fields", {}).get("OBJETIVO")
                and a.get("fields", {}).get("OBSTACULO") != b.get("fields", {}).get("OBSTACULO") and plan_changed)
    return dict(pair_counts)


def summarize(rows: list[dict]) -> dict:
    completed = [r for r in rows if r.get("text")]
    texts = [text_signature(r) for r in completed]
    causal = [causal_signature(r) for r in completed]
    fields = [r.get("fields", {}) for r in completed]
    exact_repeats = len(texts) - len(set(texts))
    consecutive = sum(texts[i] == texts[i-1] for i in range(1, len(texts)))
    word_error = re.compile(r"\b(?:de|em|a|por)\s+(?:o|a|os|as)\s+", re.I)
    grammar_hits = sum(bool(word_error.search(" ".join(f.get(k, "") for k in ("TITULO", "CONTEXTO", "OBJETIVO", "OBSTACULO", "RECOMPENSA")))) for f in fields)
    return {
        "requests": len(rows), "generated": len(completed),
        "valid": sum(bool(r.get("valid")) for r in rows),
        "distinct_texts": len(set(texts)), "distinct_text_rate": len(set(texts)) / max(1, len(rows)),
        "exact_repetitions": exact_repeats, "consecutive_repetitions": consecutive,
        "distinct_causal_structures": len(set(causal)),
        "distinct_obstacles": len({fold(f.get("OBSTACULO", "")) for f in fields}),
        "distinct_objectives": len({fold(f.get("OBJETIVO", "")) for f in fields}),
        "context_adherent": sum(bool(r.get("context_adherent")) for r in rows),
        "causal_valid": sum(bool(r.get("causal_valid")) for r in rows),
        "semantic_valid": sum(bool(r.get("semantic_valid")) for r in rows),
        "composition_valid": sum(bool(r.get("composition_valid")) for r in rows),
        "contraction_error_hits": grammar_hits,
        "mean_latency_seconds": sum(r.get("latency_seconds", 0) for r in rows) / max(1, len(rows)),
        "errors": dict(Counter(r.get("error") for r in rows if r.get("error"))),
    }


def main() -> None:
    from backend.hybrid import combinatorial_planner as active_composition
    from backend.hybrid import semantic_planner
    from backend.hybrid.generator import MissionRequest, QuestForgeHybrid
    from backend.hybrid.neural_model import load_planner
    from backend.hybrid.predefined_contexts import CONTEXTS_BY_THEME
    from backend.hybrid.world_knowledge import load_knowledge
    from backend.product_scope import DIFFICULTIES, MISSION_TYPES, THEMES

    OUT.mkdir(parents=True, exist_ok=True)
    spec = importlib.util.spec_from_file_location("stage27_combinatorial", ROOT / "experiments/baselines/combinatorial_stage27.py")
    baseline = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(baseline)
    fixed_compose, fixed_validator = active_composition.compose_narrative, active_composition.validate_combinatorial_realization
    real_build_semantic = semantic_planner.build_semantic_plan
    def baseline_compose(*args, **kwargs):
        kwargs.pop("seed", None)
        return baseline.compose_narrative(*args, **kwargs)
    def choose_version(version: str) -> None:
        if version == "combinatorial_original":
            active_composition.compose_narrative = baseline_compose
            active_composition.validate_combinatorial_realization = baseline.validate_combinatorial_realization
            def baseline_semantic(**kwargs):
                kwargs["allow_related_frame"] = True
                return real_build_semantic(**kwargs)
            semantic_planner.build_semantic_plan = baseline_semantic
        else:
            active_composition.compose_narrative = fixed_compose
            active_composition.validate_combinatorial_realization = fixed_validator
            semantic_planner.build_semantic_plan = real_build_semantic

    official_knowledge = load_knowledge(ROOT / "backend/hybrid/world_knowledge.json")
    planner = load_planner(CHECKPOINT)
    versions = ("official", "combinatorial_original", "combinatorial_fixed")
    all_rows: dict[str, list[dict]] = {v: [] for v in versions}
    engines = {}
    for v in versions:
        choose_version(v)
        engines[v] = QuestForgeHybrid(planner, knowledge=official_knowledge,
            composition_mode="official" if v == "official" else "combinatorial")

    def run(version: str, req: MissionRequest, context: dict | None, protocol: str) -> dict:
        choose_version(version)
        started = time.perf_counter()
        try:
            result = engines[version].generate_one(req)
            fields = result.get("fields", {})
            errors = []
            for key, marker in (("validation", "valid"), ("causal_validation", "valid"), ("semantic_validation", "valid")):
                if result.get(key) is not None and not result[key].get(marker):
                    errors.extend(result[key].get("errors", []))
            comp = result.get("combinatorial_validation")
            if comp is not None and not comp.get("valid"):
                errors.extend(comp.get("errors", []))
            return {"version": version, "protocol": protocol, "theme": req.theme,
                "context_id": req.context_id or "random", "type": req.mission_type,
                "difficulty": req.difficulty, "seed": req.seed, "text": result.get("text", ""),
                "fields": fields, "plan": result.get("plan", {}),
                "narrative_plan": result.get("narrative_plan", {}), "causal_plan": result.get("causal_plan", {}),
                "valid": bool(result.get("validation", {}).get("valid") and result.get("causal_validation", {}).get("valid")
                    and result.get("semantic_validation", {}).get("valid") and (comp is None or comp.get("valid"))),
                "context_adherent": context is None or fold(context["event"]) in fold(fields.get("CONTEXTO", "")),
                "causal_valid": bool(result.get("causal_validation", {}).get("valid")),
                "semantic_valid": bool(result.get("semantic_validation", {}).get("valid")),
                "composition_valid": comp is None or bool(comp.get("valid")),
                "errors": errors, "latency_seconds": time.perf_counter() - started}
        except Exception as exc:
            return {"version": version, "protocol": protocol, "theme": req.theme,
                "context_id": req.context_id or "random", "type": req.mission_type,
                "difficulty": req.difficulty, "seed": req.seed, "text": "", "fields": {},
                "plan": {}, "narrative_plan": {}, "causal_plan": {}, "valid": False,
                "context_adherent": False, "causal_valid": False, "semantic_valid": False,
                "composition_valid": version == "official", "errors": [f"{type(exc).__name__}: {exc}"],
                "error": f"{type(exc).__name__}: {exc}", "latency_seconds": time.perf_counter() - started}

    # Stage 27 unchanged: 4 themes x 32 contexts x 20 seeds = 640 per engine.
    for theme, contexts in CONTEXTS_BY_THEME.items():
        for context in contexts:
            for seed in range(20):
                req = MissionRequest(theme, "Exploração", "Médio", seed=seed, context_id=context["id"])
                for version in versions:
                    all_rows[version].append(run(version, req, context, "stage27_640"))
        print(f"640 protocol: {theme} complete", flush=True)

    # Stage 28 original coverage: 32 predefined contexts x five types x three difficulty levels.
    stage28_rows = {v: [] for v in versions}
    request_idx = 0
    for theme, contexts in CONTEXTS_BY_THEME.items():
        for context in contexts:
            for mission_type in MISSION_TYPES:
                for difficulty in DIFFICULTIES:
                    seed = SEED_NOVEL + request_idx
                    request_idx += 1
                    req = MissionRequest(theme, mission_type, difficulty, seed=seed, context_id=context["id"])
                    for version in versions:
                        stage28_rows[version].append(run(version, req, context, "stage28_seed_novel_480"))
    for version in versions:
        all_rows[version].extend(stage28_rows[version])

    # Controlled same-request difficulty triplets with novel seeds, 40 contexts/types.
    difficulty_rows = {v: [] for v in versions}
    for theme_i, (theme, contexts) in enumerate(CONTEXTS_BY_THEME.items()):
        for context_i, context in enumerate(contexts[:2]):
            for type_i, mission_type in enumerate(MISSION_TYPES):
                seed = SEED_NOVEL + 50_000 + theme_i * 100 + context_i * 10 + type_i
                for difficulty in DIFFICULTIES:
                    req = MissionRequest(theme, mission_type, difficulty, seed=seed, context_id=context["id"])
                    for version in versions:
                        difficulty_rows[version].append(run(version, req, context, "difficulty_triplet_40"))
    for version in versions:
        all_rows[version].extend(difficulty_rows[version])

    # Random context / no context_id coverage, matching Etapa 28's 60 requests.
    random_rows = {v: [] for v in versions}
    for ti, theme in enumerate(THEMES):
        for mi, mission_type in enumerate(MISSION_TYPES):
            for di, difficulty in enumerate(DIFFICULTIES):
                req = MissionRequest(theme, mission_type, difficulty, seed=SEED_NOVEL + 60_000 + ti*100 + mi*10 + di)
                for version in versions:
                    random_rows[version].append(run(version, req, None, "random_context_60"))
    for version in versions:
        all_rows[version].extend(random_rows[version])

    # Same seed must be reproducible; consecutive batch draws must expose finite alternatives.
    repeatability = {v: {"same_seed_same_text": 0, "same_seed_requests": 0,
                         "consecutive_unique_texts": 0, "consecutive_batches": 0,
                         "batch_failures": [], "bounded_attempts": True} for v in versions}
    for i, mission_type in enumerate(MISSION_TYPES):
        for di, difficulty in enumerate(DIFFICULTIES):
            theme = THEMES[(i + di) % len(THEMES)]
            context = CONTEXTS_BY_THEME[theme][(i + di) % len(CONTEXTS_BY_THEME[theme])]
            req = MissionRequest(theme, mission_type, difficulty, seed=SEED_NOVEL+70_000+i*3+di, context_id=context["id"])
            for version in versions:
                first = run(version, req, context, "reproducibility")
                second = run(version, req, context, "reproducibility")
                data = repeatability[version]
                data["same_seed_requests"] += 1
                data["same_seed_same_text"] += int(first["text"] == second["text"] and bool(first["text"]))
                try:
                    batch = engines[version].generate(req, 3)
                except Exception as exc:
                    data["batch_failures"].append({"type": mission_type, "difficulty": difficulty,
                        "context_id": context["id"], "error": f"{type(exc).__name__}: {exc}"})
                    data["consecutive_batches"] += 1
                    continue
                data["consecutive_batches"] += 1
                data["consecutive_unique_texts"] += int(len({fold(x["text"]) for x in batch}) == len(batch))
                data["bounded_attempts"] = data["bounded_attempts"] and all(x.get("deduplication", {}).get("attempts", 0) <= 4 for x in batch)

    summary = {"protocols": {"stage27_640": {v: summarize([r for r in all_rows[v] if r["protocol"] == "stage27_640"]) for v in versions},
        "stage28_seed_novel_480": {v: summarize(stage28_rows[v]) for v in versions},
        "difficulty_triplet_40": {v: summarize(difficulty_rows[v]) for v in versions},
        "random_context_60": {v: summarize(random_rows[v]) for v in versions}}, "repeatability": repeatability,
        "by_theme_stage28": {v: {theme: summarize([r for r in stage28_rows[v] if r["theme"] == theme]) for theme in THEMES} for v in versions},
        "difficulty_differentiation": {v: difficulty_differentiation(difficulty_rows[v]) for v in versions},
        "by_context_stage28": {v: {context["id"]: summarize([r for r in stage28_rows[v] if r["context_id"] == context["id"]])
                                  for contexts in CONTEXTS_BY_THEME.values() for context in contexts} for v in versions}}
    (OUT / "comparison_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    for version in versions:
        (OUT / f"{version}_all_rows.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in all_rows[version]), encoding="utf-8")
    # Real, unedited examples: one example per theme x type x difficulty cell.
    examples = []
    for theme in THEMES:
        for mission_type in MISSION_TYPES:
            for difficulty in DIFFICULTIES:
                selected = next((r for r in stage28_rows["combinatorial_fixed"]
                    if r["theme"] == theme and r["type"] == mission_type and r["difficulty"] == difficulty and r["text"]), None)
                if selected:
                    examples.append(selected)
    (OUT / "corrected_real_examples.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in examples), encoding="utf-8")
    print(json.dumps({"protocols": summary["protocols"], "repeatability": repeatability}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
