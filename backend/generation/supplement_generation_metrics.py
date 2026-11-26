"""Add copy/repetition/invalid-byte diagnostics to paired raw generations."""
import json
from collections import Counter
from pathlib import Path
import re
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.generation.validation import validate_generated_quest

ARTIFACTS = PROJECT_ROOT / "artifacts" / "etapa_11_4_2026-11-26"
TAG = "specialization_from_best_v3_step_002000"
_WORD = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]+", re.UNICODE)
ACTION_STEMS = ("encontr", "localiz", "reun", "recuper", "map", "registr", "identific", "proteg", "entreg", "investig", "desativ", "conduz", "resgat", "negoci", "imped", "atravess", "descobr", "obter", "repar", "escolt", "abr", "recobr", "red", "conter", "captur", "isolar", "evacu", "constru", "selar")


def normalized(values):
    return " ".join(" ".join(values).casefold().split())


def main():
    dataset = (PROJECT_ROOT / "dataset" / "quests.txt").read_text(encoding="utf-8")
    blocks = [b.strip() for b in dataset.split("\n\n") if b.strip()]
    manifest = json.loads((PROJECT_ROOT / "dataset" / "splits_manifest.json").read_text(encoding="utf-8"))
    train_records = [blocks[row["index"]] for row in manifest["records"] if row["split"] == "train"]
    train_parsed = [validate_generated_quest(text)["fields"] for text in train_records]
    train_titles = {fields.get("TITULO", "").casefold() for fields in train_parsed}
    train_bodies = {normalized([fields.get(k, "") for k in ("TITULO", "CONTEXTO", "OBJETIVO", "OBSTACULO", "RECOMPENSA")]) for fields in train_parsed}
    raw_path = ARTIFACTS / f"paired_generations_raw_{TAG}.jsonl"
    rows = [json.loads(line) for line in raw_path.read_text(encoding="utf-8").splitlines()]
    groups = {}
    for row in rows:
        result = validate_generated_quest(row["raw_output"])
        fields = result["fields"]
        body = normalized([fields.get(k, "") for k in ("TITULO", "CONTEXTO", "OBJETIVO", "OBSTACULO", "RECOMPENSA")])
        obj = fields.get("OBJETIVO", "").casefold()
        extra = {
            "invalid_utf8_replacement_count": row["raw_output"].count("\ufffd"),
            "exact_training_title_match": fields.get("TITULO", "").casefold() in train_titles,
            "exact_training_narrative_body_match": bool(body) and body in train_bodies,
            "objective_action_stem_heuristic": any(stem in obj for stem in ACTION_STEMS),
        }
        row["automated_metrics"].update(extra)
        key = (row["model"], row["temperature"], row["top_k"])
        groups.setdefault(key, []).append(row)
    summary_path = ARTIFACTS / f"paired_generation_metrics_{TAG}.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    for (model, temp, top_k), group in groups.items():
        titles = [r["raw_output"].split("[TITULO] ", 1)[1].splitlines()[0].strip().casefold()
                  for r in group if "[TITULO] " in r["raw_output"]]
        title_dupes = len(titles) - len(set(titles))
        path_key = f"{model}|temp={temp}|top_k={top_k}"
        # A machine estimate only: it cannot judge whether the goal is actionable.
        result = summary["results"][path_key]
        result.update({
            "exact_training_title_matches": sum(r["automated_metrics"]["exact_training_title_match"] for r in group),
            "exact_training_narrative_body_matches": sum(r["automated_metrics"]["exact_training_narrative_body_match"] for r in group),
            "outputs_with_invalid_utf8_bytes": sum(r["automated_metrics"]["invalid_utf8_replacement_count"] > 0 for r in group),
            "invalid_utf8_replacement_characters": sum(r["automated_metrics"]["invalid_utf8_replacement_count"] for r in group),
            "objective_action_stem_heuristic_count": sum(r["automated_metrics"]["objective_action_stem_heuristic"] for r in group),
            "duplicate_generated_titles": title_dupes,
        })
    summary["metric_caveats"] = ["Exact-copy comparisons and word-bigram Dice use only the 400 training missions.",
                                 "Action-stem detection is a heuristic, not a semantic test of measurability.",
                                 "Grammar, coherence, theme fit of narrative fields, and objective/reward relevance require qualitative review."]
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    with raw_path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows: fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(summary["results"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
