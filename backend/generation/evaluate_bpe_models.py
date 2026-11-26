"""Paired, offline evaluation of the legacy character model and byte-BPE model."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.generation.generator import generate_text, load_generator
from backend.generation.validation import validate_generated_quest

ARTIFACTS = PROJECT_ROOT / "artifacts" / "etapa_11_4_2026-11-26"
OLD_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "etapa_11_3_2026-11-26" / "questforge_best_val_iter_5000.pt"
SPECIALIZATION_STAGE = "specialization_from_best_v3"
SETTINGS = ((0.5, 10), (0.7, 20), (0.9, 40))
THEMES = ("Fantasia", "Ficção Científica", "Medieval", "Futurista", "Contemporâneo")
TYPES = ("Exploração", "Combate", "Investigação", "Sobrevivência", "Diplomacia e intriga social")
DIFFICULTIES = ("Fácil", "Média", "Difícil")
_WORD = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]+", re.UNICODE)


def make_prompts():
    rows = []
    for i in range(25):
        theme = THEMES[i % len(THEMES)]
        quest_type = TYPES[(i * 2 + i // 5) % len(TYPES)]
        difficulty = DIFFICULTIES[(i // 2) % len(DIFFICULTIES)]
        rows.append({"prompt_id": f"P{i+1:02d}", "theme": theme, "type": quest_type,
                     "difficulty": difficulty,
                     "prompt": f"[TEMA] {theme}\n[DIFICULDADE] {difficulty}\n[TIPO] {quest_type}\n[TITULO] "})
    return rows


def training_mission_texts():
    raw = (PROJECT_ROOT / "dataset" / "quests.txt").read_text(encoding="utf-8")
    quests = [part.strip() for part in raw.split("\n\n") if part.strip()]
    manifest = json.loads((PROJECT_ROOT / "dataset" / "splits_manifest.json").read_text(encoding="utf-8"))
    return [quests[row["index"]] for row in manifest["records"] if row["split"] == "train"]


def words(text):
    return [w.casefold() for w in _WORD.findall(text)]


def bigrams(text):
    tokens = words(text)
    return set(zip(tokens, tokens[1:]))


def similarity_metrics(text, training_sets):
    validation = validate_generated_quest(text)
    fields = validation["fields"]
    body = " ".join(fields.get(field, "") for field in ("TITULO", "CONTEXTO", "OBJETIVO", "OBSTACULO", "RECOMPENSA"))
    gramset = bigrams(body if body.strip() else text)
    scores = []
    for sample in training_sets:
        denom = len(gramset) + len(sample)
        scores.append((2 * len(gramset & sample) / denom) if denom else 0.0)
    return max(scores, default=0.0)


def metrics_for(row, training_sets):
    result = validate_generated_quest(row["raw_output"])
    fields = result["fields"]
    lexical = words(" ".join(fields.values()))
    ngrams = [tuple(lexical[i:i+4]) for i in range(max(0, len(lexical)-3))]
    repeat4 = 1.0 - len(set(ngrams)) / max(1, len(ngrams))
    obj = fields.get("OBJETIVO", "").casefold()
    action_verbs = ("encontr", "localiz", "reun", "recuper", "map", "registr", "identific", "proteg", "entreg", "investig", "desativ", "conduz", "resgat", "negoci", "imped", "atravess", "descobr", "obter", "repar", "escolt")
    return {"strict_complete": result["valid"], "validation_errors": result["errors"],
            "fim_present": row["raw_output"].rstrip().endswith("[FIM]"),
            "requested_categories_match": all(fields.get(k) == row[v] for k,v in (("TEMA","theme"),("TIPO","type"),("DIFICULDADE","difficulty"))) if fields else False,
            "empty_fields": [k for k,v in fields.items() if not v.strip()],
            "objective_action_verb_heuristic": any(stem in obj for stem in action_verbs),
            "unique_word_ratio": len(set(lexical))/max(1,len(lexical)),
            "repeated_4gram_ratio": repeat4,
            "max_training_mission_word_bigram_dice": similarity_metrics(row["raw_output"], training_sets)}


def main():
    legacy, legacy_tokenizer = load_generator(OLD_CHECKPOINT, "cuda" if torch.cuda.is_available() else "cpu")
    stage_summary = json.loads((ARTIFACTS / f"{SPECIALIZATION_STAGE}_summary.json").read_text(encoding="utf-8"))
    best_row = min(stage_summary["history"], key=lambda row: row["validation_loss"])
    new_path = PROJECT_ROOT / "checkpoints" / "etapa_11_4_2026-11-26" / SPECIALIZATION_STAGE / f"questforge_{SPECIALIZATION_STAGE}_best_{int(best_row['step']):06d}.pt"
    model, tokenizer = load_generator(new_path, "cuda" if torch.cuda.is_available() else "cpu")
    training_sets = [bigrams(text) for text in training_mission_texts()]
    evaluation_tag = f"{SPECIALIZATION_STAGE}_step_{int(best_row['step']):06d}"
    output_path = ARTIFACTS / f"paired_generations_raw_{evaluation_tag}.jsonl"
    prompt_rows = make_prompts()
    summary = {"prompt_count": len(prompt_rows), "settings": [{"temperature": t, "top_k": k} for t,k in SETTINGS],
               "models": {"legacy": str(OLD_CHECKPOINT.relative_to(PROJECT_ROOT)), "byte_bpe_specialized": str(new_path.relative_to(PROJECT_ROOT))},
               "max_new_tokens": 800, "seed_scheme": "same seed=20261126+prompt_index for each prompt, sampler and model", "results": {}}
    with output_path.open("w", encoding="utf-8", newline="\n") as fh:
        for prompt_row in prompt_rows:
            prompt = prompt_row["prompt"]
            for temperature, top_k in SETTINGS:
                seed = 20261126 + int(prompt_row["prompt_id"][1:])
                for name, current_model, current_tokenizer in (("legacy_char", legacy, legacy_tokenizer), ("bpe_specialized", model, tokenizer)):
                    torch.manual_seed(seed)
                    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
                    raw = generate_text(current_model, current_tokenizer, prompt, 800,
                                        temperature=temperature, top_k=top_k, stop_marker="[FIM]")
                    row = {**prompt_row, "prompt": prompt, "model": name, "seed": seed,
                           "temperature": temperature, "top_k": top_k,
                           "max_new_tokens": 800, "raw_output": raw}
                    row["automated_metrics"] = metrics_for(row, training_sets)
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n"); fh.flush()
    records = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines()]
    for model_name in ("legacy_char", "bpe_specialized"):
        for temperature, top_k in SETTINGS:
            group = [r for r in records if r["model"] == model_name and r["temperature"] == temperature and r["top_k"] == top_k]
            key = f"{model_name}|temp={temperature}|top_k={top_k}"
            summary["results"][key] = {
                "n": len(group), "complete_count": sum(r["automated_metrics"]["strict_complete"] for r in group),
                "complete_percent": 100*sum(r["automated_metrics"]["strict_complete"] for r in group)/max(1,len(group)),
                "fim_count": sum(r["automated_metrics"]["fim_present"] for r in group),
                "requested_categories_match_count": sum(r["automated_metrics"]["requested_categories_match"] for r in group),
                "mean_unique_word_ratio": sum(r["automated_metrics"]["unique_word_ratio"] for r in group)/max(1,len(group)),
                "mean_repeated_4gram_ratio": sum(r["automated_metrics"]["repeated_4gram_ratio"] for r in group)/max(1,len(group)),
                "mean_max_training_bigram_dice": sum(r["automated_metrics"]["max_training_mission_word_bigram_dice"] for r in group)/max(1,len(group)),
            }
    (ARTIFACTS / f"paired_generation_metrics_{evaluation_tag}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary["results"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
