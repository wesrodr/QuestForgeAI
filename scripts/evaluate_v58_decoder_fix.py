"""Validation-only paired re-evaluation after V5.8 decoder/validator correction.

This script skips lines labeled test before JSON parsing and never reads test rows.
"""
from __future__ import annotations
import argparse, hashlib, json, re, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
import torch
from backend.training.v5_tokenizer import V5ByteBPETokenizer
from backend.v5_mission_runtime import (generate_free_detailed, generate_structured_detailed,
    parse_and_validate, prompt_for)
from scripts.v5_checkpoint import load
from backend.experiment_tracking import MLflowRun

DATA = ROOT / "dataset/gold/combinatorial/supervised_pairs.jsonl"
OLD02 = ROOT / "artifacts/v5/mission_distillation/v58_distillation_lr1e4_run02/generations/epoch_01_free.jsonl"
OLD03 = ROOT / "artifacts/v5/mission_distillation/v58_distillation_lr3e4_run03/generations/epoch_08_free.jsonl"
CKPTS = {
    "Run02_epoch01": ROOT / "artifacts/v5/mission_distillation/v58_distillation_lr1e4_run02/checkpoint_best.pt",
    "Run03_epoch08": ROOT / "artifacts/v5/mission_distillation/v58_distillation_lr3e4_run03/checkpoint_best.pt",
}
TEMPERATURE, TOP_K, REPETITION = 0.75, 40, 1.08

def load_val_without_test():
    val = []
    with DATA.open("r", encoding="utf-8") as src:
        for line in src:
            if not line.strip() or re.search(r'"split"\s*:\s*"test"', line):
                continue
            row = json.loads(line)
            if row.get("split") == "validation": val.append(row)
    if len(val) != 525: raise RuntimeError(f"expected 525 validation rows, found {len(val)}")
    return val

def select_sample(rows, limit=64):
    # Preserve the eight development IDs, then greedily maximize theme/type/difficulty/context coverage.
    reference = [json.loads(line) for line in OLD03.read_text(encoding="utf-8").splitlines() if line.strip()]
    dev_ids = [item["example_id"] for item in reference]
    by_id = {row["example_id"]: row for row in rows}
    selected = [by_id[x] for x in dev_ids]
    covered = {k: {r[k] for r in selected} for k in ("theme", "mission_type", "difficulty", "context_id")}
    remaining = [r for r in rows if r["example_id"] not in set(dev_ids)]
    while len(selected) < limit:
        def score(row):
            diversity = sum(row[k] not in covered[k] for k in covered)
            tie = hashlib.sha256(("v58-fix:" + row["example_id"]).encode()).hexdigest()
            return diversity, tie
        chosen = max(remaining, key=score); remaining.remove(chosen); selected.append(chosen)
        for key in covered: covered[key].add(chosen[key])
    return selected, dev_ids

def input_context(row):
    return row["context_in"].split("[CONTEXTO_IN]", 1)[-1].strip()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, choices=(8, 64), default=64)
    args = parser.parse_args()
    rows, = (load_val_without_test(),)
    chosen, dev_ids = select_sample(rows, args.limit)
    output = ROOT / f"reports/v58_decoder_fix_validation_{args.limit}.json"
    raw_path = ROOT / f"reports/v58_decoder_fix_generations_{args.limit}.jsonl"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = None
    models = {}
    for name, path in CKPTS.items():
        model, tk, _, payload = load(path, map_location=device)
        if tokenizer is None: tokenizer = tk
        elif tk.to_state() != tokenizer.to_state(): raise RuntimeError("checkpoint tokenizer mismatch")
        model.eval(); models[name] = model
    start = time.perf_counter(); records = []
    known = set(dev_ids)
    for index, row in enumerate(chosen):
        # Reuse Run03's historical seeds for the eight known prompts; derive stable seeds for new rows.
        if row["example_id"] in known:
            old = next(json.loads(line) for line in OLD03.read_text(encoding="utf-8").splitlines()
                       if line.strip() and json.loads(line)["example_id"] == row["example_id"])
            seed = old["seed"]
        else:
            seed = int(hashlib.sha256(("decoder-fix:" + row["example_id"]).encode()).hexdigest()[:8], 16)
        context = input_context(row)
        prompt = prompt_for(row["theme"], row["mission_type"], row["difficulty"], context)
        for model_name, model in models.items():
            for mode, decoder in (("free", generate_free_detailed), ("structural", generate_structured_detailed)):
                began = time.perf_counter()
                out = decoder(model, tokenizer, prompt, seed=seed, temperature=TEMPERATURE,
                              top_k=TOP_K, repetition=REPETITION)
                latency = time.perf_counter() - began
                check = parse_and_validate(out["raw"], row["theme"], row["mission_type"], row["difficulty"],
                                           termination_reason=out["termination_reason"], context_in=context)
                records.append({"example_id": row["example_id"], "theme": row["theme"],
                    "mission_type": row["mission_type"], "difficulty": row["difficulty"],
                    "context_id": row["context_id"], "context_in": context, "seed": seed,
                    "checkpoint": model_name, "mode": mode, "raw": out["raw"],
                    "generated_tokens": out["tokens"], "termination_reason": out["termination_reason"],
                    "latency_seconds": latency, "accepted": check["accepted"], "errors": check["errors"],
                    "schema_complete": check["schema_complete"],
                    "lexical_anchor_diagnostics": check["lexical_anchor_diagnostics"]})
        print(f"{index+1}/64 {row['example_id']} done", flush=True)
    elapsed = time.perf_counter() - start
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    with raw_path.open("w", encoding="utf-8", newline="\n") as out:
        for record in records: out.write(json.dumps(record, ensure_ascii=False) + "\n")
    summary = {"protocol": "paired_validation_only_decoder_fix", "test_rows_loaded": 0,
        "validation_pool": len(rows), "selected": len(chosen), "known_development_ids": dev_ids,
        "sample_ids": [r["example_id"] for r in chosen], "seeds": {r["example_id"]: next(x["seed"] for x in records if x["example_id"] == r["example_id"]) for r in chosen},
        "device": str(device), "temperature": TEMPERATURE, "top_k": TOP_K, "repetition": REPETITION,
        "context_window": 512, "total_generation_seconds": elapsed,
        "samples_per_second": len(records)/max(elapsed, 1e-9), "generations": len(records),
        "groups": {}}
    for checkpoint in CKPTS:
        for mode in ("free", "structural"):
            group = [r for r in records if r["checkpoint"] == checkpoint and r["mode"] == mode]
            summary["groups"][checkpoint + "/" + mode] = {
                "n": len(group), "accepted": sum(r["accepted"] for r in group),
                "schema_complete": sum(r["schema_complete"] for r in group),
                "truncated": sum(r["termination_reason"] in {"token_budget_exhausted", "prompt_exceeds_transformer_context"} for r in group),
                "mean_tokens": sum(r["generated_tokens"] for r in group)/max(1,len(group)),
                "mean_latency_seconds": sum(r["latency_seconds"] for r in group)/max(1,len(group)),
                "termination_reasons": {reason: sum(x["termination_reason"]==reason for x in group) for reason in sorted({x["termination_reason"] for x in group})},
                "rejection_reasons": {e: sum(e in x["errors"] for x in group) for e in sorted({e for x in group for e in x["errors"]})}}
    with output.open("w", encoding="utf-8") as out: json.dump(summary, out, ensure_ascii=False, indent=2)
    tracking = MLflowRun("QuestForgeAI V5.8 decoder correction", "paired_validation_64",
        enabled=True, tags={"phase":"Etapa 4.1", "split":"validation_only", "test_rows_loaded":"0"}).start({
            "samples":64,"checkpoints":2,"decoding_modes":2,"temperature":TEMPERATURE,
            "top_k":TOP_K,"repetition":REPETITION,"window":512,"sampling":"seeded per prompt"})
    try:
        for key, group in summary["groups"].items():
            tracking.log_metrics({f"{key}.accepted_rate": group["accepted"]/group["n"],
                                  f"{key}.schema_complete_rate": group["schema_complete"]/group["n"],
                                  f"{key}.mean_latency_seconds": group["mean_latency_seconds"],
                                  f"{key}.mean_tokens": group["mean_tokens"]})
            tracking.log_dict(summary, "summary.json"); tracking.log_artifact(raw_path, "generations")
    finally: tracking.end()
    print(json.dumps(summary, ensure_ascii=False, indent=2))

if __name__ == "__main__": main()
