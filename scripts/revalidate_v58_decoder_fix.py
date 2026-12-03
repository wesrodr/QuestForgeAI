"""Recompute deterministic checks on saved validation generations; never loads test rows."""
from __future__ import annotations
import argparse, json, sys
import re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from backend.v5_mission_runtime import parse_and_validate
from backend.v5_mission_runtime import prompt_for
from backend.training.v5_tokenizer import V5ByteBPETokenizer
from backend.experiment_tracking import MLflowRun

def main(size=64):
    raw_path=ROOT/f"reports/v58_decoder_fix_generations_{size}.jsonl"
    summary_path=ROOT/f"reports/v58_decoder_fix_validation_{size}.json"
    records=[json.loads(x) for x in raw_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    rows={}
    with (ROOT/"dataset/gold/combinatorial/supervised_pairs.jsonl").open(encoding="utf-8") as source:
        for line in source:
            if not line.strip() or re.search(r'"split"\s*:\s*"test"',line): continue
            item=json.loads(line)
            if item.get("split")=="validation": rows[item["example_id"]]=item
    tk=V5ByteBPETokenizer.load(ROOT/"artifacts/v5/tokenizer/tokenizer.json")
    for row in records:
        checked=parse_and_validate(row["raw"],row["theme"],row["mission_type"],row["difficulty"],
            termination_reason=row.get("termination_reason"),context_in=row.get("context_in"))
        row["accepted"]=checked["accepted"]; row["schema_complete"]=checked["schema_complete"]
        row["errors"]=checked["errors"]; row["lexical_anchor_diagnostics"]=checked["lexical_anchor_diagnostics"]
        row["semantic_warnings"]=checked["semantic_warnings"]
        source=rows[row["example_id"]]
        prompt=prompt_for(row["theme"],row["mission_type"],row["difficulty"],row["context_in"])
        row["prompt"]=prompt
        row["prompt_tokens"]=len(tk.encode(prompt))
        row["remaining_context_tokens"]=512-row["prompt_tokens"]
        row["gold_target_tokens"]=len(tk.encode(source["target"]+"\n[EOS]"))
        row["gold_sequence_tokens"]=row["prompt_tokens"]+row["gold_target_tokens"]
    summary=json.loads(summary_path.read_text(encoding="utf-8"))
    summary["validator_revision"]="deterministic-v2; pseudowords advisory only"
    summary["integrity_summary"]={"outputs":len(records),
        "unicode_replacement_character":sum("\ufffd" in r["raw"] for r in records),
        "bos_in_outputs":sum("[BOS]" in r["raw"] for r in records),
        "pad_in_outputs":sum("[PAD]" in r["raw"] for r in records),
        "terminated_at_fim":sum(r["termination_reason"] in {"fim","fim_eos"} for r in records),
        "eos_before_fim":sum(r["termination_reason"]=="eos_before_fim" for r in records)}
    summary["groups"]={}
    summary["budget_diagnostics"]={"context_window":512,
        "mean_prompt_tokens":sum(r["prompt_tokens"] for r in records)/max(1,len(records)),
        "minimum_remaining_context_tokens":min((r["remaining_context_tokens"] for r in records),default=0),
        "maximum_gold_target_tokens":max((r["gold_target_tokens"] for r in records),default=0),
        "gold_sequences_over_context":sum(r["gold_sequence_tokens"]>512 for r in {x["example_id"]:x for x in records}.values()),
        "generated_at_or_beyond_remaining_context":sum(r["generated_tokens"]>=r["remaining_context_tokens"] for r in records)}
    for checkpoint in sorted({r["checkpoint"] for r in records}):
        for mode in ("free","structural"):
            group=[r for r in records if r["checkpoint"]==checkpoint and r["mode"]==mode]
            if not group: continue
            summary["groups"][checkpoint+"/"+mode]={"n":len(group),
                "accepted":sum(r["accepted"] for r in group),"schema_complete":sum(r["schema_complete"] for r in group),
                "truncated":sum(r["termination_reason"] in {"token_budget_exhausted","prompt_exceeds_transformer_context"} for r in group),
                "mean_tokens":sum(r["generated_tokens"] for r in group)/len(group),
                "mean_latency_seconds":sum(r["latency_seconds"] for r in group)/len(group),
                "termination_reasons":{v:sum(r["termination_reason"]==v for r in group) for v in sorted({r["termination_reason"] for r in group})},
                "rejection_reasons":{e:sum(e in r["errors"] for r in group) for e in sorted({e for r in group for e in r["errors"]})},
                "semantic_warning_counts":{w:sum(w in r["semantic_warnings"] for r in group) for w in sorted({w for r in group for w in r["semantic_warnings"]})},
                "outputs_with_possible_pseudoword_candidates":sum(bool(r["lexical_anchor_diagnostics"].get("possible_pseudoword_candidates")) for r in group)}
    raw_path.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in records),encoding="utf-8")
    summary_path.write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    run=MLflowRun("QuestForgeAI V5.8 decoder correction","deterministic_revalidation_"+str(size),enabled=True,
        tags={"phase":"Etapa 4.1","split":"validation_only","test_rows_loaded":"0"}).start({"samples":size,"validator_revision":"deterministic-v2"})
    try:
        for key,g in summary["groups"].items():
            run.log_metrics({key+".accepted_rate":g["accepted"]/g["n"],key+".schema_complete_rate":g["schema_complete"]/g["n"]})
        run.log_dict(summary,"summary_revalidated.json"); run.log_artifact(raw_path,"generations_revalidated")
    finally: run.end()
    print(json.dumps(summary["groups"],ensure_ascii=False,indent=2))
if __name__=="__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("--size",type=int,choices=(8,64),default=64)
    main(parser.parse_args().size)
