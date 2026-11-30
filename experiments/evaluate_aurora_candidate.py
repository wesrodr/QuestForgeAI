"""Paired 640-request diversity evaluation for the official and Aurora candidates.

Official baseline is always measured. The Aurora side is intentionally emitted
as not evaluable until candidate context modules pass human/source validation;
unverified roleplay claims must not be activated as generator facts.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
OUT=ROOT/"dataset/processed/aurora_roleplay_ptbr"
CHECKPOINT=ROOT/"checkpoints/hybrid/narrative_planner_best_v2.pt"
THEME_NAMES=("Fantasia","Medieval","Ficção científica","Futurista")
TYPE="Exploração"
DIFFICULTY="Médio"
SEEDS=range(20)

def fold(s):
    s=unicodedata.normalize("NFD",s.casefold())
    return "".join(c for c in s if unicodedata.category(c)!="Mn")

def main():
    from backend.hybrid.generator import MissionRequest, QuestForgeHybrid
    from backend.hybrid.neural_model import load_planner
    from backend.hybrid.predefined_contexts import CONTEXTS_BY_THEME
    engine=QuestForgeHybrid(load_planner(CHECKPOINT))
    rows=[]; started_all=time.perf_counter()
    for theme in THEME_NAMES:
        for context in CONTEXTS_BY_THEME[theme]:
            for seed in SEEDS:
                start=time.perf_counter()
                try:
                    result=engine.generate_one(MissionRequest(theme,TYPE,DIFFICULTY,seed=seed,context_id=context["id"]))
                    fields=result["fields"]
                    rows.append({"theme":theme,"context_id":context["id"],"seed":seed,"text":result["text"],"fields":fields,"plan":result["plan"],"narrative_plan":result["narrative_plan"],"valid":bool(result["validation"]["valid"] and result["causal_validation"]["valid"] and result["semantic_validation"]["valid"]),"context_adherent":context["label"].casefold() in fields.get("CONTEXTO","").casefold() or context["event"].casefold() in fields.get("CONTEXTO","").casefold(),"causal_valid":bool(result["causal_validation"]["valid"]),"latency_seconds":time.perf_counter()-start,"error":None})
                except Exception as exc:
                    rows.append({"theme":theme,"context_id":context["id"],"seed":seed,"text":"","fields":{},"plan":{},"narrative_plan":{},"valid":False,"context_adherent":False,"causal_valid":False,"latency_seconds":time.perf_counter()-start,"error":f"{type(exc).__name__}: {exc}"})
            print(f"Concluído {context['id']}: {len(rows)} solicitações",flush=True)
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"evaluation_official_640.jsonl").write_text("".join(json.dumps(x,ensure_ascii=False)+"\n" for x in rows),encoding="utf-8")
    valid=[r for r in rows if r["text"]]
    texts=[fold(r["text"]) for r in valid]
    summaries=[]
    for field in ("TITULO","OBJETIVO","OBSTACULO"):
        values=[fold(r["fields"].get(field,"")) for r in valid]
        summaries.append((field,len(set(values))))
    skeletons={}
    for r in valid:
        skeleton="|".join(fold(r["fields"].get(k,"")) for k in ("TIPO","OBJETIVO","OBSTACULO","RECOMPENSA"))
        skeletons[skeleton]=1
    duplicate_texts=len(valid)-len(set(texts))
    summary={"official_baseline":{"requests":len(rows),"completed":len(valid),"valid":sum(x["valid"] for x in rows),"distinct_texts":len(set(texts)),"exact_text_repetitions":duplicate_texts,"distinct_skeletons":len(skeletons),"distinct_titles":dict(summaries)["TITULO"],"distinct_objectives":dict(summaries)["OBJETIVO"],"distinct_obstacles":dict(summaries)["OBSTACULO"],"context_adherent":sum(x["context_adherent"] for x in rows),"causally_valid":sum(x["causal_valid"] for x in rows),"mean_latency_seconds":sum(x["latency_seconds"] for x in rows)/max(1,len(rows)),"elapsed_seconds":time.perf_counter()-started_all,"checkpoint":str(CHECKPOINT.relative_to(ROOT)),"checkpoint_sha256":hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()},"aurora_candidate":{"requests":0,"status":"not_evaluated","reason":"Candidatos de diálogos contêm alegações ficcionais não verificadas e ainda não passaram revisão de coerência, licenciamento/procedência acadêmica e validação por contexto. Não foram ativados como fatos do gerador.","no_metrics_invented":True},"paired_comparison":"indisponível: não existe versão executável candidata aprovada; comparar como se estivesse integrada seria enganoso","samples_unedited":[{k:r.get(k) for k in ("theme","context_id","seed","text","valid")} for r in valid[:8]]}
    (OUT/"evaluation_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=="__main__": main()
