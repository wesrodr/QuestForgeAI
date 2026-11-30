"""One-seed-per-context/type smoke coverage for the combinatorial engine."""
import json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
OUT=ROOT/"dataset/processed/etapa_27_combinatorial"
def main():
    from backend.hybrid.generator import MissionRequest,QuestForgeHybrid
    from backend.hybrid.neural_model import load_planner,TYPES
    from backend.hybrid.predefined_contexts import CONTEXTS_BY_THEME
    from backend.hybrid.world_knowledge import load_knowledge
    engine=QuestForgeHybrid(load_planner(ROOT/"checkpoints/hybrid/narrative_planner_best_v2.pt"),knowledge=load_knowledge(),composition_mode="combinatorial")
    rows=[];i=0;times={"Fácil":0,"Médio":1,"Difícil":2}
    difficulties=("Fácil","Médio","Difícil")
    for theme,contexts in CONTEXTS_BY_THEME.items():
        for context in contexts:
            for j,mission_type in enumerate(TYPES):
                difficulty=difficulties[(i+j)%len(difficulties)];seed=910000+i*10+j;start=time.perf_counter()
                try:
                    r=engine.generate_one(MissionRequest(theme,mission_type,difficulty,seed=seed,context_id=context["id"]))
                    rows.append({"theme":theme,"context_id":context["id"],"type":mission_type,"difficulty":difficulty,"seed":seed,"valid":bool(r["validation"]["valid"] and r["causal_validation"]["valid"] and r["semantic_validation"]["valid"] and r["combinatorial_validation"]["valid"]),"context_preserved":r["context_id"]==context["id"],"type_preserved":r["fields"]["TIPO"]==mission_type,"intent":r["plan"]["intent"],"strategy":r["composition"]["strategy"],"causal_route":r["composition"]["causal_route"],"text":r["text"],"latency_seconds":time.perf_counter()-start,"error":None})
                except Exception as exc:
                    rows.append({"theme":theme,"context_id":context["id"],"type":mission_type,"difficulty":difficulty,"seed":seed,"valid":False,"context_preserved":False,"type_preserved":False,"latency_seconds":time.perf_counter()-start,"error":f"{type(exc).__name__}: {exc}"})
            i+=1
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"type_coverage_160.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows),encoding="utf-8")
    summary={"requests":len(rows),"valid":sum(r["valid"] for r in rows),"context_preserved":sum(r["context_preserved"] for r in rows),"type_preserved":sum(r["type_preserved"] for r in rows),"by_type":{t:{"valid":sum(r["valid"] for r in rows if r["type"]==t),"requests":sum(1 for r in rows if r["type"]==t),"intents":sorted({r.get("intent") for r in rows if r["type"]==t and r.get("intent")}),"strategies":len({r.get("strategy") for r in rows if r["type"]==t and r.get("strategy")})} for t in TYPES},"errors":[{k:r[k] for k in ("theme","context_id","type","difficulty","seed","error")} for r in rows if r.get("error")],"note":"5 types × 32 contexts, one deterministic seed per pair; coverage smoke, separate from 640-request paired protocol."}
    (OUT/"type_coverage_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf-8");print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=="__main__":main()
