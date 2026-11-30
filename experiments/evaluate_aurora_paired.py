"""Same-seed official vs isolated Aurora candidate evaluation (640 pairs)."""
from __future__ import annotations
import hashlib,json,re,sys,time,unicodedata
from collections import defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
OUT=ROOT/"dataset/processed/aurora_roleplay_ptbr"
CHECKPOINT=ROOT/"checkpoints/hybrid/narrative_planner_best_v2.pt"
THEMES=("Fantasia","Medieval","Ficção científica","Futurista")
TYPE="Exploração"; DIFFICULTY="Médio"; SEEDS=range(20)
STOP=set("a o os as um uma uns umas de da do das dos em no na nos nas por para com que e ou se ao aos à às pelo pela pelos pelas como entre até após antes durante sobre sua seu suas seus é foi ser são está estão muito mais menos ainda também sem não mas então quando onde qual quais isso esta esse essa ao seu suas sobre sob".split())
TOKEN=re.compile(r"[a-z0-9]{3,}")

def fold(s):
    s=unicodedata.normalize("NFD",s.casefold())
    return "".join(c for c in s if unicodedata.category(c)!="Mn")
def sketch(fields):
    text=" ".join(fields.get(k,"") for k in ("CONTEXTO","OBJETIVO","OBSTACULO","RECOMPENSA"))
    return {t for t in TOKEN.findall(fold(text)) if t not in STOP}
def metrics(rows):
    valid=[r for r in rows if r["text"]]
    texts=[fold(r["text"]) for r in valid]
    unique_texts=len(set(texts))
    fields={name:[fold(r["fields"].get(name,"")) for r in valid] for name in ("TITULO","OBJETIVO","OBSTACULO")}
    skeletons={"|".join(fold(r["fields"].get(k,"")) for k in ("TIPO","OBJETIVO","OBSTACULO","RECOMPENSA")) for r in valid}
    token_sets=[sketch(r["fields"]) for r in valid]
    similar_pairs=0
    for i,left in enumerate(token_sets):
        for right in token_sets[i+1:]:
            if not left or not right: continue
            union=len(left|right)
            sim=len(left&right)/union if union else 1.0
            if sim>=.80 and texts[i]!=texts[i+1]: similar_pairs+=1
    return {"requests":len(rows),"completed":len(valid),"valid":sum(r["valid"] for r in rows),"distinct_texts":unique_texts,"distinct_text_rate":unique_texts/max(1,len(rows)),"exact_text_repetitions":len(valid)-unique_texts,"distinct_titles":len(set(fields["TITULO"])),"distinct_objectives":len(set(fields["OBJETIVO"])),"distinct_obstacles":len(set(fields["OBSTACULO"])),"distinct_skeletons":len(skeletons),"near_semantic_pairs_jaccard_ge_0_80":similar_pairs,"context_adherent":sum(r["context_adherent"] for r in rows),"causally_valid":sum(r["causal_valid"] for r in rows),"semantic_valid":sum(r["semantic_valid"] for r in rows),"candidate_frames_used":sum(r["candidate_frame_used"] for r in rows),"mean_latency_seconds":sum(r["latency_seconds"] for r in rows)/max(1,len(rows))}

def main():
    from backend.hybrid.generator import MissionRequest,QuestForgeHybrid
    from backend.hybrid.neural_model import load_planner
    from backend.hybrid.predefined_contexts import CONTEXTS_BY_THEME
    official=json.loads((ROOT/"backend/hybrid/world_knowledge.json").read_text(encoding="utf-8"))
    candidate=json.loads((OUT/"candidate_runtime_knowledge.json").read_text(encoding="utf-8"))
    model=load_planner(CHECKPOINT)
    engines={"official":QuestForgeHybrid(model,knowledge=official),"candidate":QuestForgeHybrid(model,knowledge=candidate)}
    rows={"official":[],"candidate":[]}; all_start=time.perf_counter()
    for theme in THEMES:
        for context in CONTEXTS_BY_THEME[theme]:
            for seed in SEEDS:
                for version,engine in engines.items():
                    started=time.perf_counter()
                    try:
                        result=engine.generate_one(MissionRequest(theme,TYPE,DIFFICULTY,seed=seed,context_id=context["id"]))
                        fields=result["fields"]
                        narrative=result.get("narrative_plan") or {}
                        output={"version":version,"theme":theme,"context_id":context["id"],"seed":seed,"text":result["text"],"fields":fields,"plan":result["plan"],"narrative_plan":narrative,"valid":bool(result["validation"]["valid"] and result["causal_validation"]["valid"] and result["semantic_validation"]["valid"]),"structural_valid":result["validation"]["valid"],"causal_valid":result["causal_validation"]["valid"],"semantic_valid":result["semantic_validation"]["valid"],"context_adherent":context["event"].casefold() in fields.get("CONTEXTO","").casefold(),"candidate_frame_used":str(narrative.get("frame_id","")).startswith("aurora_"),"latency_seconds":time.perf_counter()-started,"error":None}
                    except Exception as exc:
                        output={"version":version,"theme":theme,"context_id":context["id"],"seed":seed,"text":"","fields":{},"plan":{},"narrative_plan":{},"valid":False,"structural_valid":False,"causal_valid":False,"semantic_valid":False,"context_adherent":False,"candidate_frame_used":False,"latency_seconds":time.perf_counter()-started,"error":f"{type(exc).__name__}: {exc}"}
                    rows[version].append(output)
            print(f"{context['id']}: {len(rows['official'])} pares",flush=True)
    for version in rows:
        (OUT/f"evaluation_{version}_640.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows[version]),encoding="utf-8")
    grouped={}
    for version,version_rows in rows.items():
        grouped[version]={"global":metrics(version_rows),"by_theme":{},"by_context":{}}
        for theme in THEMES:
            grouped[version]["by_theme"][theme]=metrics([r for r in version_rows if r["theme"]==theme])
        for context in CONTEXTS_BY_THEME.values():
            for entry in context:
                grouped[version]["by_context"][entry["id"]]=metrics([r for r in version_rows if r["context_id"]==entry["id"]])
    deltas={}
    keys=grouped["official"]["global"].keys()
    for key in keys:
        left=grouped["official"]["global"][key]; right=grouped["candidate"]["global"][key]
        if isinstance(left,(int,float)) and isinstance(right,(int,float)): deltas[key]=right-left
    sample_pairs=[]
    for ctx in ("floresta-criaturas","ruinas-magicas","sucessao-trono","planeta-desconhecido","contato-alienigena","rebeliao-robos","cidade-cyberpunk","tecnologia-roubada"):
        pair={version:next(r for r in rows[version] if r["context_id"]==ctx and r["seed"]==7) for version in rows}
        sample_pairs.append({"context_id":ctx,"seed":7,"official":pair["official"]["text"],"candidate":pair["candidate"]["text"],"official_valid":pair["official"]["valid"],"candidate_valid":pair["candidate"]["valid"],"candidate_frame_id":pair["candidate"]["narrative_plan"].get("frame_id")})
    summary={"protocol":{"requests_per_version":640,"paired":True,"themes":list(THEMES),"contexts":32,"seeds":list(SEEDS),"type":TYPE,"difficulty":DIFFICULTY,"checkpoint_sha256":hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest(),"same_parameters_and_seeds":True},"versions":grouped,"candidate_minus_official_global":deltas,"semantic_similarity_method":"pairwise Jaccard over normalized content-word sets from CONTEXTO/OBJETIVO/OBSTACULO/RECOMPENSA; threshold 0.80; heuristic, not human judgment or embedding model","contradictions":"not independently adjudicated; causal/structural/semantic validators are proxies","elapsed_seconds":time.perf_counter()-all_start,"samples_unedited":sample_pairs}
    (OUT/"evaluation_paired_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({v:x["global"] for v,x in grouped.items()},ensure_ascii=False,indent=2));print("DELTA",json.dumps(deltas,ensure_ascii=False))
if __name__=="__main__":main()
