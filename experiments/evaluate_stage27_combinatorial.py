"""Paired same-seed evaluation of official vs combinatorial planning."""
from __future__ import annotations
import hashlib,json,re,sys,time,unicodedata
from collections import defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
OUT=ROOT/"dataset/processed/etapa_27_combinatorial";CHECKPOINT=ROOT/"checkpoints/hybrid/narrative_planner_best_v2.pt"
THEMES=("Fantasia","Medieval","Ficção científica","Futurista")
TYPE="Exploração";DIFFICULTY="Médio";SEEDS=range(20)
STOP=set("a o os as um uma uns umas de da do das dos em no na nos nas por para com que e ou se ao aos à às pelo pela pelos pelas como entre até após antes durante sobre sua seu suas é foi ser são está estão muito mais menos ainda também sem não mas então quando onde qual quais isso esta esse essa".split())
TOKEN=re.compile(r"[a-z0-9]{3,}")

def fold(value):
    value=unicodedata.normalize("NFD",value.casefold())
    return "".join(c for c in value if unicodedata.category(c)!="Mn")
def lexical_signature(fields):
    raw=" ".join(fields.get(k,"") for k in ("CONTEXTO","OBJETIVO","OBSTACULO","RECOMPENSA"))
    return {x for x in TOKEN.findall(fold(raw)) if x not in STOP}
def skeleton(row):
    return "|".join(fold(row["fields"].get(k,"")) for k in ("TIPO","OBJETIVO","OBSTACULO","RECOMPENSA"))
def causal_structure(row):
    cp=row.get("causal_plan",{});n=row.get("narrative_plan",{});p=row.get("plan",{})
    actions=tuple(a.get("name","") for a in cp.get("actions",[]))
    kind=row.get("context_event_kind",(n.get("facts",{}) or {}).get("event_kind",""))
    route=tuple(cp.get("causal_route",()))
    return "|".join((row.get("context_id",""),p.get("intent",""),kind,"/".join(route or actions)))
def metrics(rows):
    completed=[r for r in rows if r.get("text")]
    texts=[fold(r["text"]) for r in completed]
    signatures=[lexical_signature(r["fields"]) for r in completed]
    similar_pairs=0
    for i,left in enumerate(signatures):
        for j in range(i+1,len(signatures)):
            right=signatures[j]
            if texts[i]==texts[j] or not left or not right:continue
            denom=len(left|right)
            if denom and len(left&right)/denom>=.80:similar_pairs+=1
    fields={k:[fold(r["fields"].get(k,"")) for r in completed] for k in ("TITULO","OBJETIVO","OBSTACULO")}
    uniq_text=list(dict.fromkeys(texts))
    con=[causal_structure(r) for r in completed]
    consecutive=0
    for i in range(1,len(rows)):
        if rows[i].get("context_id")==rows[i-1].get("context_id") and rows[i].get("text") and fold(rows[i]["text"])==fold(rows[i-1].get("text","")):consecutive+=1
    return {"requests":len(rows),"completed":len(completed),"valid":sum(bool(r.get("valid")) for r in rows),"distinct_texts":len(set(texts)),"distinct_text_rate":len(set(texts))/max(1,len(rows)),"exact_text_repetitions":len(completed)-len(set(texts)),"consecutive_exact_repetitions":consecutive,"distinct_titles":len(set(fields["TITULO"])),"distinct_objectives":len(set(fields["OBJETIVO"])),"distinct_obstacles":len(set(fields["OBSTACULO"])),"distinct_narrative_skeletons":len(set(skeleton(r) for r in completed)),"distinct_causal_structures":len(set(con)),"near_semantic_pairs_jaccard_ge_0_80":similar_pairs,"context_adherent":sum(bool(r.get("context_adherent")) for r in rows),"causal_valid":sum(bool(r.get("causal_valid")) for r in rows),"semantic_valid":sum(bool(r.get("semantic_valid")) for r in rows),"combinatorial_valid":sum(bool(r.get("combinatorial_valid")) for r in rows),"mean_latency_seconds":sum(r.get("latency_seconds",0) for r in rows)/max(1,len(rows)),"exhausted_batch_slots":sum(r.get("deduplication",{}).get("status")=="space_exhausted" for r in rows)}

def enrich(result,theme,context,latency,version):
    fields=result.get("fields",{});text=result.get("text","");n=result.get("narrative_plan",{})
    result.update({"version":version,"theme":theme,"context_id":context["id"],"context_event_kind":context["event_kind"],"text":text,"valid":bool(result.get("validation",{}).get("valid") and result.get("causal_validation",{}).get("valid") and result.get("semantic_validation",{}).get("valid") and (result.get("combinatorial_validation") is None or result["combinatorial_validation"].get("valid"))),"context_adherent":fold(context["event"]) in fold(fields.get("CONTEXTO","")),"causal_valid":bool(result.get("causal_validation",{}).get("valid")),"semantic_valid":bool(result.get("semantic_validation",{}).get("valid")),"combinatorial_valid":None if result.get("combinatorial_validation") is None else bool(result["combinatorial_validation"].get("valid")),"candidate_frame_used":bool(n.get("frame_id") and str(n["frame_id"]).startswith("aurora_")),"latency_seconds":latency})
    return result

def write_rows(name,rows):
    (OUT/f"{name}.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows),encoding="utf-8")

def main():
    from backend.hybrid.generator import MissionRequest,QuestForgeHybrid
    from backend.hybrid.neural_model import load_planner
    from backend.hybrid.predefined_contexts import CONTEXTS_BY_THEME,CONTEXT_BY_ID
    from backend.hybrid.world_knowledge import load_knowledge
    OUT.mkdir(parents=True,exist_ok=True)
    official=load_knowledge(ROOT/"backend/hybrid/world_knowledge.json")
    planner=load_planner(CHECKPOINT)
    engines={"official":QuestForgeHybrid(planner,knowledge=official,composition_mode="official"),"combinatorial":QuestForgeHybrid(planner,knowledge=official,composition_mode="combinatorial")}
    independent={k:[] for k in engines};start_all=time.perf_counter()
    for theme,contexts in CONTEXTS_BY_THEME.items():
        for context in contexts:
            for seed in SEEDS:
                for version,engine in engines.items():
                    t=time.perf_counter()
                    try:
                        result=engine.generate_one(MissionRequest(theme,TYPE,DIFFICULTY,seed=seed,context_id=context["id"]))
                        independent[version].append(enrich(result,theme,context,time.perf_counter()-t,version))
                    except Exception as exc:
                        independent[version].append({"version":version,"theme":theme,"context_id":context["id"],"seed":seed,"text":"","fields":{},"plan":{},"causal_plan":{},"narrative_plan":{},"valid":False,"context_adherent":False,"causal_valid":False,"semantic_valid":False,"combinatorial_valid":False,"latency_seconds":time.perf_counter()-t,"error":f"{type(exc).__name__}: {exc}"})
            print(f"Pareados {context['id']}: {len(independent['official'])}",flush=True)
    primary={version:metrics(rows) for version,rows in independent.items()}
    (OUT/"independent_official_640.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in independent["official"]),encoding="utf-8")
    (OUT/"independent_combinatorial_640.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in independent["combinatorial"]),encoding="utf-8")
    improve=(primary["combinatorial"]["distinct_texts"]>primary["official"]["distinct_texts"] and primary["combinatorial"]["distinct_narrative_skeletons"]>primary["official"]["distinct_narrative_skeletons"])
    all_rows={"official":independent["official"],"combinatorial":independent["combinatorial"]}
    aurora_evaluated=False
    if improve:
        candidate=json.loads((ROOT/"dataset/processed/aurora_roleplay_ptbr/candidate_runtime_knowledge.json").read_text(encoding="utf-8"))
        engine=QuestForgeHybrid(planner,knowledge=candidate,composition_mode="combinatorial")
        rows=[]
        for theme,contexts in CONTEXTS_BY_THEME.items():
            for context in contexts:
                for seed in SEEDS:
                    t=time.perf_counter()
                    try:
                        result=engine.generate_one(MissionRequest(theme,TYPE,DIFFICULTY,seed=seed,context_id=context["id"]))
                        rows.append(enrich(result,theme,context,time.perf_counter()-t,"combinatorial_aurora"))
                    except Exception as exc:
                        rows.append({"version":"combinatorial_aurora","theme":theme,"context_id":context["id"],"seed":seed,"text":"","fields":{},"plan":{},"causal_plan":{},"narrative_plan":{},"valid":False,"context_adherent":False,"causal_valid":False,"semantic_valid":False,"combinatorial_valid":False,"latency_seconds":time.perf_counter()-t,"error":f"{type(exc).__name__}: {exc}"})
                print(f"Aurora pareado {context['id']}",flush=True)
        all_rows["combinatorial_aurora"]=rows;aurora_evaluated=True
        write_rows("independent_combinatorial_aurora_640",rows)
    # Supplementary batch run measures the finite duplicate-recovery mechanism.
    batch_rows={}
    for version,engine in engines.items():
        rows=[]
        for theme,contexts in CONTEXTS_BY_THEME.items():
            for context in contexts:
                request=MissionRequest(theme,TYPE,DIFFICULTY,seed=0,context_id=context["id"])
                t=time.perf_counter()
                try:
                    results=engine.generate(request,count=20); per=(time.perf_counter()-t)/20
                    for result in results:
                        seed=result["seed"]
                        rows.append(enrich(result,theme,context,per,version+"_batch"))
                except Exception as exc:
                    rows.append({"version":version+"_batch","theme":theme,"context_id":context["id"],"seed":0,"text":"","fields":{},"plan":{},"causal_plan":{},"narrative_plan":{},"valid":False,"context_adherent":False,"causal_valid":False,"semantic_valid":False,"combinatorial_valid":False,"latency_seconds":time.perf_counter()-t,"error":f"{type(exc).__name__}: {exc}"})
            print(f"Lote {version}/{theme}: {len(rows)}",flush=True)
        batch_rows[version]=rows;write_rows(f"batch_{version}_640",rows)
    # Aggregate every independent request by theme/context and preserve examples.
    versions={}
    for version,rows in all_rows.items():
        versions[version]={"global":metrics(rows),"by_theme":{},"by_context":{}}
        for theme in THEMES: versions[version]["by_theme"][theme]=metrics([r for r in rows if r["theme"]==theme])
        for context_id in CONTEXT_BY_ID: versions[version]["by_context"][context_id]=metrics([r for r in rows if r["context_id"]==context_id])
    batch_summary={name:metrics(rows) for name,rows in batch_rows.items()}
    space={}
    frame_data=json.loads((ROOT/"backend/hybrid/world_knowledge.json").read_text(encoding="utf-8"))
    from backend.hybrid.semantic_planner import _context_frame_candidates
    from backend.hybrid.neural_model import allowed_intents_for_type
    intents=allowed_intents_for_type(TYPE)
    domain_by_id={d["id"]:d for d in frame_data["domains"]}
    domain_ids={"Fantasia":"quest_fantasy","Medieval":"quest_medieval","Ficção científica":"quest_science_fiction","Futurista":"quest_futurist"}
    for theme,contexts in CONTEXTS_BY_THEME.items():
        domain=domain_by_id[domain_ids[theme]]
        for context in contexts:
            frame_count=len(_context_frame_candidates(context,domain["story_frames"]))
            space[context["id"]]={"compatible_official_frames":frame_count,"allowed_intents":len(intents),"official_upper_bound_frames_intents_titles":frame_count*len(intents)*4,"combinatorial_upper_bound":frame_count*len(intents)*3*3*3*3*6,"sampled_official_distinct_texts_20":versions["official"]["by_context"][context["id"]]["distinct_texts"],"sampled_combinatorial_distinct_texts_20":versions["combinatorial"]["by_context"][context["id"]]["distinct_texts"],"sampled_official_causal_structures_20":versions["official"]["by_context"][context["id"]]["distinct_causal_structures"],"sampled_combinatorial_causal_structures_20":versions["combinatorial"]["by_context"][context["id"]]["distinct_causal_structures"]}
    sample_pairs=[]
    chosen=("floresta-criaturas","ruinas-magicas","castelo-cercado","planeta-desconhecido","contato-alienigena","anomalia-cosmica","megacorporacao-corrupta","tecnologia-roubada")
    for cid in chosen:
        pair={v:next(r for r in rows if r["context_id"]==cid and r.get("seed")==7) for v,rows in all_rows.items()}
        sample_pairs.append({"context_id":cid,"seed":7,"official":pair["official"]["text"],"combinatorial":pair["combinatorial"]["text"],"aurora":pair.get("combinatorial_aurora",{}).get("text"),"valid":{v:pair[v]["valid"] for v in pair}})
    summary={"protocol":{"requests_per_version":640,"paired":True,"themes":list(THEMES),"contexts":32,"seeds":list(SEEDS),"type":TYPE,"difficulty":DIFFICULTY,"checkpoint_sha256":hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest(),"same_parameters_and_seeds":True,"aurora_run_condition":"executed only because the official-knowledge combinatorial run increased both distinct texts and narrative skeletons"},"versions":versions,"batch_dedup_supplement":{"protocol":"20 ordered requests/context with seeds 0-19 through generate(); retries retain each request's seed and are limited to four attempts","versions":batch_summary},"space_by_context":space,"semantic_similarity_method":"pairwise Jaccard over normalized content-word sets from CONTEXTO/OBJETIVO/OBSTACULO/RECOMPENSA; threshold .80; heuristic only","causal_structure_method":"distinct intent + event-kind + causal action route signature; also reports full causal action graph signature as same structure proxy","contradictions":"validator and curated examples are proxies; broad automatic contradiction detection is not claimed","elapsed_seconds":time.perf_counter()-start_all,"samples_unedited":sample_pairs,"aurora_evaluated":aurora_evaluated}
    (OUT/"evaluation_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({v:m["global"] for v,m in versions.items()},ensure_ascii=False,indent=2));print("BATCH",json.dumps(batch_summary,ensure_ascii=False));print("SPACE_SAMPLE",json.dumps(list(space.items())[:3],ensure_ascii=False))
if __name__=="__main__":main()
