"""Teacher-forced validation of CONTEXTO target NLL under A/B/C prompts only."""
from __future__ import annotations
import hashlib, json, re, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
import torch
import torch.nn.functional as F
from backend.training.v5_tokenizer import V5ByteBPETokenizer
from backend.v5_mission_runtime import prompt_for
from backend.hybrid.predefined_contexts import CONTEXTS_BY_THEME
from scripts.v5_checkpoint import load
from backend.experiment_tracking import MLflowRun

DATA=ROOT/"dataset/gold/combinatorial/supervised_pairs.jsonl"
GEN=ROOT/"reports/v58_decoder_fix_generations_64.jsonl"
OUT=ROOT/"reports/v58_decoder_fix_context_sensitivity.json"
CKPTS={"Run02_epoch01":ROOT/"artifacts/v5/mission_distillation/v58_distillation_lr1e4_run02/checkpoint_best.pt",
       "Run03_epoch08":ROOT/"artifacts/v5/mission_distillation/v58_distillation_lr3e4_run03/checkpoint_best.pt"}

def rows_val():
    result=[]
    with DATA.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip() or re.search(r'"split"\s*:\s*"test"',line): continue
            row=json.loads(line)
            if row.get("split")=="validation": result.append(row)
    if len(result)!=525: raise RuntimeError(f"expected 525 validation rows, got {len(result)}")
    return result
def ctx(row): return row["context_in"].split("[CONTEXTO_IN]",1)[-1].strip()
def nll_for_context(model,tk,row,condition,context):
    prompt=prompt_for(row["theme"],row["mission_type"],row["difficulty"],context)
    target=row["target"]
    begin=target.index("[CONTEXTO]")+len("[CONTEXTO] ")
    end=target.index("\n[OBJETIVO]",begin)
    context_ids_start=len(tk.encode(target[:begin])); context_ids_end=len(tk.encode(target[:end]))
    pids=tk.encode(prompt); tids=tk.encode(target+"\n[EOS]")
    full=pids+tids
    if len(full)>model.block_size: return {"condition":condition,"skipped_context_window":True}
    x=torch.tensor([full[:-1]],dtype=torch.long,device=next(model.parameters()).device)
    with torch.inference_mode(): logits,_=model(x)
    positions=torch.arange(len(pids)+context_ids_start-1,len(pids)+context_ids_end-1,device=x.device)
    truth=torch.tensor(tids[context_ids_start:context_ids_end],dtype=torch.long,device=x.device)
    losses=F.cross_entropy(logits[0,positions].float(),truth,reduction="none")
    return {"condition":condition,"mean_nll":float(losses.mean().item()),"target_tokens":len(truth),
            "bits_per_token":float(losses.mean().item()/__import__("math").log(2))}

def main():
    val=rows_val(); byid={r["example_id"]:r for r in val}
    gen=[json.loads(x) for x in GEN.read_text(encoding="utf-8").splitlines() if x.strip()]
    ids=[]
    for r in gen:
        if r["checkpoint"]=="Run03_epoch08" and r["mode"]=="free" and r["example_id"] not in ids: ids.append(r["example_id"])
    sample=[byid[i] for i in ids]
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    records=[]; started=time.perf_counter()
    for name,path in CKPTS.items():
        model,tk,_,_=load(path,map_location=device); model.eval()
        for row in sample:
            true=ctx(row)
            alternatives=[x for x in CONTEXTS_BY_THEME[row["theme"]] if x["id"]!=row["context_id"]]
            if not alternatives: raise RuntimeError(f"no alternate predefined context for {row['theme']} / {row['context_id']}")
            swapped=min(alternatives,key=lambda x:hashlib.sha256((row["example_id"]+x["id"]).encode()).hexdigest())
            variants=[("A_original",true),("B_swapped_same_theme",swapped["event"]),("C_omitted","")]
            for label,value in variants:
                result=nll_for_context(model,tk,row,label,value)
                records.append({"example_id":row["example_id"],"checkpoint":name,"swapped_context_id":swapped["id"],**result})
        del model
    summary={"validation_only":True,"test_rows_loaded":0,"n_examples":len(sample),"device":str(device),
      "target":"CONTEXTO field token NLL under teacher forcing; B uses a different predefined context for the same theme; not a generation-quality score",
      "results":{},"records":records,"elapsed_seconds":time.perf_counter()-started}
    for name in CKPTS:
        for condition in ("A_original","B_swapped_same_theme","C_omitted"):
            xs=[r for r in records if r["checkpoint"]==name and r["condition"]==condition and not r.get("skipped_context_window")]
            summary["results"][name+"/"+condition]={"n":len(xs),"mean_nll":sum(r["mean_nll"] for r in xs)/max(1,len(xs)),
                "mean_bits_per_token":sum(r["bits_per_token"] for r in xs)/max(1,len(xs)),
                "target_tokens":sum(r["target_tokens"] for r in xs)}
    OUT.write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    run=MLflowRun("QuestForgeAI V5.8 decoder correction","context_conditioning_64",enabled=True,
      tags={"phase":"Etapa 4.1","split":"validation_only","test_rows_loaded":"0"}).start({"examples":len(sample),"conditions":3,"checkpoints":2})
    try:
        for key,result in summary["results"].items(): run.log_metrics({key+".mean_nll":result["mean_nll"],key+".mean_bits_per_token":result["mean_bits_per_token"]})
        run.log_dict(summary,"context_sensitivity.json")
    finally: run.end()
    print(json.dumps(summary["results"],ensure_ascii=False,indent=2))
if __name__=="__main__": main()
