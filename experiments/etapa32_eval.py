"""Neural-vs-symbolic plan realization evaluation on synthetic held-out families."""
from __future__ import annotations

import hashlib
import json
import re
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from backend.api.settings import DEFAULT_CHECKPOINT
from backend.generation.validation import FIELD_TAGS
from backend.hybrid.generator import MissionRequest, QuestForgeHybrid
from backend.hybrid.neural_model import load_planner
from backend.model.architecture_presets import V4_A
from backend.neural_generate import generate_plan_mission
from backend.training.byte_bpe import ByteBPETokenizer
from experiments.etapa31_finetune import TOKENIZER_PATH

DATA=ROOT/'artifacts/etapa32/plan_pairs_2026-11-30'
NEURAL=ROOT/'checkpoints/etapa32/plan2mission_pilot_2026-11-30/best.pt'

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def norm(s): return ' '.join(re.findall(r'[\wÀ-ÿ]+',str(s).casefold()))

def main():
    import argparse
    ap=argparse.ArgumentParser(); ap.add_argument('--n',type=int,default=32); ap.add_argument('--device',default='cuda')
    ap.add_argument('--checkpoint',type=Path,default=NEURAL); ap.add_argument('--tag',default='pilot'); ap.add_argument('--stratified',action='store_true')
    args=ap.parse_args(); device=torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    tok=ByteBPETokenizer.from_state(json.loads(TOKENIZER_PATH.read_text(encoding='utf-8')))
    neural_checkpoint=args.checkpoint if args.checkpoint.is_absolute() else ROOT/args.checkpoint
    state=torch.load(neural_checkpoint,map_location='cpu',weights_only=True)
    model=V4_A.build().to(device); model.load_state_dict(state['model_state_dict'],strict=True); model.eval()
    planner=load_planner(DEFAULT_CHECKPOINT); planner.eval()
    official=QuestForgeHybrid(planner,composition_mode='official')
    combinatorial=QuestForgeHybrid(planner,composition_mode='combinatorial')
    all_rows=[json.loads(line) for line in (DATA/'test.jsonl').read_text(encoding='utf-8').splitlines() if line]
    if args.stratified:
        selected={}
        for row in all_rows:
            key=(row['context_id'],row['mission_type'],row['difficulty'])
            selected.setdefault(key,row)
        rows=list(selected.values())[:args.n]
    else: rows=all_rows[:args.n]
    records=[]; start=time.perf_counter()
    for i,row in enumerate(rows):
        request={'theme':row['theme'],'mission_type':row['mission_type'],'difficulty':row['difficulty']}
        seed=int(row['seed'])+7777000
        out={'index':i,'seed':seed,'context_id':row['context_id'],'request':request}
        for name,engine in (('official',official),('combinatorial',combinatorial)):
            try:
                with torch.inference_mode():
                    r=engine.generate_one(MissionRequest(**request,seed=seed,context_id=row['context_id']))
                out[name]={'text':r.get('text'),'valid':bool(r.get('validation',{}).get('valid')),
                    'causal_valid':bool(r.get('causal_validation',{}).get('valid')),
                    'semantic_valid':bool(r.get('semantic_validation',{}).get('valid')),
                    'plan':r.get('plan'),'causal_plan':r.get('causal_plan')}
            except Exception as exc: out[name]={'error':type(exc).__name__+': '+str(exc)}
        plan_prompt=row['prompt']
        for mode in ('integral','fieldwise'):
            with torch.inference_mode():
                r=generate_plan_mission(model,tok,plan_prompt,request,seed=seed,mode=mode,
                    temperature=.7,top_k=40,top_p=.9,repetition=1.08,max_new_tokens=256)
            out[mode]=r
        records.append(out)
        if (i+1)%4==0: print(json.dumps({'done':i+1,'n':len(rows)}),flush=True)
    def summary(mode):
        vals=[r[mode] for r in records]
        if mode in ('official','combinatorial'):
            texts=[norm(x.get('text','')) for x in vals if x.get('text')]
            return {'n':len(vals),'valid':sum(x.get('valid',False) for x in vals),
              'causal_valid':sum(x.get('causal_valid',False) for x in vals),
              'semantic_valid':sum(x.get('semantic_valid',False) for x in vals),
              'distinct_texts':len(set(texts)),'exact_repeats':len(texts)-len(set(texts)),
              'errors':sum('error' in x for x in vals)}
        texts=['|'.join(norm(x.get('fields',{}).get(k,'')) for k in FIELD_TAGS) for x in vals]
        return {'n':len(vals),'accepted':sum(x.get('accepted',False) for x in vals),
           'distinct_field_sets':len(set(texts)),'exact_repeats':len(texts)-len(set(texts)),
           'schema_or_quality_rejected':sum(not x.get('accepted',False) for x in vals),
           'latency_mean_seconds':statistics.mean(x.get('stats',{}).get('latency_seconds',0) for x in vals) if vals else 0,
           'generated_tokens_mean':statistics.mean(x.get('stats',{}).get('generated_tokens',0) for x in vals) if vals else 0,
           'raw_model_outputs':len(vals),'fallbacks':0}
    summaries={key:summary(key) for key in ('official','combinatorial','integral','fieldwise')}
    report={'n':len(records),'sampling':'first row per context × type × difficulty' if args.stratified else 'first N generated test rows','neural_checkpoint':str(neural_checkpoint.relative_to(ROOT)) if ROOT in neural_checkpoint.parents else str(neural_checkpoint),'neural_sha256':sha(neural_checkpoint),
       'tokenizer_sha256':sha(TOKENIZER_PATH),'test_source':'synthetic held-out context families; reserved authored 50 were not opened',
       'elapsed_seconds':time.perf_counter()-start,'summaries':summaries,'records':records}
    out=ROOT/'artifacts/etapa32/evaluation'; out.mkdir(parents=True,exist_ok=True)
    (out/f'evaluation_{args.tag}.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    (ROOT/f'reports/04_evaluation_{args.tag}.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    short={k:v for k,v in report.items() if k!='records'}
    (ROOT/f'reports/04_evaluation_{args.tag}.md').write_text('# Fase 4/5 — Avaliação em famílias sintéticas reservadas\n\nExemplos sintéticos de contexto reservado; teste autoral de 50 missões não aberto. Saídas neurais não usam fallback simbólico.\n\n```json\n'+json.dumps(short,ensure_ascii=False,indent=2)+'\n```\n\nAmostras integrais sem edição: ver `artifacts/etapa32/evaluation/evaluation_'+args.tag+'.json`.\n',encoding='utf-8')
    print(json.dumps(summaries,ensure_ascii=True,indent=2),flush=True)

if __name__=='__main__': main()
