"""Evaluate a phase-32 candidate on authored validation only (never reserved test)."""
from __future__ import annotations
import argparse, hashlib, json, sys, time
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from backend.model.architecture_presets import V4_A
from backend.neural_generate import generate_plan_mission
from backend.training.byte_bpe import ByteBPETokenizer
from experiments.etapa31_finetune import TOKENIZER_PATH

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--checkpoint',type=Path,required=True);ap.add_argument('--n',type=int,default=20);ap.add_argument('--seed-base',type=int,default=850000);ap.add_argument('--device',default='cuda');ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
 checkpoint=a.checkpoint if a.checkpoint.is_absolute() else ROOT/a.checkpoint
 output=a.output if a.output.is_absolute() else ROOT/a.output
 device=torch.device(a.device);tok=ByteBPETokenizer.from_state(json.loads(TOKENIZER_PATH.read_text(encoding='utf-8')))
 state=torch.load(checkpoint,map_location='cpu',weights_only=True);model=V4_A.build().to(device);model.load_state_dict(state['model_state_dict'],strict=True);model.eval()
 rows=[json.loads(s) for s in (ROOT/'artifacts/etapa32/plan_pairs_2026-11-30/validation.jsonl').read_text(encoding='utf-8').splitlines() if s]
 rows=[r for r in rows if r['source']=='autoral'][:a.n]
 records=[];start=time.perf_counter()
 for i,r in enumerate(rows):
  req={'theme':r['theme'],'mission_type':r['mission_type'],'difficulty':r['difficulty']};item={'source_record':r['source_record'],'family':r['family'],'seed':a.seed_base+i,'request':req}
  for mode in ('integral','fieldwise'):
   with torch.inference_mode(): item[mode]=generate_plan_mission(model,tok,r['prompt'],req,seed=a.seed_base+i,mode=mode,temperature=.7,top_k=40,top_p=.9,repetition=1.08,max_new_tokens=256)
  records.append(item)
 textsets={m:len({json.dumps(r[m]['fields'],sort_keys=True,ensure_ascii=False) for r in records}) for m in ('integral','fieldwise')}
 summary={'n':len(records),'checkpoint':str(checkpoint.relative_to(ROOT)) if ROOT in checkpoint.parents else str(checkpoint),'checkpoint_sha256':sha(checkpoint),'validation_source':'authored 50-row validation split; 20 examples; reserved authored test never opened','seed_base':a.seed_base,'decode':{'temperature':.7,'top_k':40,'top_p':.9,'repetition':1.08},'schema_quality_acceptance':{m:sum(r[m]['accepted'] for r in records) for m in ('integral','fieldwise')},'distinct_field_sets':textsets,'elapsed_seconds':time.perf_counter()-start,'records':records}
 output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
 report=ROOT/'reports/04_authored_polish.json';report.write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps({k:v for k,v in summary.items() if k!='records'},ensure_ascii=True))
if __name__=='__main__':main()
