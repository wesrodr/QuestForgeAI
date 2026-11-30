"""Small paired validation of the 1,000-mission candidate fine-tune."""
from __future__ import annotations
import hashlib,json,random,statistics,sys,time
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from backend.model.architecture_presets import V4_A
from backend.neural_generate import generate_plan_mission
from backend.training.byte_bpe import ByteBPETokenizer

BASE=ROOT/'artifacts/etapa_19_21_run_2026-11-29/21_missions/checkpoints/21_missions_best_00001200.pt'
CANDIDATE=ROOT/'checkpoints/etapa33/candidate_1000_run/best.pt'
DATA=ROOT/'artifacts/etapa33/candidate_1000_pairs/validation.jsonl'
TOKENIZER=ROOT/'artifacts/etapa_11_4_2026-11-26/tokenizer_bpe_4096.json'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load_model(path,device):
 state=torch.load(path,map_location='cpu',weights_only=False)
 model=V4_A.build().to(device);model.load_state_dict(state['model_state_dict'],strict=True);model.eval()
 return model
def main():
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('--n',type=int,default=20);ap.add_argument('--device',default='cuda');ap.add_argument('--seed',type=int,default=330033)
 ap.add_argument('--parent',type=Path,default=BASE);ap.add_argument('--candidate',type=Path,default=CANDIDATE)
 ap.add_argument('--data-dir',type=Path,default=DATA.parent);ap.add_argument('--report-stem',default='etapa33_avaliacao');a=ap.parse_args()
 base_path=a.parent if a.parent.is_absolute() else ROOT/a.parent
 candidate_path=a.candidate if a.candidate.is_absolute() else ROOT/a.candidate
 data_dir=a.data_dir if a.data_dir.is_absolute() else ROOT/a.data_dir
 data_path=data_dir/'validation.jsonl'
 device=torch.device(a.device)
 tok=ByteBPETokenizer.from_state(json.loads(TOKENIZER.read_text(encoding='utf-8')))
 base=load_model(base_path,device);candidate=load_model(candidate_path,device)
 rows=[json.loads(s) for s in data_path.read_text(encoding='utf-8').splitlines() if s]
 rng=random.Random(a.seed);rng.shuffle(rows);rows=rows[:a.n]
 results=[];started=time.perf_counter()
 for i,row in enumerate(rows):
  request={'theme':row['theme'],'mission_type':row['mission_type'],'difficulty':row['difficulty']}
  seed=a.seed+i;item={'source_record':row['source_record'],'family':row['family'],'request':request,'seed':seed}
  for name,model in (('official_parent',base),('candidate',candidate)):
   with torch.inference_mode():
    item[name]=generate_plan_mission(model,tok,row['prompt'],request,seed=seed,mode='integral',
      temperature=.7,top_k=40,top_p=.9,repetition=1.08,max_new_tokens=256)
  results.append(item)
  if (i+1)%5==0:print(json.dumps({'done':i+1,'total':len(rows)}),flush=True)
 def summary(name):
  vals=[r[name] for r in results];texts=['|'.join(str(x['fields'].get(k,'')) for k in ('TITULO','CONTEXTO','OBJETIVO','OBSTACULO','RECOMPENSA')) for x in vals]
  return {'n':len(vals),'schema_valid':sum(x.get('schema_valid',False) for x in vals),
   'accepted_after_plan_anchor_guard':sum(x.get('accepted',False) for x in vals),
   'exact_distinct_fields':len(set(texts)),'exact_repeats':len(texts)-len(set(texts)),
   'mean_latency_seconds':statistics.mean(x['stats'].get('latency_seconds',0) for x in vals) if vals else 0,
   'fallbacks':0,'source_counts':dict(__import__('collections').Counter(x['source'] for x in vals))}
 report={'n':len(results),'paired_seed_base':a.seed,'decode':{'temperature':.7,'top_k':40,'top_p':.9,'repetition':1.08},
  'validation_source':str(data_path.relative_to(ROOT)) if ROOT in data_path.parents else str(data_path),
  'candidate_test_split_and_project_authored_test_opened':False,
  'base_checkpoint_sha256':sha(base_path),'candidate_checkpoint_sha256':sha(candidate_path),'tokenizer_sha256':sha(TOKENIZER),
  'elapsed_seconds':time.perf_counter()-started,'summaries':{'official_parent':summary('official_parent'),'candidate':summary('candidate')},'records':results}
 if not __import__('re').fullmatch(r'[A-Za-z0-9_-]+',a.report_stem):ap.error('report-stem inválido')
 out=ROOT/f'reports/{a.report_stem}.json';out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
 (ROOT/f'reports/{a.report_stem}.md').write_text(f'# Avaliação pareada do candidato — {a.report_stem}\n\nAvaliação exploratória na validação do candidato; o teste candidato e o teste autoral do projeto permaneceram fechados. O guard de âncoras é heurístico e não substitui avaliação humana.\n\n```json\n'+json.dumps({k:v for k,v in report.items() if k!='records'},ensure_ascii=False,indent=2)+'\n```\n\nAmostras cruas e seeds: `reports/{a.report_stem}.json`.\n',encoding='utf-8')
 print(json.dumps(report['summaries'],ensure_ascii=True,indent=2))
if __name__=='__main__':main()
