"""Full WorldPT validation for the isolated V5 narrative-specialization checkpoints."""
from __future__ import annotations
import hashlib,json,math,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import torch,torch.nn.functional as F
from backend.experiment_tracking import MLflowRun
from backend.training.v5_tokenizer import V5ByteBPETokenizer
from scripts.train_v5 import read_u32
from scripts.v5_checkpoint import load

def evaluate(model,tokens,block=256,batch_size=4):
    total=len(tokens)-1;seen=0;loss_sum=0.0;windows=[];device=next(model.parameters()).device
    for start in range(0,total,block):
        n=min(block,total-start);x=torch.zeros(block,dtype=torch.long);y=torch.full((block,),-100,dtype=torch.long);m=torch.zeros(block,dtype=torch.bool)
        x[:n]=tokens[start:start+n];y[:n]=tokens[start+1:start+n+1];m[:n]=True;windows.append((x,y,m))
    model.eval()
    with torch.inference_mode():
        for i in range(0,len(windows),batch_size):
            batch=windows[i:i+batch_size];x=torch.stack([a[0] for a in batch]).to(device);y=torch.stack([a[1] for a in batch]).to(device);m=torch.stack([a[2] for a in batch]).to(device)
            logits,_=model(x,attention_mask=m);loss_sum+=float(F.cross_entropy(logits.reshape(-1,model.vocab_size),y.reshape(-1),ignore_index=-100,reduction='sum').item());seen+=int(y.ne(-100).sum().item())
    if seen!=total:raise RuntimeError(f'Validation coverage mismatch {seen}!={total}')
    loss=loss_sum/seen;return {'loss':loss,'tokens':seen,'windows':len(windows),'perplexity':math.exp(min(loss,20))}

def main():
    if not torch.cuda.is_available():raise RuntimeError('CUDA is required for full narrative validation')
    device=torch.device('cuda');tokens=read_u32(ROOT/'artifacts/v5/narrative_data/worldpt_validation.i32')
    out=ROOT/'artifacts/v5/narrative_evaluation';out.mkdir(parents=True,exist_ok=True);tok=None;rows=[]
    for name in ('best','latest'):
        path=ROOT/f'artifacts/v5/narrative_specialization/checkpoint_{name}.pt';model,tok,_,payload=load(path,map_location=device)
        begin=time.perf_counter();metrics=evaluate(model,tokens);metrics.update({'checkpoint':name,'step':payload['step'],'evaluation_seconds':time.perf_counter()-begin,'checkpoint_sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
        prompt=torch.tensor([[tok.special_ids['[BOS]'],tok.special_ids['[TITULO]']]],device=device)
        with torch.inference_mode():raw=tok.decode(model.generate(prompt,128,generator=torch.Generator(device=device).manual_seed(314159))[0,2:].tolist())
        target=out/f'raw_generation_{name}.txt';target.write_text(raw,encoding='utf-8');metrics['raw_generation_file']=target.name;rows.append(metrics)
        print(json.dumps({**metrics,'raw_generation':raw[:500]},ensure_ascii=True),flush=True);del model;torch.cuda.empty_cache()
    report={'evaluation':'full sequential WorldPT validation split; test world not accessed','records':203,'tokens':len(tokens)-1,'results':rows}
    (out/'evaluation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    run=MLflowRun('QuestForgeAI_V5','v5_stage2_full_validation',enabled=True,tags={'version':'V5','stage':'full_validation','partition':'WorldPT_validation_only'})
    run.start({'gpu':torch.cuda.get_device_name(),'torch_version':str(torch.__version__),'test_split_used':False})
    for r in rows:run.log_metrics({f"{r['checkpoint']}_{k}":v for k,v in r.items() if isinstance(v,(int,float)) and not isinstance(v,bool)},step=int(r['step']))
    run.log_dict(report,'full_validation.json')
    for r in rows:run.log_text((out/r['raw_generation_file']).read_text(encoding='utf-8'),f"generations/{r['raw_generation_file']}")
    run.end();print(json.dumps(report,ensure_ascii=True,indent=2),flush=True)
if __name__=='__main__':main()
