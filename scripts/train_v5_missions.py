"""Supervised V5 mission fine-tuning with target-only loss and a hard wall-clock budget."""
from __future__ import annotations
import hashlib, json, math, random, signal, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
import torch
import torch.nn.functional as F
from backend.experiment_tracking import MLflowRun
from backend.training.v5_tokenizer import V5ByteBPETokenizer
from backend.v5_mission_runtime import generate_raw, parse_and_validate, prompt_for
from scripts.v5_checkpoint import load, save

BUDGET_SECONDS=15*60
STOP_REQUESTED=False
def stop_training(_sig,_frame):
    global STOP_REQUESTED
    STOP_REQUESTED=True

def read_rows():
    return [json.loads(line) for line in (ROOT/'dataset/gold/processed/stage3_missions.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]

def encode_examples(rows, tokenizer):
    output=[]
    for row in rows:
        prompt=tokenizer.encode(row['context_in'])
        target=tokenizer.encode(row['target']+'\n[EOS]')
        if not prompt or not target or len(prompt)+len(target)>512:
            raise ValueError(f"mission sequence exceeds the frozen 512-token context: {row['example_id']}")
        seq=prompt+target
        x=torch.tensor(seq[:-1],dtype=torch.long)
        y=torch.tensor(seq[1:],dtype=torch.long)
        y[:max(0,len(prompt)-1)]=-100
        output.append({'row':row,'x':x,'y':y,'prompt_ids':prompt,'target_tokens':len(target),
                       'characters':len(row['target'])})
    return output

def batch(examples, device, pad_id):
    size=max(len(x['x']) for x in examples)
    xs=torch.full((len(examples),size),pad_id,dtype=torch.long)
    ys=torch.full((len(examples),size),-100,dtype=torch.long)
    mask=torch.zeros((len(examples),size),dtype=torch.bool)
    for i,item in enumerate(examples):
        n=len(item['x']);xs[i,:n]=item['x'];ys[i,:n]=item['y'];mask[i,:n]=True
    return xs.to(device),ys.to(device),mask.to(device)

def evaluate_loss(model, examples, device, pad_id, batch_size=2):
    model.eval();total_loss=0.0;total_tokens=0
    with torch.inference_mode():
        for begin in range(0,len(examples),batch_size):
            items=examples[begin:begin+batch_size];x,y,mask=batch(items,device,pad_id)
            logits,_=model(x,attention_mask=mask)
            total_loss+=float(F.cross_entropy(logits.reshape(-1,model.vocab_size),y.reshape(-1),ignore_index=-100,reduction='sum').item())
            total_tokens+=int(y.ne(-100).sum().item())
    model.train()
    return {'loss':total_loss/max(1,total_tokens),'supervised_tokens':total_tokens,
            'perplexity':math.exp(min(total_loss/max(1,total_tokens),20))}

def generate_validation(model, tokenizer, examples, device, *, seed_base=56001, limit=3):
    model.eval();rows=[];accepted=0;latencies=[]
    selected=examples[:limit]
    for i,item in enumerate(selected):
        r=item['row'];began=time.perf_counter()
        prompt=prompt_for(r['theme'],r['mission_type'],r['difficulty'],r['context_in'].split('[CONTEXTO_IN]',1)[-1].strip())
        raw,n=generate_raw(model,tokenizer,prompt,seed=seed_base+i,max_new_tokens=192)
        check=parse_and_validate(raw,r['theme'],r['mission_type'],r['difficulty'])
        latency=time.perf_counter()-began;latencies.append(latency);accepted+=int(check['accepted'])
        rows.append({'example_id':r['example_id'],'seed':seed_base+i,'raw':raw,'accepted':check['accepted'],
                     'errors':check['errors'],'lexical_anchor_diagnostics':check['lexical_anchor_diagnostics'],
                     'generated_tokens':n,'latency_seconds':latency})
    model.train()
    return {'generations':len(rows),'schema_and_heuristic_accepts':accepted,
            'acceptance_rate':accepted/max(1,len(rows)),
            'mean_latency_seconds':sum(latencies)/max(1,len(latencies)),'samples':rows}

def main():
    global STOP_REQUESTED
    if not torch.cuda.is_available(): raise RuntimeError('GTX 1650/CUDA is required for V5.6 supervised training')
    device=torch.device('cuda');seed=560601;torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    tokenizer=V5ByteBPETokenizer.load(ROOT/'artifacts/v5/tokenizer/tokenizer.json')
    rows=read_rows();train_rows=[r for r in rows if r['split']=='train'];val_rows=[r for r in rows if r['split']=='validation']
    test_count=sum(r['split']=='test' for r in rows)
    if (len(train_rows),len(val_rows),test_count)!=(107,11,14): raise RuntimeError('V5.6 split counts changed; refusing to train.')
    train=encode_examples(train_rows,tokenizer);val=encode_examples(val_rows,tokenizer)
    candidates=[('carolina_final',ROOT/'artifacts/v5/pretraining/checkpoint_latest.pt'),
        ('worldpt_intermediate',ROOT/'artifacts/v5/narrative_specialization/checkpoint_best.pt'),
        ('worldpt_final',ROOT/'artifacts/v5/narrative_specialization/checkpoint_latest.pt')]
    comparison=[];val_tokens=sum(x['target_tokens'] for x in val);val_chars=sum(x['characters'] for x in val)
    for name,path in candidates:
        model,tok,_,payload=load(path,map_location=device,restore_optimizer=False)
        if tok.to_state()!=tokenizer.to_state(): raise RuntimeError(f'tokenizer mismatch for {name}')
        metrics=evaluate_loss(model,val,device,tokenizer.special_ids['[PAD]'])
        metrics.update({'name':name,'checkpoint':str(path.relative_to(ROOT)),
            'checkpoint_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'step':payload['step'],
            'bpc':metrics['loss']*metrics['supervised_tokens']/max(1,val_chars)/math.log(2)})
        generations=generate_validation(model,tokenizer,val,device,seed_base=56100)
        metrics['validation_generation_accepts']=generations['schema_and_heuristic_accepts']
        metrics['validation_generation_rate']=generations['acceptance_rate']
        metrics['validation_mean_generation_latency']=generations['mean_latency_seconds']
        metrics['raw_validation_generations']=generations['samples']
        comparison.append(metrics);del model;torch.cuda.empty_cache()
    comparison.sort(key=lambda x:(-x['validation_generation_rate'],x['loss']))
    selected=next(x for x in comparison if x['name']==min(comparison,key=lambda x:(-x['validation_generation_rate'],x['loss']))['name'])
    source_path=ROOT/selected['checkpoint']
    model,tokenizer,_,source_payload=load(source_path,map_location=device,restore_optimizer=False)
    decay=[p for p in model.parameters() if p.requires_grad and p.ndim>=2]
    no_decay=[p for p in model.parameters() if p.requires_grad and p.ndim<2]
    optimizer=torch.optim.AdamW([{'params':decay,'weight_decay':0.1},{'params':no_decay,'weight_decay':0.0}],
                                lr=1e-4,betas=(0.9,0.95))
    out=ROOT/'artifacts/v5/mission_finetuning';out.mkdir(parents=True,exist_ok=True)
    latest=out/'checkpoint_latest.pt';best=out/'checkpoint_best.pt'
    config={'stage':'v5.6_mission_supervised_finetuning','learning_rate':1e-4,'optimizer':'AdamW',
        'precision':'FP32','dropout':0.1,'gradient_clip':1.0,'tokenizer':'frozen_8192',
        'maximum_budget_seconds':BUDGET_SECONDS,'epochs_cap':5,'early_stopping_patience':2,
        'train_examples':len(train),'validation_examples':len(val),'test_examples':test_count,
        'loss_mask':'response tokens only; conditioning prompt masked','seed':seed}
    metadata={**config,'source_checkpoint':selected['checkpoint'],'source_checkpoint_sha256':selected['checkpoint_sha256'],
        'source_step':source_payload['step'],'tokenizer_sha256':hashlib.sha256((ROOT/'artifacts/v5/tokenizer/tokenizer.json').read_bytes()).hexdigest(),
        'dataset_sha256':json.loads((ROOT/'reports/v56_dataset2_audit.json').read_text(encoding='utf-8'))['source_sha256'],
        'gpu':torch.cuda.get_device_name(0),'torch_version':str(torch.__version__)}
    run=MLflowRun('QuestForgeAI_V5','v5.6_supervised_mission_finetuning',enabled=True,
        tags={'version':'V5','stage':'mission_finetuning','authorization':'user_declared_academic_permission','test_used_for_selection':'false'})
    run.start(metadata);run.log_dict({'results':comparison,'selection_rule':'highest validation neural schema/heuristic acceptance, then lowest target-only validation loss; test not accessed'},'checkpoint_comparison.json')
    signal.signal(signal.SIGINT,stop_training)
    if hasattr(signal,'SIGBREAK'): signal.signal(signal.SIGBREAK,stop_training)
    history=[];best_loss=float('inf');best_accept=-1.0;step=0;best_epoch=0;stale=0;began=time.perf_counter();token_total=0
    baseline=evaluate_loss(model,val,device,tokenizer.special_ids['[PAD]']);baseline_gen=generate_validation(model,tokenizer,val,device,seed_base=56200)
    baseline_record={'epoch':0,'step':0,**baseline,'generation_acceptance':baseline_gen['acceptance_rate']}
    history.append(baseline_record);run.log_metrics({k:v for k,v in baseline_record.items() if isinstance(v,(int,float))},step=0)
    run.log_dict({'samples':baseline_gen['samples']},'validation/baseline_generations.json')
    save(best,model,optimizer,step=0,config=config,tokenizer=tokenizer,history=history,elapsed_seconds=0)
    best_loss=baseline['loss'];best_accept=baseline_gen['acceptance_rate']
    rng=random.Random(seed);torch.cuda.reset_peak_memory_stats(device)
    try:
        for epoch in range(1,6):
            if time.perf_counter()-began>=BUDGET_SECONDS or STOP_REQUESTED: break
            order=list(range(len(train)));rng.shuffle(order);model.train();epoch_losses=[]
            optimizer.zero_grad(set_to_none=True)
            for start in range(0,len(order),4):
                if time.perf_counter()-began>=BUDGET_SECONDS or STOP_REQUESTED: break
                indices=order[start:start+4]
                mini=[train[idx] for idx in indices]
                x,y,mask=batch(mini,device,tokenizer.special_ids['[PAD]'])
                _,loss=model(x,targets=y,attention_mask=mask)
                if not torch.isfinite(loss): raise RuntimeError('non_finite_training_loss')
                loss.backward();epoch_losses.append(float(loss.detach().item()))
                grad_norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
                if not torch.isfinite(grad_norm): raise RuntimeError('non_finite_gradient_norm')
                optimizer.step();optimizer.zero_grad(set_to_none=True);step+=1
                token_total+=sum(train[idx]['target_tokens'] for idx in indices)
            if STOP_REQUESTED or time.perf_counter()-began>=BUDGET_SECONDS: break
            val_metrics=evaluate_loss(model,val,device,tokenizer.special_ids['[PAD]'])
            gen_metrics=generate_validation(model,tokenizer,val,device,seed_base=56200)
            elapsed=time.perf_counter()-began
            record={'epoch':epoch,'step':step,'train_loss':sum(epoch_losses)/max(1,len(epoch_losses)),
                **val_metrics,'bpc':val_metrics['loss']*val_metrics['supervised_tokens']/max(1,val_chars)/math.log(2),
                'generation_acceptance':gen_metrics['acceptance_rate'],'generation_valid_count':gen_metrics['schema_and_heuristic_accepts'],
                'generation_latency_seconds':gen_metrics['mean_latency_seconds'],'elapsed_seconds':elapsed,
                'tokens_processed':token_total,'gpu_peak_mib':torch.cuda.max_memory_allocated()/1024**2}
            history.append(record);run.log_metrics({k:v for k,v in record.items() if isinstance(v,(int,float))},step=step)
            run.log_dict({'samples':gen_metrics['samples']},f'validation/epoch_{epoch}_generations.json')
            save(latest,model,optimizer,step=step,config=config,tokenizer=tokenizer,history=history,elapsed_seconds=elapsed)
            improved=(gen_metrics['acceptance_rate']>best_accept or (gen_metrics['acceptance_rate']==best_accept and val_metrics['loss']<best_loss))
            if improved:
                best_accept=gen_metrics['acceptance_rate'];best_loss=val_metrics['loss'];best_epoch=epoch;stale=0
                save(best,model,optimizer,step=step,config=config,tokenizer=tokenizer,history=history,elapsed_seconds=elapsed)
            else: stale+=1
            print(json.dumps(record),flush=True)
            if stale>=2: break
    finally:
        elapsed=time.perf_counter()-began
        save(latest,model,optimizer,step=step,config=config,tokenizer=tokenizer,history=history,elapsed_seconds=elapsed)
        if not best.is_file(): save(best,model,optimizer,step=step,config=config,tokenizer=tokenizer,history=history,elapsed_seconds=elapsed)
        report={'metadata':metadata,'selected_start_checkpoint':selected['name'],'checkpoint_comparison':comparison,
            'baseline_validation':baseline_record,'final':{'step':step,'elapsed_seconds':elapsed,'within_900_seconds':elapsed<=BUDGET_SECONDS,
                'tokens_processed':token_total,'best_epoch':best_epoch,'best_validation_loss':best_loss,
                'best_validation_generation_acceptance':best_accept,'early_stop_signal':STOP_REQUESTED,
                'gpu_peak_mib':torch.cuda.max_memory_allocated()/1024**2},'history':history,
            'test_used_for_selection':False,'human_reference':False,'fallbacks':0}
        (out/'training_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        run.log_dict(report,'training_report.json');run.log_artifact(best,'checkpoints');run.log_artifact(latest,'checkpoints')
        run.end('FINISHED' if elapsed<=BUDGET_SECONDS else 'FAILED')
        print(json.dumps(report['final'],ensure_ascii=False),flush=True)

if __name__=='__main__':main()
