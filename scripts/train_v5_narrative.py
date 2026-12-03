"""Short, isolated WorldPT narrative-domain continuation for MiniGPT V5."""
from __future__ import annotations
import hashlib, json, math, signal, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
import torch, yaml
from backend.experiment_tracking import MLflowRun
from backend.model.v5_minigpt import trainable_parameter_count
from backend.training.v5_tokenizer import V5ByteBPETokenizer
from scripts.train_v5 import get_lr, sample_batch, read_u32
from scripts.v5_checkpoint import load, save
STOP=False
def stop(_sig,_frame):
    global STOP
    STOP=True
    print('Safe stop requested; saving after current optimizer update.',flush=True)

def main():
    global STOP
    cfg=yaml.safe_load((ROOT/'configs/v5_narrative_specialization.yaml').read_text(encoding='utf-8'))
    minutes=float(cfg['time_budget_minutes']);device=torch.device('cuda')
    if not torch.cuda.is_available(): raise RuntimeError('CUDA is required for V5 narrative specialization')
    torch.manual_seed(int(cfg['seed']));torch.cuda.manual_seed_all(int(cfg['seed']))
    source_path=ROOT/'artifacts/v5/pretraining/checkpoint_latest.pt'
    model,tokenizer,_,source_payload=load(source_path,map_location=device,restore_optimizer=False)
    data_dir=ROOT/'artifacts/v5/narrative_data';train=read_u32(data_dir/'worldpt_train.i32');val=read_u32(data_dir/'worldpt_validation.i32')
    data_meta=json.loads((data_dir/'metadata.json').read_text(encoding='utf-8'))
    decay=[p for p in model.parameters() if p.requires_grad and p.ndim>=2]
    no_decay=[p for p in model.parameters() if p.requires_grad and p.ndim<2]
    optimizer=torch.optim.AdamW([{'params':decay,'weight_decay':cfg['weight_decay_2d']},
        {'params':no_decay,'weight_decay':cfg['weight_decay_other']}],lr=cfg['learning_rate'],betas=tuple(cfg['betas']))
    out=ROOT/'artifacts/v5/narrative_specialization';out.mkdir(parents=True,exist_ok=True)
    latest=out/'checkpoint_latest.pt';best=out/'checkpoint_best.pt'
    block=int(cfg['block_size']);micro=int(cfg['micro_batch_size']);accum=int(cfg['gradient_accumulation_steps']);eff=micro*block*accum
    began=time.perf_counter();history=[];best_val=float('inf');step=0;tokens_done=0;recent=[]
    metadata={'stage':cfg['stage'],'source_checkpoint_step':source_payload['step'],
        'source_checkpoint_sha256':hashlib.sha256(source_path.read_bytes()).hexdigest(),
        'tokenizer_sha256':data_meta['tokenizer_sha256'],'worldpt_source_sha256':data_meta['source_sha256'],
        'train_stream_sha256':data_meta['splits']['train']['sha256'],'train_records':data_meta['splits']['train']['records'],
        'train_tokens':data_meta['splits']['train']['tokens'],'verified_associations_only':True,'causal_relations_added':0,
        'learning_rate':cfg['learning_rate'],'seed':cfg['seed'],'effective_tokens_per_update':eff,
        'budget_minutes':minutes,'precision':cfg['precision'],'parameters':trainable_parameter_count(model),
        'gpu':torch.cuda.get_device_name(),'torch_version':str(torch.__version__),'dvc_version':'3.67.1'}
    run=MLflowRun('QuestForgeAI_V5','v5_stage2_worldpt_narrative',enabled=True,
        tags={'version':'V5','stage':'narrative_specialization','causality':'no_inferred_edges'})
    run.start(metadata);signal.signal(signal.SIGINT,stop)
    if hasattr(signal,'SIGBREAK'):signal.signal(signal.SIGBREAK,stop)
    def evaluate():
        model.eval();losses=[]
        with torch.inference_mode():
            for _ in range(int(cfg['eval_batches'])):
                x,y=sample_batch(val,micro,block,device);_,loss=model(x,y);losses.append(float(loss.item()))
        model.train();return sum(losses)/len(losses)
    def save_latest(elapsed):
        save(latest,model,optimizer,step=step,config=cfg,tokenizer=tokenizer,history=history,elapsed_seconds=elapsed)
    val_loss=evaluate();entry={'step':0,'val_loss':val_loss,'perplexity':math.exp(min(val_loss,20)),
        'tokens_processed':0,'elapsed_seconds':0.0};history.append(entry);run.log_metrics(entry,step=0)
    save_latest(0);save(best,model,optimizer,step=0,config=cfg,tokenizer=tokenizer,history=history,elapsed_seconds=0);best_val=val_loss
    prompt=torch.tensor([[tokenizer.special_ids['[BOS]'],tokenizer.special_ids['[TITULO]']]],device=device)
    with torch.inference_mode():
        raw=tokenizer.decode(model.generate(prompt,64,generator=torch.Generator(device=device).manual_seed(int(cfg['seed'])))[0,2:].tolist())
    run.log_text(raw,'generations/baseline.txt');last_eval=time.perf_counter()
    try:
        model.train()
        while time.perf_counter()-began < minutes*60 and not STOP:
            elapsed=time.perf_counter()-began
            lr=get_lr(elapsed/(minutes*60),float(cfg['learning_rate']),float(cfg['warmup_fraction']))
            for group in optimizer.param_groups:group['lr']=lr
            optimizer.zero_grad(set_to_none=True);losses=[]
            for _ in range(accum):
                x,y=sample_batch(train,micro,block,device);_,loss=model(x,y)
                if not torch.isfinite(loss):raise RuntimeError('Non-finite WorldPT training loss')
                (loss/accum).backward();losses.append(float(loss.detach().item()))
            grad_norm=torch.nn.utils.clip_grad_norm_(model.parameters(),float(cfg['grad_clip']))
            if not torch.isfinite(grad_norm):raise RuntimeError('Non-finite gradients in WorldPT stage')
            optimizer.step();step+=1;tokens_done+=eff;recent.extend(losses)
            if step==1 or step%10==0:print(f'stage2 step={step} train_loss={sum(losses)/len(losses):.4f} lr={lr:.2e}',flush=True)
            now=time.perf_counter()
            if now-last_eval>=float(cfg['eval_interval_seconds']):
                val_loss=evaluate();elapsed=now-began
                entry={'step':step,'train_loss':sum(recent)/len(recent),'val_loss':val_loss,'perplexity':math.exp(min(val_loss,20)),
                    'tokens_processed':tokens_done,'epoch_equivalents':tokens_done/max(1,data_meta['splits']['train']['tokens']),
                    'tokens_per_second':tokens_done/max(1,elapsed),'elapsed_seconds':elapsed,
                    'vram_peak_mib':torch.cuda.max_memory_allocated()/1024**2,'lr':lr,'grad_norm':float(grad_norm)}
                recent=[];history.append(entry);run.log_metrics(entry,step=step)
                prompt=torch.tensor([[tokenizer.special_ids['[BOS]'],tokenizer.special_ids['[TITULO]']]],device=device)
                with torch.inference_mode():
                    sample=tokenizer.decode(model.generate(prompt,96,generator=torch.Generator(device=device).manual_seed(int(cfg['seed'])+step))[0,2:].tolist())
                run.log_text(sample,f'generations/step_{step:07d}.txt');print(json.dumps(entry),flush=True)
                save_latest(elapsed)
                if val_loss<best_val:
                    best_val=val_loss;save(best,model,optimizer,step=step,config=cfg,tokenizer=tokenizer,history=history,elapsed_seconds=elapsed)
                last_eval=now
    except KeyboardInterrupt: STOP=True
    finally:
        elapsed=time.perf_counter()-began;save_latest(elapsed)
        report={'run':metadata,'final':{'step':step,'tokens_processed':tokens_done,
            'tokens_per_second':tokens_done/max(1,elapsed),'epoch_equivalents':tokens_done/max(1,data_meta['splits']['train']['tokens']),
            'elapsed_seconds':elapsed,'vram_peak_mib':torch.cuda.max_memory_allocated()/1024**2,
            'stopped_by_signal':STOP,'best_validation_loss':best_val},'history':history}
        (out/'training_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        run.log_dict(report,'training_report.json');run.end('KILLED' if STOP and elapsed<minutes*60 else 'FINISHED')
        print(json.dumps(report['final']),flush=True)
if __name__=='__main__':main()
