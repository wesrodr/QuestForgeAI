"""Controlled V4-A plan-to-mission fine-tuning pilot; writes only a new run dir."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.model.architecture_presets import V4_A
from backend.training.byte_bpe import ByteBPETokenizer
from backend.training.conditioned import EncodedConditionedExample, collate_conditioned, encode_conditioned_example
from experiments.etapa31_finetune import PARENT, TOKENIZER_PATH

def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_split(path: Path, tokenizer, split: str, source_filter: str | None = None):
    examples = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        row = json.loads(line)
        if source_filter and row.get("source") != source_filter:
            continue
        prompt = row.get("training_prompt", row["prompt"]) if split == "train" else row["prompt"]
        ex = encode_conditioned_example(row["source_record"], row["source"], prompt,
                                       row["target"], tokenizer.encode, 512)
        examples.append(ex)
    return examples


def evaluate(model, examples, device, batch_size=1, max_examples=128):
    model.eval(); losses=[]; rng=list(range(min(max_examples, len(examples))))
    with torch.inference_mode():
        for start in range(0, len(rng), batch_size):
            x,y=collate_conditioned(examples,rng[start:start+batch_size],device)
            logits,_=model(x)
            loss=F.cross_entropy(logits.float().reshape(-1,model.vocab_size),y.reshape(-1),ignore_index=-100)
            losses.append(float(loss))
    model.train()
    return sum(losses)/max(1,len(losses))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data-dir',type=Path,default=ROOT/'artifacts/etapa32/plan_pairs_2026-11-30')
    ap.add_argument('--run-dir',type=Path,default=ROOT/'checkpoints/etapa32/plan2mission_pilot_2026-11-30')
    ap.add_argument('--device',default='cuda')
    ap.add_argument('--parent',type=Path,default=PARENT)
    ap.add_argument('--source-filter',default=None)
    ap.add_argument('--lr',type=float,default=1e-4)
    ap.add_argument('--report-stem',default='03_treinamento',
                    help='prefixo dos relatórios em reports/ para evitar sobrescrever runs anteriores')
    ap.add_argument('--updates',type=int,default=300)
    ap.add_argument('--eval-every',type=int,default=50)
    ap.add_argument('--batch-size',type=int,default=1)
    ap.add_argument('--accumulation',type=int,default=4)
    ap.add_argument('--seed',type=int,default=320031)
    args=ap.parse_args()
    run=args.run_dir if args.run_dir.is_absolute() else ROOT/args.run_dir
    run=run.resolve()
    if ROOT/'checkpoints' not in run.parents: ap.error('run-dir deve ficar em checkpoints/')
    if run.exists() and any(run.iterdir()): ap.error('run-dir não vazio; checkpoints anteriores são preservados')
    run.mkdir(parents=True,exist_ok=True)
    device=torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available(): ap.error('CUDA indisponível')
    random.seed(args.seed); torch.manual_seed(args.seed)
    if device.type=='cuda': torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
    parent=args.parent if args.parent.is_absolute() else ROOT/args.parent
    parent=parent.resolve()
    parent_hash=sha256(parent)
    state=torch.load(parent,map_location='cpu',weights_only=False)
    tokenizer_state=json.loads(TOKENIZER_PATH.read_text(encoding='utf-8'))
    tokenizer=ByteBPETokenizer.from_state(tokenizer_state)
    if state.get('architecture')!=V4_A.to_dict() or state.get('tokenizer_sha256')!=sha256(TOKENIZER_PATH):
        raise ValueError('Checkpoint pai/tokenizer incompatível')
    train=read_split(args.data_dir/'train.jsonl',tokenizer,'train',args.source_filter)
    val=read_split(args.data_dir/'validation.jsonl',tokenizer,'validation',args.source_filter)
    if not train or not val: raise ValueError('Filtro não deixou exemplos de treino e validação')
    model=V4_A.build().to(device); model.load_state_dict(state['model_state_dict'],strict=True)
    decay=[p for p in model.parameters() if p.requires_grad and p.dim()>=2]
    no_decay=[p for p in model.parameters() if p.requires_grad and p.dim()<2]
    optimizer=torch.optim.AdamW([{'params':decay,'weight_decay':.05},{'params':no_decay,'weight_decay':0.0}],
                               lr=args.lr,betas=(.9,.95))
    scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda')
    baseline=evaluate(model,val,device)
    rng=random.Random(args.seed)
    target_tokens=sum(e.target_tokens for e in train)
    log=[]; best=baseline; best_path=None; started=time.perf_counter()
    for step in range(1,args.updates+1):
        model.train(); optimizer.zero_grad(set_to_none=True); micros=[]; token_count=0
        for _ in range(args.accumulation):
            indices=[rng.randrange(len(train)) for _ in range(args.batch_size)]
            x,y=collate_conditioned(train,indices,device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type=='cuda'):
                logits,_=model(x)
                loss=F.cross_entropy(logits.float().reshape(-1,model.vocab_size),y.reshape(-1),ignore_index=-100)
                loss=loss/args.accumulation
            scaler.scale(loss).backward(); micros.append(float(loss.detach())*args.accumulation)
            token_count+=int((y!=-100).sum())
        scaler.unscale_(optimizer); grad_norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.0))
        old_scale=scaler.get_scale(); scaler.step(optimizer); scaler.update()
        overflow=device.type=='cuda' and scaler.get_scale()<old_scale
        if step % args.eval_every==0 or step==args.updates:
            val_loss=evaluate(model,val,device)
            row={'step':step,'train_loss':sum(micros)/len(micros),'validation_loss':val_loss,
                 'learning_rate':optimizer.param_groups[0]['lr'],'grad_norm':grad_norm,
                 'grad_scaler_overflow':overflow,'supervised_tokens':token_count,
                 'elapsed_seconds':time.perf_counter()-started}
            log.append(row); print(json.dumps(row),flush=True)
            if math.isfinite(val_loss) and val_loss<best:
                best=val_loss; best_path=run/'best.pt'
                torch.save({'format':'questforge_v4a_plan2mission_candidate_v1','architecture':V4_A.to_dict(),
                    'tokenizer_sha256':sha256(TOKENIZER_PATH),'parent_checkpoint_sha256':parent_hash,
                    'data_manifest_sha256':sha256(args.data_dir/'manifest.json'),'seed':args.seed,'step':step,
                    'validation_loss':val_loss,'model_state_dict':model.state_dict()},best_path)
        if overflow: optimizer.zero_grad(set_to_none=True)
    summary={'updates':args.updates,'baseline_validation_loss':baseline,'best_validation_loss':best,
       'best_checkpoint':str(best_path.relative_to(ROOT)) if best_path else None,
       'elapsed_seconds':time.perf_counter()-started,'parent_checkpoint':str(parent.relative_to(ROOT)) if ROOT in parent.parents else str(parent),
       'parent_checkpoint_sha256':parent_hash,'parent_checkpoint_unchanged':sha256(parent)==parent_hash,'tokenizer_sha256':sha256(TOKENIZER_PATH),
       'source_filter':args.source_filter,'train_examples':len(train),'validation_examples':len(val),'train_supervised_tokens':target_tokens,
       'batch_size':args.batch_size,'gradient_accumulation':args.accumulation,'device':torch.cuda.get_device_name(device) if device.type=='cuda' else str(device),
       'peak_cuda_memory_bytes':torch.cuda.max_memory_allocated(device) if device.type=='cuda' else 0,
       'optimizer':'AdamW','betas':[.9,.95],'weight_decay_matrix':.05,'weight_decay_other':0.0,'learning_rate':args.lr,'gradient_clip':1.0,
       'autocast':'FP16 with GradScaler' if device.type=='cuda' else 'FP32',
       'caveat':'single short candidate-dataset pilot; validation loss is not evidence of narrative quality or production readiness',
       'progress':log}
    (run/'training_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    if not re.fullmatch(r'[A-Za-z0-9_-]+',args.report_stem):
        raise ValueError('report-stem aceita apenas letras, números, hífen e sublinhado')
    (ROOT/'reports').mkdir(exist_ok=True)
    (ROOT/f'reports/{args.report_stem}.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    (ROOT/f'reports/{args.report_stem}.md').write_text('# Fine-tuning experimental V4-A\n\n```json\n'+json.dumps(summary,ensure_ascii=False,indent=2)+'\n```\n',encoding='utf-8')


if __name__=='__main__': main()
