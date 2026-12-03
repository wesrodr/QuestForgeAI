"""Full Carolina validation evaluation for V5 best/latest checkpoints (never test)."""
from __future__ import annotations
import hashlib
import json
import math
import sys
import time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
import torch
import torch.nn.functional as F
from backend.experiment_tracking import MLflowRun
from backend.training.v5_tokenizer import V5ByteBPETokenizer
from scripts.train_v5 import read_u32
from scripts.v5_checkpoint import load


def evaluate(model, tokens, block_size=256, batch_size=4):
    count_total=len(tokens)-1; total_loss=0.0; seen=0; model.eval(); device=next(model.parameters()).device
    windows=[]
    for start in range(0,count_total,block_size):
        count=min(block_size,count_total-start)
        x=torch.zeros(block_size,dtype=torch.long); y=torch.full((block_size,),-100,dtype=torch.long)
        x[:count]=tokens[start:start+count]; y[:count]=tokens[start+1:start+count+1]
        mask=torch.zeros(block_size,dtype=torch.bool); mask[:count]=True
        windows.append((x,y,mask))
    with torch.inference_mode():
        for begin in range(0,len(windows),batch_size):
            batch=windows[begin:begin+batch_size]
            x=torch.stack([a[0] for a in batch]).to(device); y=torch.stack([a[1] for a in batch]).to(device)
            mask=torch.stack([a[2] for a in batch]).to(device)
            logits,_=model(x,attention_mask=mask)
            losses=F.cross_entropy(logits.reshape(-1,model.vocab_size),y.reshape(-1),ignore_index=-100,reduction="sum")
            valid=int(y.ne(-100).sum().item()); total_loss+=float(losses.item()); seen+=valid
    if seen!=count_total: raise RuntimeError(f"Validation coverage mismatch {seen}!={count_total}")
    return {"loss":total_loss/seen,"tokens":seen,"windows":len(windows),"perplexity":math.exp(min(total_loss/seen,20))}


def main():
    if not torch.cuda.is_available(): raise RuntimeError("CUDA required for this final V5 evaluation")
    device=torch.device("cuda"); data_dir=ROOT/"artifacts/v5/lm_data"; tokens=read_u32(data_dir/"carolina_validation.i32")
    metadata=json.loads((data_dir/"metadata.json").read_text(encoding="utf-8")); chars=metadata["splits"]["validation"]["characters"]
    out=ROOT/"artifacts/v5/evaluation"; out.mkdir(parents=True,exist_ok=True)
    rows=[]; tokenizer=None
    for label in ("best","latest"):
        path=ROOT/f"artifacts/v5/pretraining/checkpoint_{label}.pt"
        model,tokenizer,_,payload=load(path,map_location=device,restore_optimizer=False)
        began=time.perf_counter(); metrics=evaluate(model,tokens); metrics.update({"checkpoint":label,"step":payload["step"],
            "bits_per_character":metrics["loss"]*(len(tokens)/max(1,chars))/math.log(2),
            "evaluation_seconds":time.perf_counter()-began,"checkpoint_sha256":hashlib.sha256(path.read_bytes()).hexdigest()})
        prompt=torch.tensor([[tokenizer.special_ids["[BOS]"]]],device=device)
        model.eval()
        with torch.inference_mode(): sample=model.generate(prompt,128,temperature=0.9,top_k=40,
            generator=torch.Generator(device=device).manual_seed(420)).squeeze(0)
        text=tokenizer.decode(sample[1:].tolist()); metrics["raw_generation_file"]=f"raw_generation_{label}.txt"
        (out/metrics["raw_generation_file"]).write_text(text,encoding="utf-8")
        rows.append(metrics); print(json.dumps({**metrics,"raw_generation":text[:350]},ensure_ascii=True),flush=True)
        del model; torch.cuda.empty_cache()
    report={"evaluation":"full sequential Carolina validation split; no test split accessed","records":metadata["splits"]["validation"]["records"],
            "data_sha256":metadata["splits"]["validation"]["sha256"],"results":rows}
    (out/"evaluation.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    run=MLflowRun("QuestForgeAI_V5","v5_stage1_full_validation",enabled=True,
        tags={"version":"V5","stage":"full_validation","partition":"validation_only"})
    run.start({"torch_version":str(torch.__version__),"gpu":torch.cuda.get_device_name(),"data_sha256":report["data_sha256"]})
    for r in rows:
        run.log_metrics({f"{r['checkpoint']}_{k}":v for k,v in r.items() if isinstance(v,(int,float)) and not isinstance(v,bool)},step=int(r["step"]))
    run.log_dict(report,"full_validation.json")
    for r in rows: run.log_text((out/r["raw_generation_file"]).read_text(encoding="utf-8"),f"generations/{r['raw_generation_file']}")
    run.end(); print(json.dumps(report,ensure_ascii=True,indent=2),flush=True)


if __name__=="__main__": main()
