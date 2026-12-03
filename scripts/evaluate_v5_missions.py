"""One-shot final evaluation of a frozen V5 mission checkpoint on the internal test split."""
from __future__ import annotations
import hashlib,json,math,shutil,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import torch,torch.nn.functional as F
from backend.experiment_tracking import MLflowRun
from backend.training.v5_tokenizer import V5ByteBPETokenizer
from backend.v5_mission_runtime import generate_raw,parse_and_validate,prompt_for
from scripts.train_v5_missions import batch,encode_examples,evaluate_loss,read_rows
from scripts.v5_checkpoint import load

def main():
    if not torch.cuda.is_available():raise RuntimeError('CUDA required for the held-out final evaluation')
    device=torch.device('cuda');out=ROOT/'artifacts/v5/mission_evaluation';out.mkdir(parents=True,exist_ok=True)
    candidate=ROOT/'artifacts/v5/mission_finetuning/checkpoint_best.pt'
    frozen=ROOT/'artifacts/v5/mission_finetuning/checkpoint_frozen.pt'
    if not candidate.is_file():raise FileNotFoundError(candidate)
    # Freeze before opening any test record.
    shutil.copy2(candidate,frozen)
    frozen_hash=hashlib.sha256(frozen.read_bytes()).hexdigest()
    model,tokenizer,_,payload=load(frozen,map_location=device,restore_optimizer=False)
    rows=read_rows();test_rows=[r for r in rows if r['split']=='test']
    if len(test_rows)!=14:raise RuntimeError('Expected the fixed internal test split of 14.')
    test=encode_examples(test_rows,tokenizer)
    loss_metrics=evaluate_loss(model,test,device,tokenizer.special_ids['[PAD]'])
    loss_metrics['bpc']=loss_metrics['loss']*loss_metrics['supervised_tokens']/max(1,sum(x['characters'] for x in test))/math.log(2)
    generated=[];latencies=[];accepted=0
    for i,item in enumerate(test):
        row=item['row'];ctx=row['context_in'].split('[CONTEXTO_IN]',1)[-1].strip()
        prompt=prompt_for(row['theme'],row['mission_type'],row['difficulty'],ctx)
        began=time.perf_counter();raw,n=generate_raw(model,tokenizer,prompt,seed=59000+i,max_new_tokens=192)
        checked=parse_and_validate(raw,row['theme'],row['mission_type'],row['difficulty'])
        elapsed=time.perf_counter()-began;latencies.append(elapsed);accepted+=int(checked['accepted'])
        generated.append({'example_id':row['example_id'],'seed':59000+i,'raw_neural':raw,
            'fields':checked['fields'],'accepted_by_schema_and_heuristics':checked['accepted'],
            'errors':checked['errors'],'lexical_anchor_diagnostics':checked['lexical_anchor_diagnostics'],
            'generated_tokens':n,'latency_seconds':elapsed,'fallback_used':False})
    structures=[tuple(g['fields'].get(k,'') for k in ('TITULO','CONTEXTO','OBJETIVO','OBSTACULO','RECOMPENSA')) for g in generated]
    report={'evaluation':'frozen_checkpoint_single_pass_internal_test','checkpoint':str(frozen.relative_to(ROOT)),
        'checkpoint_sha256':frozen_hash,'checkpoint_step':payload['step'],'test_records':len(test),
        'test_split_used_for_selection_or_adjustment':False,'test_split_v4_independent':False,
        'dataset_is_human_reference':False,'academic_authorization':'user_declared_professor_permission',
        'target_only_loss':loss_metrics,'neural_generation':{'count':len(generated),'schema_and_heuristic_accepts':accepted,
            'acceptance_rate':accepted/len(generated),'exact_distinct_structures':len(set(structures)),
            'exact_repetitions':len(structures)-len(set(structures)),
            'mean_latency_seconds':sum(latencies)/len(latencies),'fallback_count':0,
            'acceptance_definition':'required output tags + [FIM], nonempty fields, no replacement character, existing agreement heuristic, no consecutive repeated word; not human semantic validation'},
        'limitations':['no independent human-graded quality reference','no installed Portuguese lexicon for reliable pseudoword rate','internal test is not independent of V4'],
        'examples':generated}
    (out/'final_test_evaluation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    run=MLflowRun('QuestForgeAI_V5','v5.6_frozen_internal_test',enabled=True,
        tags={'version':'V5','stage':'final_internal_test','selection_allowed':'false','v4_independent':'false','human_reference':'false'})
    run.start({'checkpoint_sha256':frozen_hash,'test_records':len(test),'test_used_for_selection':False,'fallbacks':0})
    run.log_metrics({'test_'+k:v for k,v in loss_metrics.items() if isinstance(v,(int,float))})
    run.log_metrics({'generation_'+k:v for k,v in report['neural_generation'].items() if isinstance(v,(int,float))})
    run.log_dict(report,'final_test_evaluation.json');run.log_artifact(frozen,'frozen_checkpoint')
    run.end();print(json.dumps({'checkpoint_sha256':frozen_hash,'loss':loss_metrics,'generation':report['neural_generation']},ensure_ascii=True,indent=2))
if __name__=='__main__':main()
