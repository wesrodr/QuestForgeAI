"""Field-sequential MiniGPT experiment for QuestForge Stage 15.4.

Targets are extracted only from train/validation missions already present in
the local dataset. This script does not author narrative targets or read test.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import random
import re
import statistics
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from backend.training.byte_bpe import ByteBPETokenizer
from backend.training.conditioned import encode_conditioned_example,collate_conditioned
from backend.training.checkpoint import load_checkpoint,save_checkpoint,capture_rng_state
from backend.generation.generator import generate_text,load_generator
from backend.generation.validation import validate_generated_quest

RUN=ROOT/'artifacts/etapa_15_4_2026-11-29'
TOKENIZER=ROOT/'artifacts/etapa_11_4_2026-11-26/tokenizer_bpe_4096.json'
MANIFEST=ROOT/'dataset/splits_manifest.json'; QUESTS=ROOT/'dataset/quests.txt'
PILOT=ROOT/'artifacts/etapa_15_2_2026-11-29/checkpoints/minigpt_instruction_pilot_context_fields_0600.pt'
STAGE15_3=ROOT/'artifacts/etapa_15_3_2026-11-29/corrected/checkpoints/conditioned_best_step_01000.pt'
PRETRAIN=ROOT/'checkpoints/etapa_11_4_2026-11-26/pretraining/questforge_pretraining_best_010000.pt'
SPECIAL=ROOT/'checkpoints/etapa_11_4_2026-11-26/specialization_from_best_v3/questforge_specialization_from_best_v3_best_002000.pt'
FIELDS=('CONTEXTO','OBJETIVO','OBSTACULO','RECOMPENSA','TITULO')
END={'CONTEXTO':'OBJETIVO','OBJETIVO':'OBSTACULO','OBSTACULO':'RECOMPENSA','RECOMPENSA':'TITULO','TITULO':'FIM'}
HELDOUT=[
 {'id':'math_exact','theme':'Matematica','type':'Investigação','difficulty':'Média','description':'Professor de matematica','universe':'','constraints':'','seed':154401},
 {'id':'runner_exact','theme':'Corredor','type':'Proteção','difficulty':'Média','description':'Ao correr, o corredor encontrou um corpo.','universe':'','constraints':'','seed':154402},
 {'id':'football_exact','theme':'Futebol','type':'Sabotagem','difficulty':'Difícil','description':'','universe':'','constraints':'','seed':154403},
 {'id':'chemistry_new','theme':'Química','type':'Investigação','difficulty':'Média','description':'Uma pesquisadora encontra cristais que mudam de cor quando a amostra é aquecida.','universe':'','constraints':'','seed':154404},
 {'id':'music_new','theme':'Música','type':'Proteção','difficulty':'Difícil','description':'Durante uma apresentação ao ar livre, o maestro percebe que a estrutura do palco está cedendo.','universe':'','constraints':'Sem interromper a evacuação do público.','seed':154405},
 {'id':'custom_ocean','theme':'Civilização submarina','type':'Diplomacia','difficulty':'Média','description':'Duas comunidades divergem sobre a distribuição de cristais de energia após uma falha no reator.','universe':'Cidades submarinas conectadas por jardins de algas bioluminescentes.','constraints':'Evite combate; preserve o abastecimento de ambas as cidades.','seed':154406},
 {'id':'astronomy_new','theme':'Astronomia','type':'Resgate','difficulty':'Difícil','description':'A equipe perde contato com uma observadora durante a manutenção de um telescópio remoto.','universe':'','constraints':'','seed':154407},
 {'id':'education_new','theme':'Educação','type':'Investigação','difficulty':'Fácil','description':'Um professor recebe duas versões diferentes da lista de resultados de uma feira de ciências.','universe':'','constraints':'Proteja os dados pessoais dos alunos.','seed':154408},
 {'id':'nature_new','theme':'Natureza','type':'Sobrevivência','difficulty':'Média','description':'Uma trilha fica isolada depois que a água de um riacho sobe rapidamente.','universe':'','constraints':'','seed':154409},
 {'id':'technology_new','theme':'Tecnologia','type':'Sabotagem','difficulty':'Difícil','description':'Uma equipe detecta alterações não autorizadas no sistema de votação de um condomínio.','universe':'','constraints':'Não danifique os registros originais.','seed':154410},
 {'id':'history_new','theme':'Arqueologia','type':'Exploração','difficulty':'Fácil','description':'Uma escavação encontra marcas recentes perto de uma ponte antiga.','universe':'','constraints':'Não remova artefatos do local.','seed':154411},
 {'id':'profession_new','theme':'Medicina','type':'Contenção','difficulty':'Média','description':'Uma enfermeira percebe que a refrigeração de uma clínica móvel falha durante o transporte de vacinas.','universe':'','constraints':'','seed':154412},
]

def write_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def load_tokenizer():
    return ByteBPETokenizer.from_state(json.loads(TOKENIZER.read_text(encoding='utf-8')))

def read_source():
    manifest=json.loads(MANIFEST.read_text(encoding='utf-8'))
    blocks=QUESTS.read_text(encoding='utf-8').split('\n\n')
    if len(blocks)!=len(manifest['records']): raise ValueError('Dataset/manifesto divergentes.')
    result={'train':[],'validation':[]}
    tag_re=re.compile(r'^\[(TEMA|DIFICULDADE|TIPO|TITULO|CONTEXTO|OBJETIVO|OBSTACULO|RECOMPENSA|FIM)\]\s*',re.M)
    for meta in manifest['records']:
        split=meta['split']
        if split not in result: continue
        text=blocks[meta['index']].strip(); matches=list(tag_re.finditer(text)); fields={}
        for i,m in enumerate(matches): fields[m.group(1)]=text[m.end():matches[i+1].start()].strip() if i+1<len(matches) else text[m.end():].strip()
        missing=[name for name in ('TEMA','DIFICULDADE','TIPO',*FIELDS,'FIM') if name not in fields]
        if missing: raise ValueError(f"{meta['id']} sem campos {missing}")
        if fields['FIM']: raise ValueError(f"Conteúdo depois de [FIM] em {meta['id']}")
        result[split].append({'id':meta['id'],'family':meta.get('family'),'split':split,'fields':fields})
    return result

def request_header(row):
    f=row['fields']
    return (f"[TEMA] {f['TEMA']}\n[DIFICULDADE] {f['DIFICULDADE']}\n[TIPO] {f['TIPO']}\n"
            "[UNIVERSO] \n[DESCRICAO] \n[RESTRICOES] ")

def task_prompt(row,field):
    f=row['fields']; prior=[]
    if field in ('OBJETIVO','OBSTACULO','RECOMPENSA','TITULO'): prior.append(('CONTEXTO',f['CONTEXTO']))
    if field in ('OBSTACULO','RECOMPENSA','TITULO'): prior.append(('OBJETIVO',f['OBJETIVO']))
    if field in ('RECOMPENSA','TITULO'): prior.append(('OBSTACULO',f['OBSTACULO']))
    # Titles depend on conflict, not reward; omit a less relevant field to
    # preserve the central event and objective inside the learned window.
    if field=='TITULO': prior=[('CONTEXTO',f['CONTEXTO']),('OBJETIVO',f['OBJETIVO']),('OBSTACULO',f['OBSTACULO'])]
    instruction=f"[INSTRUCAO] Gere somente o campo {field}.\n"
    prev=''.join(f"[{tag}] {value}\n" for tag,value in prior)
    return instruction+request_header(row)+'\n'+prev+f'[{field}]'

def make_tasks(rows,tok,block=256,include_full=False):
    tasks=[]; over=[]
    for row in rows:
        f=row['fields']
        for field in FIELDS:
            prompt=task_prompt(row,field)
            target=f[field]+'\n['+END[field]+']'
            try:
                enc=encode_conditioned_example(row['id'],field,prompt,target,tok.encode,block)
                tasks.append({'id':f"{row['id']}:{field}",'source_id':row['id'],'family':row['family'],'split':row['split'],
                              'field':field,'prompt':prompt,'target':target,'encoding':enc})
            except ValueError as exc: over.append({'id':row['id'],'field':field,'reason':str(exc)})
        if include_full:
            full_prompt='[INSTRUCAO] Gere uma missão completa.\n'+request_header(row)+'\n[TITULO]'
            full_target=f"{f['TITULO']}\n"+''.join(f"[{field}] {f[field]}\n" for field in ('CONTEXTO','OBJETIVO','OBSTACULO','RECOMPENSA'))+'[FIM]'
            try:
                enc=encode_conditioned_example(row['id'],'FULL',full_prompt,full_target,tok.encode,block)
                tasks.append({'id':f"{row['id']}:FULL",'source_id':row['id'],'family':row['family'],'split':row['split'],
                              'field':'FULL','prompt':full_prompt,'target':full_target,'encoding':enc})
            except ValueError as exc: over.append({'id':row['id'],'field':'FULL','reason':str(exc)})
    return tasks,over

def prepare():
    rows=read_source(); tok=load_tokenizer()
    all_tasks={}; excluded={}
    for split in rows:
        all_tasks[split],excluded[split]=make_tasks(rows[split],tok,include_full=False)
    dir=RUN/'derived_data'; dir.mkdir(parents=True,exist_ok=True)
    for split,tasks in all_tasks.items():
        path=dir/f'{split}_field_tasks.jsonl'
        path.write_text(''.join(json.dumps({k:v for k,v in t.items() if k!='encoding'},ensure_ascii=False)+'\n' for t in tasks),encoding='utf-8')
    def stats(split):
        tasks=all_tasks[split]; lens=[len(t['encoding'].token_ids)-1 for t in tasks]
        unique_by_field={field:len({x['target'] for x in tasks if x['field']==field}) for field in FIELDS}
        return {'tasks':len(tasks),'unique_source_missions':len({x['source_id'] for x in tasks}),
                'unique_field_targets':len({(x['field'],x['target']) for x in tasks}),
                'families':len({x['family'] for x in tasks}),'field_counts':{f:sum(x['field']==f for x in tasks) for f in FIELDS},
                'unique_targets_by_field':unique_by_field,
                'unique_contexts':unique_by_field['CONTEXTO'],'unique_objectives':unique_by_field['OBJETIVO'],
                'unique_obstacles':unique_by_field['OBSTACULO'],'unique_rewards':unique_by_field['RECOMPENSA'],
                'min_tokens':min(lens),'mean_tokens':statistics.mean(lens),'median_tokens':statistics.median(lens),
                'p95_tokens':sorted(lens)[int(.95*(len(lens)-1))],'max_tokens':max(lens),'over_window':len(excluded[split])}
    audit={'source':'dataset/quests.txt split strictly by dataset/splits_manifest.json; train and validation only',
           'train':stats('train'),'validation':stats('validation'),'excluded':excluded,
           'new_independent_descriptions':0,'description_source':'not present in available mission pairs; no description was fabricated from answer text',
           'unique_new_mission_answers':0,'method':'five next-field prompt/target pairs derived per existing training mission; source split/family retained; answers are existing fields, not new stories',
           'optional_request_fields':'description, universe, restrictions remain blank because no independent aligned data exists',
           'test_split_read_for_content':False,'tokenizer':tok.to_state()['version'],'block_size':256}
    write_json(RUN/'dataset_audit.json',audit)
    write_json(RUN/'evaluation_requests.json',HELDOUT)
    return tok,all_tasks,audit

def evaluate(model,tasks,device,batch=4):
    model.eval(); total=nt=0
    with torch.inference_mode():
        for start in range(0,len(tasks),batch):
            x,y=collate_conditioned([t['encoding'] for t in tasks],range(start,min(start+batch,len(tasks))),device)
            logits,_=model(x); total+=float(F.cross_entropy(logits.flatten(0,1),y.flatten(),ignore_index=-100,reduction='sum')); nt+=int((y!=-100).sum())
    return {'loss':total/nt,'tokens':nt,'tasks':len(tasks)}

def overfit_probe(source,tasks,device,seed=154040,steps=30):
    state=load_checkpoint(source,map_location=device,restore_optimizer=False);model=state.model
    sample=tasks[:min(8,len(tasks))];initial=evaluate(model,sample,device)['loss']
    gen=torch.Generator(device='cpu').manual_seed(seed);torch.manual_seed(seed)
    opt=torch.optim.AdamW(model.parameters(),lr=5e-6,weight_decay=.01);model.train();start=time.perf_counter();nonzero=False
    for _ in range(steps):
        ids=torch.randint(len(sample),(4,),generator=gen).tolist();x,y=collate_conditioned([t['encoding'] for t in sample],ids,device)
        opt.zero_grad(set_to_none=True);_,loss=model(x,y);loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        if not torch.isfinite(loss) or not torch.isfinite(norm):raise RuntimeError('Probe gerou loss/gradiente não finito.')
        nonzero |= norm.item()>0;opt.step()
    final=evaluate(model,sample,device)['loss']
    return {'steps':steps,'tasks':len(sample),'loss_initial':initial,'loss_final':final,'loss_decreased':final<initial,
            'nonzero_finite_gradients':nonzero,'elapsed_seconds':time.perf_counter()-start,'checkpoint_saved':False}

def compare():
    tok,tasks,audit=prepare(); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    starts={'pretrain_10000':PRETRAIN,'specialized_2000':SPECIAL,'pilot_15_2':PILOT,'candidate_15_3':STAGE15_3}; result={}
    for name,path in starts.items():
        st=load_checkpoint(path,map_location=device,restore_optimizer=False)
        result[name]={'checkpoint':str(path.relative_to(ROOT)),'iteration':st.iteration,
                      'validation_field_loss':evaluate(st.model,tasks['validation'],device)['loss'],
                      'train_field_loss':evaluate(st.model,tasks['train'],device)['loss']}
    write_json(RUN/'checkpoint_comparison.json',result); print(json.dumps(result,ensure_ascii=True,indent=2))

def train(mode,steps,seed,source,lr=5e-6):
    tok,tasks,audit=prepare()
    if mode=='combined':
        rows=read_source()
        full={}
        excluded_full={}
        for s in rows: full[s],excluded_full[s]=make_tasks(rows[s],tok,include_full=True)
        train_tasks=full['train']; valid_tasks=full['validation']
        write_json(RUN/'combined_data_audit.json',{'train_tasks':len(train_tasks),'validation_tasks':len(valid_tasks),
                  'full_mission_train':sum(t['field']=='FULL' for t in train_tasks),
                  'full_mission_validation':sum(t['field']=='FULL' for t in valid_tasks),
                  'excluded_over_context':excluded_full})
    else: train_tasks=tasks['train']; valid_tasks=tasks['validation']
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if mode=='fields' and not (RUN/'field_overfit_probe.json').exists():
        probe=overfit_probe(source,train_tasks,device);write_json(RUN/'field_overfit_probe.json',probe)
        if not probe['loss_decreased'] or not probe['nonzero_finite_gradients']:
            raise RuntimeError(f'Probe campo-sequencial sem aprendizado: {probe}')
    val_fields=[x for x in valid_tasks if x['field']!='FULL']
    val_full=[x for x in valid_tasks if x['field']=='FULL']
    state=load_checkpoint(source,map_location=device,restore_optimizer=False); model=state.model
    cfg=replace(state.config,batch_size=4,learning_rate=lr,max_iters=steps,eval_interval=100,eval_iters=1,
                weight_decay=.01,grad_clip=1.,seed=seed,device=device)
    random.seed(seed);torch.manual_seed(seed)
    if device.type=='cuda':torch.cuda.manual_seed_all(seed);torch.cuda.reset_peak_memory_stats()
    gen=torch.Generator(device='cpu').manual_seed(seed);opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.01)
    init=evaluate(model,train_tasks,device); iv=evaluate(model,valid_tasks,device)
    hist=[{'step':0,'train_loss':init['loss'],'validation_loss':iv['loss'],
           'validation_field_loss':evaluate(model,val_fields,device)['loss'],
           'validation_full_loss':evaluate(model,val_full,device)['loss'] if val_full else None,'elapsed_seconds':0.}]
    best=iv['loss'];best_step=0;best_model={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};best_opt=copy.deepcopy(opt.state_dict())
    stale=0;count=0;start=time.perf_counter();batch=4; interval=100
    for step in range(1,steps+1):
        ix=torch.randint(len(train_tasks),(batch,),generator=gen).tolist();x,y=collate_conditioned([t['encoding'] for t in train_tasks],ix,device);count+=int((y!=-100).sum())
        model.train();opt.zero_grad(set_to_none=True);_,loss=model(x,y);loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        if not torch.isfinite(loss) or not torch.isfinite(norm):raise RuntimeError(f'Nonfinite loss/grad at {step}')
        opt.step()
        if step%interval==0 or step==steps:
            tr=evaluate(model,train_tasks,device);va=evaluate(model,valid_tasks,device)
            rec={'step':step,'train_loss':tr['loss'],'validation_loss':va['loss'],
                 'validation_field_loss':evaluate(model,val_fields,device)['loss'],
                 'validation_full_loss':evaluate(model,val_full,device)['loss'] if val_full else None,
                 'elapsed_seconds':time.perf_counter()-start,
                 'cuda_peak_bytes':torch.cuda.max_memory_allocated() if device.type=='cuda' else 0};hist.append(rec);print(json.dumps(rec),flush=True)
            if va['loss']<best-1e-4:
                best=va['loss'];best_step=step;best_model={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};best_opt=copy.deepcopy(opt.state_dict());stale=0
            else:stale+=1
            if stale>=4:break
    elapsed=time.perf_counter()-start
    model.load_state_dict({k:v.to(device) for k,v in best_model.items()});model.eval();opt.load_state_dict(best_opt)
    cp=RUN/'checkpoints'/f'{mode}_best_{best_step:05d}.pt';
    if cp.exists():raise FileExistsError(cp)
    save_checkpoint(cp,model,opt,best_step,cfg,hist,tok.to_state(),capture_rng_state(generators={'data':gen}))
    fields=list(dict.fromkeys(k for x in hist for k in x))
    with (RUN/f'{mode}_history.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(hist)
    metrics={'mode':mode,'source':str(source.relative_to(ROOT)),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
             'checkpoint':str(cp.relative_to(ROOT)),'checkpoint_sha256':hashlib.sha256(cp.read_bytes()).hexdigest(),
             'steps':hist[-1]['step'],'best_step':best_step,'train_loss_initial':hist[0]['train_loss'],
             'validation_loss_initial':hist[0]['validation_loss'],'train_loss_final':hist[-1]['train_loss'],
             'validation_loss_best':best,'supervised_answer_tokens':count,'elapsed_seconds':elapsed,
             'seconds_per_step':elapsed/max(hist[-1]['step'],1),'device':str(device),'params':sum(p.numel() for p in model.parameters()),
             'block_size':model.block_size,'peak_cuda_bytes':torch.cuda.max_memory_allocated() if device.type=='cuda' else 0,
             'train_tasks':len(train_tasks),'validation_tasks':len(valid_tasks),'config':{'batch_size':4,'lr':lr,'seed':seed,
             'weight_decay':.01,'clip':1.,'eval_interval':100,'early_stop_patience':4},'history':hist}
    write_json(RUN/f'{mode}_metrics.json',metrics);return metrics

def _request_prompt(req):
    return (f"[INSTRUCAO] Gere uma missão.\n[TEMA] {req['theme']}\n[DIFICULDADE] {req['difficulty']}\n"
            f"[TIPO] {req['type']}\n[UNIVERSO] {req.get('universe','')}\n[DESCRICAO] {req.get('description','')}\n"
            f"[RESTRICOES] {req.get('constraints','')}")

def generate_field_until_boundary(model,tok,prompt,limit,temperature,top_k):
    """Sample neural content and stop on any structural token, preserving its identity."""
    encoded=tok.encode(prompt)
    if not encoded:raise ValueError('Prompt vazio.')
    device=next(model.parameters()).device
    seq=torch.tensor([encoded],dtype=torch.long,device=device)
    tag_sequences={tuple(tok.encode(f'[{tag}]')):f'[{tag}]' for tag in
                   ('TEMA','DIFICULDADE','TIPO','TITULO','CONTEXTO','OBJETIVO','OBSTACULO','RECOMPENSA','FIM')}
    generated=[];observed=None
    model.eval()
    with torch.inference_mode():
        for _ in range(limit):
            context=seq[:,-model.block_size:]
            output=model(context);logits=(output[0] if isinstance(output,(tuple,list)) else output)[:,-1,:]/temperature
            if top_k is not None:
                k=min(top_k,logits.size(-1));threshold=torch.topk(logits,k=k,dim=-1).values[:,-1,None]
                logits=logits.masked_fill(logits<threshold,float('-inf'))
            next_token=torch.multinomial(torch.softmax(logits,dim=-1),1)
            token=int(next_token.item());seq=torch.cat((seq,next_token),dim=1)
            generated.append(token)
            for tag_ids,tag in tag_sequences.items():
                if len(generated)>=len(tag_ids) and tuple(generated[-len(tag_ids):])==tag_ids:
                    observed=tag;generated=generated[:-len(tag_ids)];break
            if observed:break
    boundary_ids=next((ids for ids,tag in tag_sequences.items() if tag==observed),())
    raw_tokens=generated+list(boundary_ids)
    raw=tok.decode(raw_tokens)
    content=tok.decode(generated)
    return content,raw,observed,len(generated)+(1 if observed else 0)

def sequential_generate(model,tok,req,seed,max_per_field=72,temp=.7,top_k=20):
    base=_request_prompt(req); values={}; raw={}; calls=[]; errors=[]
    for field in FIELDS:
        prior=[]
        if field in ('OBJETIVO','OBSTACULO','RECOMPENSA','TITULO'):prior.append(('CONTEXTO',values['CONTEXTO']))
        if field in ('OBSTACULO','RECOMPENSA','TITULO'):prior.append(('OBJETIVO',values['OBJETIVO']))
        if field in ('RECOMPENSA','TITULO'):prior.append(('OBSTACULO',values['OBSTACULO']))
        if field=='TITULO':prior=[(k,values[k]) for k in ('CONTEXTO','OBJETIVO','OBSTACULO')]
        prompt=base+'\n'+''.join(f'[{tag}] {v}\n' for tag,v in prior)+f'[{field}]'
        plen=len(tok.encode(prompt))
        if plen>model.block_size:
            message=f"Prompt do campo {field} excede janela ({plen}>{model.block_size}); nenhuma informação foi truncada."
            errors.append(message);calls.append({'field':field,'prompt_tokens':plen,'error':message});break
        expected='['+END[field]+']';torch.manual_seed(seed+FIELDS.index(field))
        generation_limit=min(max_per_field,model.block_size-plen)
        if generation_limit<=0:
            errors.append(f'Janela sem espaço para gerar {field} após preservar o prompt ({plen}/{model.block_size}).');break
        content,raw_text,observed,new_tokens=generate_field_until_boundary(model,tok,prompt,generation_limit,temp,top_k)
        values[field]=content.strip();raw[field]=raw_text
        calls.append({'field':field,'prompt_tokens':plen,'generation_limit':generation_limit,'new_tokens':new_tokens,
                      'expected_stop_tag':expected,'observed_stop_tag':observed,
                      'stop_marker_seen':observed==expected,'raw':raw_text})
    mission=f"[TEMA] {req['theme']}\n[DIFICULDADE] {req['difficulty']}\n[TIPO] {req['type']}\n"
    for field in ('TITULO','CONTEXTO','OBJETIVO','OBSTACULO','RECOMPENSA'):
        if field in values:mission+=f'[{field}] {values[field]}\n'
    if len(values)==len(FIELDS):mission+='[FIM]'
    else:mission=mission.rstrip('\n')
    return {'text':mission,'fields':values,'raw_fields':raw,'calls':calls,'generation_errors':errors,
            'validation':validate_generated_quest(mission)}

def generate_eval():
    from backend.hybrid.generator import MissionRequest,QuestForgeHybrid
    from backend.hybrid.neural_model import load_planner
    requests=json.loads((RUN/'evaluation_requests.json').read_text(encoding='utf-8'))
    field_cp=json.loads((RUN/'fields_metrics.json').read_text(encoding='utf-8'))['checkpoint']
    combined_cp=json.loads((RUN/'combined_metrics.json').read_text(encoding='utf-8'))['checkpoint']
    checkpoints={'stage_15_4_sequential':ROOT/field_cp,'stage_15_4_combined':ROOT/combined_cp}
    raw_path=RUN/'raw_generations.json'
    all=json.loads(raw_path.read_text(encoding='utf-8')) if raw_path.exists() else []
    # Keep the same full-generation and 15.1 baselines already produced with
    # the frozen prompt/seed list; regenerate only the new sequential modes.
    all=[row for row in all if row.get('model') in ('stage_15_2','stage_15_3_full','stage_15_1_neuro_symbolic')]
    requests=json.loads((RUN/'evaluation_requests.json').read_text(encoding='utf-8'))
    for name,cp in checkpoints.items():
        model,tok=load_generator(cp,'cpu')
        model_rows=[]
        for req in requests:
            try:
                result=sequential_generate(model,tok,req,req['seed'])
                model_rows.append({'model':name,'checkpoint':str(cp.relative_to(ROOT)),'request':req,**result,
                                   'strategy':'five neural field generations; order-only orchestration'})
            except Exception as e:model_rows.append({'model':name,'request':req,'error':repr(e)})
        all.extend(model_rows)
    if not any(row.get('model')=='stage_15_1_neuro_symbolic' for row in all):
        hybrid=QuestForgeHybrid(load_planner(ROOT/'checkpoints/hybrid/narrative_planner_best_v2.pt'))
        for req in requests:
            try:
                mr=MissionRequest(req['theme'],req['type'],req['difficulty'],req.get('description',''),req.get('universe',''),req.get('constraints',''),req['seed'])
                result=hybrid.generate_one(mr,mode='neural')
                all.append({'model':'stage_15_1_neuro_symbolic','request':req,'text':result['text'],
                            'validation':result['validation'],'strategy':'neuro_symbolic'})
            except Exception as e:all.append({'model':'stage_15_1_neuro_symbolic','request':req,'error':repr(e)})
    write_json(raw_path,all)
    summarize_generations()

def summarize_generations():
    all=json.loads((RUN/'raw_generations.json').read_text(encoding='utf-8'));summary={}
    for name in ('stage_15_2','stage_15_3_full','stage_15_4_sequential','stage_15_4_combined','stage_15_1_neuro_symbolic'):
        arr=[x for x in all if x.get('model')==name]
        summary[name]={'samples':len(arr),'strict_complete':sum(bool(x.get('validation',{}).get('valid')) for x in arr),
                       'errors':sum(bool(x.get('error') or x.get('generation_errors')) for x in arr)}
        if name.startswith('stage_15_4'):
            summary[name]['per_field_stop']={f:sum(bool(next((c.get('stop_marker_seen',False) for c in x.get('calls',[]) if c.get('field')==f),False)) for x in arr) for f in FIELDS}
            summary[name]['raw_fields_preserved']=sum(len(x.get('raw_fields',{})) for x in arr)
    write_json(RUN/'generation_summary.json',summary);print(json.dumps(summary,ensure_ascii=True,indent=2))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=('prepare','compare','train','generate','summarize'))
    parser.add_argument('--mode',choices=('fields','combined'),default='fields');parser.add_argument('--steps',type=int,default=500)
    parser.add_argument('--seed',type=int,default=154029);parser.add_argument('--source',type=Path,default=PILOT)
    parser.add_argument('--output-dir',type=Path);args=parser.parse_args()
    if args.output_dir:
        global RUN
        RUN=args.output_dir.resolve()
    tok,tasks,audit=prepare()
    print(json.dumps({'train':audit['train'],'validation':audit['validation'],'excluded':audit['excluded']},ensure_ascii=True))
    if args.command=='compare':compare()
    elif args.command=='train':print(json.dumps(train(args.mode,args.steps,args.seed,args.source),ensure_ascii=True,indent=2))
    elif args.command=='generate':generate_eval()
    elif args.command=='summarize':summarize_generations()

if __name__=='__main__':main()
