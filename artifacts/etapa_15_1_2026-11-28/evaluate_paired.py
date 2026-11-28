import collections, hashlib, json, re, subprocess, unicodedata
from pathlib import Path
from backend.hybrid.generator import MissionRequest, QuestForgeHybrid
from backend.hybrid.neural_model import load_planner
from backend.hybrid.semantic_planner import classify_type, extract_description_facts, fold
ROOT=Path.cwd(); OUT=ROOT/'artifacts'/'etapa_15_1_2026-11-28'; CKPT=ROOT/'checkpoints'/'hybrid'/'narrative_planner_best_v2.pt'
BASE=[json.loads(x) for x in (OUT/'baseline_generations.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]
engine=QuestForgeHybrid(load_planner(CKPT))
POST=[]
for record in BASE:
    r=record['solicitacao']
    request=MissionRequest(r['tema'],r['tipo'],r['dificuldade'],r.get('descricao',''),r.get('universo',''),r.get('restricoes',''),r['seed'])
    try:
        result=engine.generate_one(request)
        POST.append({'grupo':record['grupo'],'solicitacao':r,'resultado':result,'erro':None})
    except Exception as exc:
        POST.append({'grupo':record['grupo'],'solicitacao':r,'resultado':None,'erro':f'{type(exc).__name__}: {exc}'})
(OUT/'post_generations.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in POST),encoding='utf-8')
def norm(s): return ' '.join(re.findall(r'[a-z0-9]+',fold(str(s))))
def category(record,result):
    req=record['solicitacao']; desc=req.get('descricao','')
    facts=extract_description_facts(desc) if desc else {}
    if facts.get('event_kind') and facts['event_kind']!='unspecified': return facts['event_kind']
    conflict=(result.get('plan') or {}).get('conflict','')
    n=fold(conflict)
    for keys,label in [(("equipamento","placar","painel","uniforme"),"equipamento"),(("contrato","transferencia"),"negociacao"),(("arbitragem","arbitra"),"arbitragem"),(("torcida","manifestacao"),"torcida"),(("lesao","jogadora"),"lesao"),(("mensagem","registro","prova"),"informacao"),(("tempestade","chuva"),"clima"),(("rota","ilha"),"rota"),(("comunidade","recursos"),"disputa"),(("partida","campeonato"),"competicao")]:
        if any(k in n for k in keys): return label
    return 'contexto'
def central_equipment(target):
    n=fold(target)
    return any(w in n.split() for w in ('equipamento','equipamentos','placar','painel','uniforme','uniformes','instrumento','instrumentos'))
def adherence(req,result):
    mode=classify_type(req['tipo'])
    if not mode: return None
    if not result: return False
    obj=fold(result['fields']['OBJETIVO'])
    tests={
      'sabotagem':('sabotar' in obj), 'organizacao':('organizar' in obj or 'preparar' in obj),
      'investigacao':any(v in obj for v in ('investigar','localizar')),
      'protecao':any(v in obj for v in ('proteger','preservar')),
      'exploracao':any(v in obj for v in ('explorar','mapear')),
      'diplomacia':any(v in obj for v in ('negociar','acordo')),
      'resgate':any(v in obj for v in ('resgatar','localizar','conduzir','recuperar')),
    }
    return tests.get(mode, True)
def score(records):
    total=len(records); successes=[x for x in records if x.get('resultado')]
    metric={'pedidos':total,'geracoes_concluidas':len(successes),'falhas':total-len(successes)}
    metric['estrutura_valida']=sum(bool(x['resultado'].get('validation',{}).get('valid')) for x in successes)
    metric['causal_formal_valida']=sum(bool(x['resultado'].get('causal_validation',{}).get('valid')) for x in successes)
    semantic_rows=[x for x in successes if 'semantic_validation' in x['resultado'] and isinstance(x['resultado']['semantic_validation'],dict)]
    metric['semantica_interna_validada_n']=len(semantic_rows)
    metric['semantica_interna_valida']=sum(bool(x['resultado']['semantic_validation'].get('valid')) for x in semantic_rows) if semantic_rows else None
    metric['descricao_preservada_no_contexto']=sum(norm(x['solicitacao'].get('descricao','')) in norm(x['resultado']['fields']['CONTEXTO']) for x in successes if x['solicitacao'].get('descricao'))
    anchored=0; described=0; sem_repeat=[]; targets=[]; conflicts=[]; objectives=[]; titles=[]; frames=[]; action_adh=[]; malformed=0; equipment_mentions=0; equipment_targets=0; warnings=0
    for x in successes:
        req=x['solicitacao']; result=x['resultado']; fields=result['fields']; plan=result['plan']; desc=req.get('descricao','')
        if desc:
            described+=1; facts=extract_description_facts(desc); words={w for w in re.findall(r'[a-z0-9]+',norm(facts.get('object',''))) if len(w)>3 and w not in {'para','sobre','entre','onde'}}
            if words.intersection(set(re.findall(r'[a-z0-9]+',norm(fields['OBJETIVO'])))): anchored+=1
        a=adherence(req,result)
        if a is not None: action_adh.append(a)
        targets.append(norm(plan.get('target',''))); conflicts.append(norm(plan.get('conflict',''))); objectives.append(norm(fields.get('OBJETIVO',''))); titles.append(norm(fields.get('TITULO','')))
        frames.append((result.get('narrative_plan') or {}).get('frame_id'))
        facts=extract_description_facts(desc) if desc else {}
        skeleton='|'.join((plan.get('intent',''),category(x,result),norm(plan.get('target',''))))
        sem_repeat.append(skeleton)
        if central_equipment(plan.get('target','')): equipment_targets+=1
        if central_equipment(' '.join(fields.values())): equipment_mentions+=1
        if re.search(r'\b(?:de o|de a|de os|de as|a o|por o)\b|[.!?][A-Za-zÀ-ÿ]', ' '.join(fields.values())): malformed+=1
        if result.get('context',{}).get('unknown_terms'): warnings+=1
    metric.update({
      'ancoras_da_descricao_em_objetivo':anchored,'pedidos_com_descricao':described,
      'aderencia_tipo_avaliavel':sum(action_adh),'aderencia_tipo_avaliavel_n':len(action_adh),
      'conflitos_distintos':len(set(conflicts)),'objetivos_distintos':len(set(objectives)),
      'alvos_centrais_distintos':len(set(targets)),'titulos_distintos':len(set(titles)),
      'esqueletos_distintos':len(set(sem_repeat)),
      'repeticao_semantica_percentual':round(100*(total-len(set(sem_repeat)))/total,2) if total else 0,
      'alvos_centrais_com_equipamento':equipment_targets,'textos_com_mencao_a_equipamento':equipment_mentions,
      'alertas_de_concordancia_heuristica':malformed,'pedidos_com_aviso_contextual':warnings,
      'quadros_distintos':len(set(f for f in frames if f)),
      'frequencia_alvos_centrais':dict(collections.Counter(targets).most_common(20)),
      'frequencia_conflitos':dict(collections.Counter(conflicts).most_common(20)),
      'frequencia_objetivos':dict(collections.Counter(objectives).most_common(20)),
      'frequencia_titulos':dict(collections.Counter(titles).most_common(20)),
      'frequencia_quadros':dict(collections.Counter(f for f in frames if f)),
    })
    return metric
BASE_N=[{**x,'erro':None} for x in BASE]
for rec in BASE_N:
    # Baseline did not provide this field; the common checks below are computed from identical raw outputs.
    rec['resultado'].pop('semantic_validation',None)
summary={'methodology':{
 'checkpoint_sha256':hashlib.sha256(CKPT.read_bytes()).hexdigest(),
 'baseline_source_commit':json.loads((OUT/'baseline_manifest.json').read_text(encoding='utf-8'))['baseline_code_commit'],
 'pairs':'same 200 serialized inputs/seeds; separate batches of 100 general + 100 football; no reserved split accessed',
 'central_entity':'normalized plan.target (pre-realization)',
 'distinct_conflicts':'normalized plan.conflict exact distinct values',
 'distinct_objectives':'normalized rendered OBJETIVO exact distinct values',
 'skeleton':'plan.intent + event category (description parser for described cases, same lexical categories for frame conflicts) + normalized plan.target',
 'semantic_repetition':'100 * (n - distinct skeletons) / n; failed requests remain in denominator',
 'equipment_central':'target includes equipment/placar/painel/uniforme/instrumento tokens; incidental mention assessed separately',
 'description_anchor':'for described prompts, at least one informative noun from the conservative event parser occurs in objective',
 'type_adherence':'fixed type-to-action lexical rubric applied identically to baseline and current output; unknown type omitted',
 'limitations':'automated lexical criteria are screening signals, not a human semantic judgment'
},'baseline':{},'posterior':{}}
for group in ('geral','futebol'):
  summary['baseline'][group]=score([x for x in BASE_N if x['grupo']==group])
  summary['posterior'][group]=score([x for x in POST if x['grupo']==group])
(OUT/'comparison_metrics.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({g:{'antes':{k:v for k,v in summary['baseline'][g].items() if not k.startswith('frequencia_')},'depois':{k:v for k,v in summary['posterior'][g].items() if not k.startswith('frequencia_')}} for g in ('geral','futebol')},ensure_ascii=False,indent=2))
