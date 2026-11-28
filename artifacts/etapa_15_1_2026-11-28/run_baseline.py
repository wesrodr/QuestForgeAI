import hashlib, json, subprocess
from pathlib import Path
from backend.hybrid.generator import MissionRequest, QuestForgeHybrid
from backend.hybrid.neural_model import load_planner
ROOT=Path.cwd(); OUT=ROOT/'artifacts'/'etapa_15_1_2026-11-28'; CHECKPOINT=ROOT/'checkpoints'/'hybrid'/'narrative_planner_best_v2.pt'
engine=QuestForgeHybrid(load_planner(CHECKPOINT))
def req_record(group, theme, kind, difficulty, description, universe, constraints, seed):
    request=MissionRequest(theme,kind,difficulty,description,universe,constraints,seed)
    result=engine.generate_one(request)
    return {'grupo':group,'solicitacao':{'tema':theme,'tipo':kind,'dificuldade':difficulty,'descricao':description,'universo':universe,'restricoes':constraints,'seed':seed},'resultado':result}
scenarios=[
('Corredor','Proteção','Ao correr, o corredor encontrou um corpo','',''),
('Futebol','Investigação','Um jogador desapareceu antes da partida.','',''),
('Hospital','Resgate','Uma falha elétrica interrompeu equipamentos essenciais.','',''),
('Escola','Mistério','Um estudante encontrou uma mensagem escondida.','',''),
('Pirataria','Exploração','Uma embarcação encontrou uma ilha desconhecida.','',''),
('Cyberpunk','Investigação','Um dispositivo roubado contém informações secretas.','',''),
('Festival','Organização','Uma tempestade ameaça cancelar o evento.','',''),
('Civilização submarina','Diplomacia','Duas comunidades disputam recursos.','Cidade submarina alimentada por cristais de energia.','Preservar o abastecimento de ambas as comunidades.'),
('Universo original: arquipélago orbital','Cartografia de anomalias','Duas estações disputam o acesso a uma rota orbital desconhecida.','Arquipélago de plataformas orbitais ligado por elevadores de carga.','Não iniciar confronto armado; preservar a rota de abastecimento.'),
('Faroeste fantástico','Exploração','','',''),
]
records=[]
for si,(theme,kind,desc,universe,constraints) in enumerate(scenarios):
    for j in range(10):
        difficulty=('Fácil','Média','Difícil')[(si+j)%3]
        seed=15015+si*100+j
        records.append(req_record('geral',theme,kind,difficulty,desc,universe,constraints,seed))
for ti,kind in enumerate(('Sabotagem','Investigação','Proteção','Organização','Exploração','Diplomacia','Mistério','Resgate','Análise tática','Tipo personalizado: intriga de vestiário')):
    for j in range(10):
        descs=(['','']*5) if j%2==0 else ['O treinador recebeu uma proposta secreta antes do clássico.','Duas jogadoras rivais discutem uma transferência decisiva.','A capitã encontrou um bilhete anônimo no vestiário.','Um árbitro foi pressionado antes da final.','A torcida planeja uma manifestação pacífica.','O clube precisa negociar a renovação de um contrato.','Uma lesão inesperada altera a escalação.','Um dirigente ocultou os critérios de seleção.','Uma estratégia confidencial foi compartilhada sem autorização.','O campeonato pode ser adiado por uma disputa entre clubes.']
        desc=descs[(ti+j)%len(descs)]
        difficulty=('Fácil','Média','Difícil')[(ti+j)%3]
        seed=25015+ti*100+j
        records.append(req_record('futebol', 'Futebol',kind,difficulty,desc,'','',seed))
path=OUT/'baseline_generations.jsonl'
path.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in records),encoding='utf-8')
hashes={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in ['backend/hybrid/generator.py','backend/hybrid/world_knowledge.py','backend/hybrid/knowledge_base.py','backend/hybrid/neural_model.py','checkpoints/hybrid/narrative_planner_best_v2.pt']}
try: commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
except Exception: commit=None
meta={'baseline_code_commit':commit,'source_hashes':hashes,'checkpoint_sha256':hashes['checkpoints/hybrid/narrative_planner_best_v2.pt'],'count':len(records),'general_count':sum(x['grupo']=='geral' for x in records),'football_count':sum(x['grupo']=='futebol' for x in records),'seed_policy':'seeds determinísticas declaradas por solicitação','request_count_includes_failures':True,'generation_errors':[],'baseline_artifact':str(path.relative_to(ROOT))}
(OUT/'baseline_manifest.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(meta,ensure_ascii=False,indent=2))
