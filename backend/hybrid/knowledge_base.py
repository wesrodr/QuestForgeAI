"""Conhecimento narrativo composicional; conteúdo original separado do dataset."""

from __future__ import annotations

import json
from pathlib import Path

VERSION = "questforge-narrative-kb-1.0"

# Esquemas abstratos e componentes independentes: não são missões prontas.
INTENTS = {
    "investigar": {"verb": "investigar", "success": "a causa for identificada e uma evidência verificável for registrada"},
    "localizar": {"verb": "localizar", "success": "o alvo for encontrado e sua posição for confirmada"},
    "recuperar": {"verb": "recuperar", "success": "o recurso for recuperado e entregue em segurança"},
    "proteger": {"verb": "proteger", "success": "as pessoas ameaçadas permanecerem protegidas até a chegada ao destino"},
    "transportar": {"verb": "conduzir", "success": "todo o grupo chegar ao destino em segurança"},
    "reparar": {"verb": "restaurar", "success": "o sistema voltar a funcionar e sua estabilidade for confirmada"},
    "negociar": {"verb": "negociar", "success": "todas as partes aceitarem os termos e o acordo for registrado"},
    "impedir": {"verb": "impedir", "success": "a ameaça for interrompida antes que a consequência prevista ocorra"},
    "explorar": {"verb": "mapear", "success": "a rota for mapeada e o ponto de referência for alcançado"},
    "criar": {"verb": "estabelecer", "success": "o plano for aceito pelas partes e cada etapa puder ser verificada"},
}

OBSTACLES = {
    "investigar": "Os registros são incompletos e duas testemunhas apresentam versões incompatíveis.",
    "localizar": "As pistas terminam em uma área de acesso restrito e o tempo para agir é limitado.",
    "recuperar": "O caminho está bloqueado e o recurso pode ser danificado durante a retirada.",
    "proteger": "A rota está exposta e os recursos disponíveis precisam durar até a chegada.",
    "transportar": "O percurso está parcialmente bloqueado e o grupo precisa avançar sem se separar.",
    "reparar": "A falha tem mais de uma causa possível e uma interrupção pode comprometer o sistema.",
    "negociar": "As partes discordam sobre prioridades e nenhuma aceita um acordo que ignore seus limites.",
    "impedir": "A ameaça já está em curso e as informações disponíveis não revelam todos os seus efeitos.",
    "explorar": "A rota não foi mapeada por completo e as condições podem mudar durante o percurso.",
    "criar": "As partes têm necessidades diferentes e o plano precisa respeitar os limites acordados.",
}

REWARDS = {
    "investigar": "A comunidade reconhece o trabalho e preserva o relat\u00f3rio para consultas futuras.",
    "localizar": "A organiza\u00e7\u00e3o agradece a busca e registra o feito em favor do grupo.",
    "recuperar": "A comunidade concede ao grupo uma recompensa pelo recurso recuperado.",
    "proteger": "As pessoas protegidas oferecem hospitalidade e apoio para a pr\u00f3xima etapa.",
    "transportar": "Os viajantes expressam sua gratid\u00e3o e oferecem hospedagem ao grupo.",
    "reparar": "A comunidade reconhece o servi\u00e7o e registra o grupo como respons\u00e1vel pela restaura\u00e7\u00e3o.",
    "negociar": "As partes reconhecem a media\u00e7\u00e3o e convidam o grupo para futuras negocia\u00e7\u00f5es.",
    "impedir": "A regi\u00e3o reconhece o grupo por evitar os danos previstos.",
    "explorar": "A organiza\u00e7\u00e3o reconhece a descoberta e concede ao grupo prioridade em futuras expedi\u00e7\u00f5es.",
    "criar": "As partes reconhecem o plano e convidam o grupo a acompanhar sua execu\u00e7\u00e3o.",
}
FEATURE_LEXICON = {
    "tecnologia": {"tecnologia", "digital", "rede", "sistema", "robô", "androide", "nave", "reator", "máquina", "cyberpunk", "espacial", "alienígena", "vapor", "steampunk", "futurista", "ficção", "científica"},
    "urbano": {"cidade", "urbano", "rua", "bairro", "metrópole", "corporação", "hospital", "estação", "contemporâneo"},
    "historico": {"medieval", "castelo", "faroeste", "pirata", "pirataria", "mitologia", "grega", "histórica", "antigo", "vapor", "steampunk"},
    "sobrenatural": {"fantasia", "mágico", "magia", "encantado", "terror", "assombrada", "fantasma", "sobrenatural", "mitologia", "maldição", "cósmico", "zumbi"},
    "isolamento": {"isolado", "abandonado", "submarina", "colônia", "ilha", "espaço", "deserto", "subterrâneo"},
    "conflito_social": {"negociação", "diplomacia", "facção", "corporação", "conflito", "acordo", "sociedade", "espionagem", "distopia", "super-heróis"},
    "risco_ambiental": {"catástrofe", "apocalipse", "apocalíptico", "pós-apocalíptico", "submarina", "marítima", "tempestade", "contaminado"},
}

# Snapshot do léxico de atributos usado na execução de treinamento já concluída.
# Inferência usa FEATURE_LEXICON extensível; auditoria/treino usa esta versão congelada.
TRAINING_FEATURE_LEXICON = {
    "tecnologia": {"tecnologia", "digital", "rede", "sistema", "robô", "androide", "nave", "reator", "máquina", "cyberpunk", "espacial", "alienígena", "vapor", "steampunk"},
    "urbano": {"cidade", "urbano", "rua", "bairro", "metrópole", "corporação", "hospital", "estação"},
    "historico": {"medieval", "castelo", "faroeste", "pirata", "pirataria", "mitologia", "grega", "histórica", "antigo", "vapor"},
    "sobrenatural": {"terror", "assombrada", "fantasma", "sobrenatural", "mitologia", "maldição", "cósmico", "zumbi"},
    "isolamento": {"isolado", "abandonado", "submarina", "colônia", "ilha", "espaço", "deserto", "subterrâneo"},
    "conflito_social": {"negociação", "diplomacia", "facção", "corporação", "conflito", "acordo", "sociedade"},
    "risco_ambiental": {"catástrofe", "apocalipse", "pós-apocalíptico", "submarina", "marítima", "tempestade", "contaminado"},
}

KNOWN_TYPE_TERMS = {
    "exploração", "combate", "investigação", "sobrevivência", "diplomacia", "resgate", "escolta",
    "sabotagem", "fuga", "negociação", "coleta", "infiltração", "defesa", "evacuação",
    "reconstrução", "salvamento", "contenção", "mediação", "rastreamento", "espionagem", "busca",
    "proteger", "investigar", "recuperar", "negociar", "reparar", "escoltar", "transportar",
    "proteção", "protecao", "organização", "organizacao", "organizar", "mistério", "misterio",
    "análise", "tática", "tatica", "análise tática", "analise tatica", "cartografia", "mapeamento",
    "sabotar", "infiltrar", "rastrear", "mediar", "escapar", "defender", "evacuar", "explorar", "composta",
}

CONCEPTS = [
    {"id": "goal:discover", "kind": "goal", "attributes": ["causal", "evidence"]},
    {"id": "goal:recover", "kind": "goal", "attributes": ["resource", "delivery"]},
    {"id": "goal:protect", "kind": "goal", "attributes": ["entity", "safety"]},
    {"id": "goal:restore", "kind": "goal", "attributes": ["system", "function"]},
    {"id": "goal:agreement", "kind": "goal", "attributes": ["parties", "terms"]},
    {"id": "obstacle:uncertainty", "kind": "obstacle", "attributes": ["information", "contradiction"]},
    {"id": "obstacle:access", "kind": "obstacle", "attributes": ["route", "restriction"]},
    {"id": "obstacle:time", "kind": "obstacle", "attributes": ["deadline", "risk"]},
    {"id": "reward:access", "kind": "reward", "attributes": ["utility", "follow_up"]},
    {"id": "reward:recognition", "kind": "reward", "attributes": ["social", "reputation"]},
]

RELATIONS = [
    {"from": "conflict", "to": "objective", "relation": "motivates"},
    {"from": "objective", "to": "obstacle", "relation": "is_constrained_by"},
    {"from": "objective", "to": "success", "relation": "is_verified_by"},
    {"from": "success", "to": "reward", "relation": "unlocks"},
    {"from": "setting", "to": "entities", "relation": "must_be_compatible_with"},
]


def export_knowledge(path: Path) -> None:
    payload = {"version": VERSION, "origin": "componentes narrativos originais do QuestForgeAI; esquemas abstratos não são registros completos", "intents": INTENTS, "obstacles": OBSTACLES, "rewards": REWARDS, "features": {k: sorted(v) for k, v in FEATURE_LEXICON.items()}, "concepts": CONCEPTS, "relations": RELATIONS}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
