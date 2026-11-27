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
    "investigar": "A comunidade recebe um relatório verificável e acesso às evidências reunidas.",
    "localizar": "O grupo recebe os recursos necessários para retirar o alvo com segurança.",
    "recuperar": "O grupo recebe uma parte do recurso recuperado e reconhecimento pelo serviço.",
    "proteger": "Os protegidos oferecem apoio e abrigo durante a próxima etapa da jornada.",
    "transportar": "O grupo recebe suprimentos para continuar a viagem e gratidão dos viajantes.",
    "reparar": "O acesso ao sistema restaurado é concedido junto com recursos de manutenção.",
    "negociar": "As partes formalizam o acordo e concedem ao grupo acesso aos recursos combinados.",
    "impedir": "A região fica protegida da consequência imediata e o grupo recebe reconhecimento público.",
    "explorar": "O mapa produzido é compartilhado com o grupo junto com equipamento de viagem.",
    "criar": "As partes disponibilizam os meios acordados para executar e acompanhar o plano.",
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
