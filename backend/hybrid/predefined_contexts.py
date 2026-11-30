"""Contextos narrativos estruturados compartilhados pela API e pelo planejador."""

from __future__ import annotations

from copy import deepcopy


# São premissas, não missões prontas. subject/object/event_kind permitem ao
# planejador relacionar os fatos com a intenção, dificuldade e seed solicitadas.
_RAW = {
    "Fantasia": [
        ("floresta-criaturas", "Floresta encantada com criaturas míticas", "A floresta encantada abriga criaturas míticas", "state", "criaturas míticas", "floresta encantada", "floresta encantada", "habitam", "sobrenatural"),
        ("reino-maldicao", "Reino ameaçado por uma maldição", "Uma maldição ameaça o reino", "threat", "maldição", "reino", "reino", "ameaça", "sobrenatural conflito_social"),
        ("ruinas-magicas", "Ru\u00ednas de uma civiliza\u00e7\u00e3o m\u00e1gica", "Exploradores encontraram ru\u00ednas antigas e localizaram inscri\u00e7\u00f5es arcanas", "discovery", "exploradores", "inscri\u00e7\u00f5es arcanas", "ru\u00ednas", "encontraram", "sobrenatural historico"),
        ("conflito-magos", "Conflito entre magos", "Magos rivais disputam o controle das práticas mágicas", "dispute", "magos rivais", "controle das práticas mágicas", "círculo mágico", "disputam", "sobrenatural conflito_social"),
        ("montanhas-anoes", "Montanhas habitadas por anões", "Anões habitam passagens nas montanhas", "state", "anões", "passagens nas montanhas", "montanhas", "habitam", "historico"),
        ("aldeia-dragoes", "Aldeia ameaçada por dragões", "Dragões ameaçam uma aldeia", "threat", "dragões", "aldeia", "aldeia", "ameaçam", "sobrenatural risco_ambiental"),
        ("artefato-desaparecido", "Artefato mágico desaparecido", "Um artefato mágico desapareceu", "missing", "artefato mágico", "artefato mágico", "santuário", "desapareceu", "sobrenatural investigação"),
        ("portal-dimensional", "Portal para outra dimens\u00e3o", "Um portal para outra dimens\u00e3o foi aberto, e a passagem inst\u00e1vel come\u00e7ou a alterar o entorno", "discovery", "guardi\u00f5es", "passagem inst\u00e1vel", "limiar dimensional", "foi aberto", "sobrenatural risco_ambiental"),
    ],
    "Medieval": [
        ("sucessao-trono", "Disputa pela sucess\u00e3o do trono", "Casas rivais disputam a sucess\u00e3o do trono e reivindicam o direito \u00e0 coroa", "dispute", "casas rivais", "direito \u00e0 coroa", "corte", "disputam", "historico conflito_social"),
        ("castelo-cercado", "Castelo cercado por inimigos", "Um exército inimigo cerca o castelo", "threat", "exército inimigo", "castelo", "castelo", "cerca", "historico risco_ambiental"),
        ("vilarejo-saqueadores", "Vilarejo ameaçado por saqueadores", "Saqueadores ameaçam um vilarejo", "threat", "saqueadores", "vilarejo", "vilarejo", "ameaçam", "historico conflito_social"),
        ("corte-desaparecimento", "Desaparecimento de um membro da corte", "Um membro da corte desapareceu", "missing", "membro da corte", "membro da corte", "corte", "desapareceu", "historico investigação"),
        ("conflito-reinos", "Conflito entre reinos", "Dois reinos disputam o controle de uma região", "dispute", "dois reinos", "controle de uma região", "fronteira", "disputam", "historico conflito_social"),
        ("caravana-desaparecida", "Caravana comercial desaparecida", "Uma caravana comercial desapareceu na rota", "missing", "caravana comercial", "caravana comercial", "rota comercial", "desapareceu", "historico risco_ambiental"),
        ("conspiracao-nobres", "Conspiração entre nobres", "Nobres articulam uma conspiração na corte", "content", "nobres", "conspiração", "corte", "articulam", "historico conflito_social"),
        ("fortaleza-abandonada", "Fortaleza abandonada", "Exploradores encontraram uma fortaleza abandonada e registraram o sal\u00e3o interno sem ocupantes", "discovery", "exploradores", "sal\u00e3o interno", "fortaleza", "encontraram", "historico isolamento"),
    ],
    "Ficção científica": [
        ("planeta-desconhecido", "Planeta desconhecido", "Uma expedi\u00e7\u00e3o chegou a um planeta desconhecido e detectou sinais de vida", "discovery", "expedi\u00e7\u00e3o", "sinais de vida", "planeta", "chegou", "tecnologia explora\u00e7\u00e3o"),
        ("estacao-abandonada", "Estação espacial abandonada", "Uma estação espacial foi encontrada sem tripulação", "discovery", "equipe de exploração", "estação espacial", "órbita", "foi encontrada", "tecnologia isolamento"),
        ("contato-alienigena", "Contato com civilização alienígena", "Uma transmissão iniciou contato com uma civilização alienígena", "discovery", "equipe de comunicação", "civilização alienígena", "canal de comunicação", "iniciou contato", "tecnologia conflito_social"),
        ("nave-desaparecida", "Nave espacial desaparecida", "Uma nave espacial desapareceu durante a viagem", "missing", "nave espacial", "nave espacial", "rota orbital", "desapareceu", "tecnologia isolamento"),
        ("anomalia-cosmica", "Anomalia c\u00f3smica", "Uma anomalia c\u00f3smica emite pulsos de energia e altera as leituras da regi\u00e3o", "alteration", "pulsos de energia", "leituras da regi\u00e3o", "regi\u00e3o c\u00f3smica", "emite", "tecnologia risco_ambiental"),
        ("experimento-descontrole", "Experimento científico fora de controle", "Um experimento científico saiu de controle", "failure", "equipe científica", "experimento científico", "laboratório", "saiu de controle", "tecnologia risco_ambiental"),
        ("colonia-ameacada", "Colônia interplanetária ameaçada", "Uma colônia interplanetária enfrenta uma ameaça externa", "threat", "ameaça externa", "colônia interplanetária", "colônia", "ameaça", "tecnologia risco_ambiental"),
        ("lua-distante", "Expedição a uma lua distante", "Uma expedição partiu para uma lua distante", "exploration", "expedição", "lua distante", "lua", "partiu", "tecnologia exploração"),
    ],
    "Futurista": [
        ("rebeliao-robos", "Rebelião de robôs", "Robôs se rebelaram contra seus criadores", "rebellion", "robôs", "criadores", "complexo tecnológico", "se rebelaram", "tecnologia conflito_social"),
        ("megacorporacao-corrupta", "Megacorporação corrupta", "Uma megacorporação manipula decisões públicas", "control", "megacorporação", "decisões públicas", "centro urbano", "manipula", "tecnologia urbano conflito_social"),
        ("cidade-cyberpunk", "Cidade cyberpunk", "Uma cidade cyberpunk enfrenta disputas entre grupos locais", "dispute", "grupos locais", "influência nos bairros", "cidade", "disputam", "tecnologia urbano conflito_social"),
        ("ia-descontrolada", "Inteligência artificial descontrolada", "Uma inteligência artificial passou a controlar serviços da cidade", "control", "inteligência artificial", "serviços da cidade", "cidade", "controla", "tecnologia urbano"),
        ("rede-comprometida", "Rede digital comprometida", "Uma rede digital foi comprometida e expôs seus usuários", "failure", "equipe técnica", "rede digital", "infraestrutura digital", "foi comprometida", "tecnologia urbano"),
        ("distrito-abandonado", "Distrito tecnológico abandonado", "Um distrito tecnológico foi abandonado após uma evacuação", "isolation", "moradores", "distrito tecnológico", "distrito", "foi abandonado", "tecnologia urbano isolamento"),
        ("humanos-androides", "Conflito entre humanos e androides", "Humanos e androides disputam direitos e responsabilidades", "dispute", "humanos e androides", "direitos e responsabilidades", "zona de convivência", "disputam", "tecnologia conflito_social"),
        ("tecnologia-roubada", "Tecnologia experimental roubada", "Uma tecnologia experimental foi roubada", "missing", "equipe de pesquisa", "tecnologia experimental", "centro de pesquisa", "foi roubada", "tecnologia investigação"),
    ],
}


def _entry(row: tuple[str, ...]) -> dict:
    identifier, label, event, kind, subject, obj, place, verb, feature_text = row
    return {
        "id": identifier,
        "label": label,
        "setting": place,
        "event": event,
        "event_kind": kind,
        "subject": subject,
        "object": obj,
        "place": place,
        "verb": verb,
        "state": "em tensão" if kind == "state" else "",
        "features": feature_text.split(),
        "causal_relation": {"cause": event, "affected": obj, "response_scope": kind},
        "compatible_intentions": ["investigar", "localizar", "recuperar", "proteger", "transportar", "negociar", "impedir", "explorar", "criar"],
    }


CONTEXTS_BY_THEME = {theme: tuple(_entry(row) for row in rows) for theme, rows in _RAW.items()}
CONTEXT_BY_ID = {entry["id"]: (theme, entry) for theme, entries in CONTEXTS_BY_THEME.items() for entry in entries}


def context_for(theme: str, context_id: str | None) -> dict | None:
    if context_id is None:
        return None
    resolved = CONTEXT_BY_ID.get(context_id)
    if not resolved or resolved[0] != theme:
        raise ValueError("O contexto selecionado não existe ou não é compatível com o tema.")
    return deepcopy(resolved[1])


def public_contexts() -> dict[str, list[dict[str, str]]]:
    return {theme: [{"id": entry["id"], "label": entry["label"]} for entry in entries]
            for theme, entries in CONTEXTS_BY_THEME.items()}
