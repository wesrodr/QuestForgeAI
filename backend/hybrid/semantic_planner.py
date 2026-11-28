"""Planejamento contextual e diversificação causal, sem estado global de sessão."""

from __future__ import annotations

import random
import re
import unicodedata

from backend.hybrid.constraints import NarrativePlan
from backend.hybrid.knowledge_base import INTENTS
from backend.hybrid.world_knowledge import match_domains


def fold(value: str) -> str:
    value = unicodedata.normalize("NFD", value.casefold())
    return "".join(ch for ch in value if unicodedata.category(ch) != "Mn")


def classify_type(mission_type: str) -> str | None:
    """Recognize an action requested by the type label without closing the vocabulary."""
    value = fold(mission_type)
    rules = (
        ("sabot", "sabotagem"), ("organiz", "organizacao"),
        ("mister", "investigacao"), ("investig", "investigacao"),
        ("protec", "protecao"), ("defesa", "protecao"), ("resgat", "resgate"),
        ("explor", "exploracao"), ("cartograf", "exploracao"), ("mape", "exploracao"),
        ("diploma", "diplomacia"), ("negocia", "diplomacia"), ("mediac", "diplomacia"),
        ("analise", "investigacao"), ("rastrea", "investigacao"),
    )
    return next((action for token, action in rules if token in value), None)


def extract_description_facts(description: str) -> dict:
    """Extract conservative, linked anchors while retaining the user's raw text."""
    raw = " ".join(description.strip().split()).rstrip(" .")
    text = fold(raw)

    def value(match, name):
        start, end = match.span(name)
        return raw[start:end].strip()

    def trim(value):
        normalized = fold(value)
        prefix = re.split(r"\s+(?:antes|durante|depois|apos|horas|quando|enquanto|porque|em seguida)\b", normalized, maxsplit=1, flags=re.IGNORECASE)[0]
        return value[:len(prefix)].strip(" ,")

    found = re.search(
        r"(?P<subject>(?:o|a|os|as|um|uma)\s+[^,.;!?]+?)\s+"
        r"(?P<verb>encontrou|encontraram|descobriu|descobriram|achou|acharam|localizou|localizaram)\s+"
        r"(?P<object>[^,.;!?]+)", text, re.IGNORECASE,
    )
    if found:
        subject, obj = value(found, "subject"), trim(value(found, "object"))
        return {"raw": raw, "subject": subject, "object": obj, "verb": found.group("verb"),
                "event_kind": "discovery", "place": "", "anchors": [subject, obj]}

    returned = re.search(
        r"(?P<subject>(?:o|a|os|as|um|uma)\s+[^,.;!?]+?)\s+nao\s+retornou\s+(?:ao|a|para o|para a)\s+"
        r"(?P<object>[^,.;!?]+)", text, re.IGNORECASE,
    )
    if returned:
        subject, place = value(returned, "subject"), trim(value(returned, "object"))
        return {"raw": raw, "subject": subject, "object": place, "verb": "nao retornou",
                "event_kind": "missing", "place": place, "anchors": [subject, place]}

    lost = re.search(
        r"(?P<subject>(?:o|a|os|as|um|uma)\s+[^,.;!?]+?)\s+(?P<verb>perdeu|perderam|perde)\s+"
        r"(?P<object>[^,.;!?]+)", text, re.IGNORECASE,
    )
    if lost:
        subject, obj = value(lost, "subject"), trim(value(lost, "object"))
        return {"raw": raw, "subject": subject, "object": obj, "verb": lost.group("verb"),
                "event_kind": "missing", "place": "", "anchors": [subject, obj]}

    pressure = re.search(
        r"(?P<subject>[^,.;!?]+?)\s+(?P<verb>tentam?|planejam?)\s+"
        r"(?P<action>pressionar|cancelar|interromper|impedir)\s+(?P<object>[^,.;!?]+)",
        text, re.IGNORECASE,
    )
    if pressure:
        subject, obj = trim(value(pressure, "subject")), trim(value(pressure, "object"))
        verb = f"{pressure.group('verb')} {pressure.group('action')}"
        return {"raw": raw, "subject": subject, "object": obj, "verb": verb,
                "event_kind": "threat", "place": "", "anchors": [subject, obj]}

    dispute = re.search(
        r"(?P<subject>[^,.;!?]+?)\s+(?P<verb>reivindicam|reivindica|disputam|disputa|discordam sobre|discorda sobre|contestam|contesta)\s+(?P<object>[^,.;!?]+)",
        text, re.IGNORECASE,
    )
    if dispute:
        subject, obj = trim(value(dispute, "subject")), trim(value(dispute, "object"))
        return {"raw": raw, "subject": subject, "object": obj, "verb": dispute.group("verb"),
                "event_kind": "dispute", "place": "", "anchors": [subject, obj]}

    passive = re.search(
        r"(?P<subject>(?:o|a|os|as|um|uma)\s+[^,.;!?]+?)\s+foi\s+(?P<verb>substituida|alterada|trocada|removida|retirada|deslocada|danificada)",
        text, re.IGNORECASE,
    )
    if passive:
        subject = value(passive, "subject")
        return {"raw": raw, "subject": subject, "object": subject, "verb": passive.group("verb"),
                "event_kind": "alteration", "place": "", "anchors": [subject]}

    missing = re.search(
        r"(?P<subject>(?:o|a|os|as|um|uma)\s+[^,.;!?]+?)\s+(?:desapareceu|sumiu|nao\s+chegou|perdeu\s+contato)",
        text, re.IGNORECASE,
    )
    if missing:
        subject = value(missing, "subject")
        return {"raw": raw, "subject": subject, "object": subject, "verb": "desapareceu",
                "event_kind": "missing", "place": "", "anchors": [subject]}

    active = re.search(
        r"(?P<subject>(?:o|a|os|as|um|uma)\s+[^,.;!?]+?)\s+"
        r"(?P<verb>interrompeu|danificou|bloqueou|alterou|ameaca|ameacou|disputam|contestam|roubou|vazou|falhou|parou|contem|possui|guarda|armazena|carrega|registrou)\s+"
        r"(?P<object>[^,.;!?]+)", text, re.IGNORECASE,
    )
    if active:
        subject, obj = value(active, "subject"), trim(value(active, "object"))
        verb = active.group("verb")
        kind = ("failure" if verb in {"interrompeu", "falhou", "parou"} else
                "threat" if verb in {"ameaca", "ameacou"} else
                "dispute" if verb in {"disputam", "contestam"} else
                "theft" if verb == "roubou" else
                "content" if verb in {"contem", "possui", "guarda", "armazena", "carrega"} else "alteration")
        return {"raw": raw, "subject": subject, "object": obj, "verb": verb,
                "event_kind": kind, "place": "", "anchors": [subject, obj]}

    anchors = [m.group(0) for m in re.finditer(r"\b(?:o|a|os|as|um|uma)\s+[\w]+(?:\s+[\w]+){0,2}", raw, re.IGNORECASE)]
    return {"raw": raw, "subject": "", "object": anchors[-1] if anchors else "",
            "verb": "", "event_kind": "unspecified", "place": "", "anchors": anchors}


def _domain_for_request(theme: str, universe: str, knowledge: dict) -> dict | None:
    # Explicit universe is a stronger signal than the broad theme label. Description,
    # type, and restrictions are intentionally excluded: they cannot select a setting.
    domains = knowledge.get("domains", [])
    for text in (universe.strip(), theme.strip()):
        if text:
            matches = match_domains(text, knowledge)
            if matches:
                ids = {item["id"] for item in matches}
                return next((domain for domain in domains if domain["id"] in ids), None)
    return None


def _without_article(value: str) -> str:
    return re.sub(r"^(?:o|a|os|as|um|uma)\s+", "", value.strip(), flags=re.IGNORECASE)


def _definite(value: str) -> str:
    value = re.sub(r"^(um|uma|uns|umas)\s+", lambda match: {"um":"o", "uma":"a", "uns":"os", "umas":"as"}[match.group(1).casefold()] + " ", value.strip(), flags=re.IGNORECASE)
    return _noun_phrase(value)


def _noun_phrase(value: str) -> str:
    value = value.strip()
    if re.match(r"^(?:o|a|os|as|um|uma|uns|umas)\s+", value, re.IGNORECASE):
        return value
    first = value.split()[0].casefold() if value.split() else ""
    feminine = first.endswith(("a", "as", "ção", "ções", "são", "sões", "dade", "dades", "gem", "gens", "ência", "ências", "ura", "ice", "ices", "agem", "agens"))
    if first in {"mapa", "sistema", "clima", "problema", "programa"}:
        feminine = False
    plural = first.endswith("s")
    article = ("as" if feminine else "os") if plural else ("a" if feminine else "o")
    return f"{article} {value}"


def _contract(value: str) -> str:
    for old, new in (("de o ", "do "), ("de a ", "da "), ("de os ", "dos "), ("de as ", "das "),
                     ("em o ", "no "), ("em a ", "na "), ("em os ", "nos "), ("em as ", "nas ")):
        value = re.sub(re.escape(old), new, value, flags=re.IGNORECASE)
    return value


def _sentence(value: str) -> str:
    value = value.strip().rstrip(" .")
    return value[:1].upper() + value[1:] + "." if value else ""


def _lower_first(value: str) -> str:
    return value[:1].lower() + value[1:] if value else value


def _event_target(intent: str, facts: dict, frame: dict | None, action_mode: str, theme: str, universe: str) -> str:
    subject = facts.get("subject", "")
    obj = facts.get("object", "")
    kind = facts.get("event_kind", "unspecified")
    if action_mode == "sabotagem":
        if facts.get("event_kind") == "threat" and facts.get("verb") and obj:
            action = facts["verb"].split()[-1]
            return f"a tentativa de {action} {obj}"
        if frame and frame.get("opponent_objective"):
            return frame["opponent_objective"]
        if frame:
            return f"plano competitivo ligado a {frame.get('entity', 'um objetivo do cenário')}"
        return f"plano do grupo adversário relacionado a {obj or 'seu objetivo no cenário'}"
    if action_mode == "resgate" and kind == "failure":
        return _contract(f"pessoas afetadas pela interrupção de {_definite(obj or 'um sistema essencial')}")
    if action_mode == "resgate" and kind == "missing":
        return _lower_first(subject or obj or "pessoa desaparecida")
    if facts.get("raw"):
        if intent == "investigar":
            if kind == "discovery": return _contract(f"circunstâncias da descoberta de {_definite(obj)}")
            if kind == "missing" and facts.get("verb") in {"perdeu", "perderam", "perde"}:
                return _contract(f"circunstâncias da perda de {_definite(obj or subject)}")
            if kind == "missing": return _contract(f"último paradeiro de {_definite(subject or obj)}")
            if kind == "failure": return _contract(f"causa da interrupção de {_definite(obj)}")
            if kind == "content": return _contract(f"origem de {_definite(obj)} contidas em {_definite(subject)}")
            return f"origem do acontecimento envolvendo {_without_article(obj or subject or 'a situação')}"
        if intent == "localizar":
            missing_target = obj if kind == "missing" and facts.get("verb") in {"perdeu", "perderam", "perde"} else subject
            return _lower_first(missing_target) if kind == "missing" else _lower_first(obj or subject or "local relacionado ao acontecimento")
        if intent == "recuperar":
            return (obj if facts.get("verb") in {"perdeu", "perderam", "perde"} else subject) or obj or "elemento relacionado ao acontecimento"
        if intent == "proteger":
            if kind == "discovery" and subject:
                return subject
            return subject or obj or "pessoas diretamente envolvidas"
        if intent == "transportar": return subject or obj or "pessoas diretamente envolvidas"
        if intent == "reparar": return obj or subject or "sistema afetado pelo acontecimento"
        if intent == "negociar": return f"um acordo sobre {obj or 'a situação descrita'}"
        if intent == "impedir":
            if kind == "threat" and fold(obj).startswith("cancelar "):
                cancelled = _definite(re.sub(r"^cancelar\s+", "", obj, flags=re.IGNORECASE))
                return _contract(f"cancelamento de {cancelled}")
            if kind == "threat": return f"consequência ameaçada para {obj or 'a situação descrita'}"
            return f"agravamento do acontecimento envolvendo {obj or subject or 'a situação descrita'}"
        if intent == "criar" and kind == "threat" and fold(obj).startswith("cancelar "):
            cancelled = _lower_first(_definite(re.sub(r"^cancelar\s+", "", obj, flags=re.IGNORECASE)))
            return f"um plano de contingência para manter {cancelled} apesar da ameaça"
        if intent == "explorar": return _noun_phrase(facts.get("place") or f"local relacionado a {obj or subject or 'ao acontecimento'}")
        if intent == "criar": return f"um plano de resposta para {obj or subject or 'a situação descrita'}"
    if frame:
        entity = frame.get("entity", "a situação")
        if intent == "investigar": return _contract(f"circunstâncias de {_noun_phrase(entity)}")
        if intent == "localizar": return _noun_phrase(frame.get("missing_entity") or f"registros relacionados a {entity}")
        if intent == "recuperar": return _noun_phrase(entity)
        if intent == "proteger": return _noun_phrase(frame.get("people_at_risk") or frame.get("role", "pessoas envolvidas"))
        if intent == "transportar": return _noun_phrase(frame.get("people_at_risk") or frame.get("role", "grupo envolvido"))
        if intent == "reparar": return _noun_phrase(frame.get("system", entity))
        if intent == "negociar": return f"um acordo sobre {_noun_phrase(entity)}"
        if intent == "impedir": return frame.get("consequence", "consequência do conflito")
        if intent == "explorar": return _noun_phrase(frame.get("place", "local relacionado ao conflito"))
        if intent == "criar": return f"um plano para {_noun_phrase(frame.get('issue', entity))}"
    setting = universe.strip() or theme.strip()
    neutral_targets = {
        "investigar": f"informações verificáveis sobre o cenário de {setting}",
        "localizar": f"local indicado pelos participantes no cenário de {setting}",
        "recuperar": f"recurso especificado pelos participantes no cenário de {setting}",
        "proteger": f"pessoas e locais definidos pelos participantes no cenário de {setting}",
        "transportar": f"grupo definido pelos participantes no cenário de {setting}",
        "reparar": f"sistema indicado pelos participantes no cenário de {setting}",
        "negociar": f"um acordo sobre a atividade definida pelos participantes em {setting}",
        "impedir": f"risco identificado pelos participantes no cenário de {setting}",
        "explorar": f"rota definida pelos participantes no cenário de {setting}",
        "criar": f"um objetivo definido pelos participantes no cenário de {setting}",
    }
    return neutral_targets[intent]


def _obstacle(intent: str, facts: dict, frame: dict | None) -> str:
    if frame:
        return frame["obstacle"]
    entity = _definite(_lower_first(facts.get("object") or facts.get("subject") or "a situação descrita"))
    if facts.get("event_kind") == "failure" and intent in {"localizar", "recuperar", "transportar"}:
        return "A equipe ainda não confirmou quais pessoas foram afetadas, e os cuidados essenciais precisam continuar durante a operação."
    if intent == "criar" and facts.get("event_kind") == "threat" and fold(entity).startswith("cancelar "):
        cancelled = _contract(_definite(re.sub(r"^cancelar\s+", "", entity, flags=re.IGNORECASE)))
        return f"As equipes ainda não concordaram sobre uma alternativa para manter {cancelled} apesar da ameaça."
    if not facts.get("raw"):
        return "Não foram informados participantes ou locais específicos; a equipe precisa defini-los antes de executar a tarefa."
    options = {
        "investigar": f"Os registros sobre {entity} estão incompletos e ainda precisam ser confrontados.",
        "localizar": f"Os últimos registros sobre {entity} são incompletos e indicam locais diferentes.",
        "recuperar": f"O acesso a {entity} está restrito e a retirada precisa evitar danos.",
        "proteger": f"As condições em torno de {entity} ainda não foram esclarecidas e exigem uma distância segura.",
        "transportar": f"A rota de transporte relacionada a {entity} ainda não foi confirmada como segura.",
        "reparar": f"A origem da falha relacionada a {entity} não foi isolada.",
        "negociar": f"As partes envolvidas discordam sobre {entity} e ainda não aceitaram uma proposta comum.",
        "impedir": f"A situação envolvendo {entity} continua em andamento e seus efeitos ainda não são conhecidos.",
        "explorar": f"O acesso ao local relacionado a {entity} não foi verificado por completo.",
        "criar": f"As pessoas envolvidas ainda não concordaram sobre como responder a {entity}.",
    }
    return options[intent]


def _reward(intent: str, frame: dict | None, facts: dict) -> str:
    if not frame and not facts.get("raw"):
        generic = {
            "investigar":"o relatório verificado é entregue ao solicitante da missão",
            "localizar":"a localização confirmada é comunicada às partes envolvidas",
            "recuperar":"o recurso especificado é devolvido em segurança ao grupo responsável",
            "proteger":"as pessoas protegidas confirmam a segurança e oferecem apoio ao grupo",
            "transportar":"o grupo transportado confirma a chegada em segurança",
            "reparar":"o sistema é testado e liberado para uso após a verificação",
            "negociar":"as partes registram o acordo e acompanham sua execução",
            "impedir":"as partes confirmam que o risco identificado foi interrompido",
            "explorar":"a rota documentada é compartilhada com as partes envolvidas",
            "criar":"as partes aprovam o plano e confirmam suas etapas",
        }
        return generic[intent]
    reward_entity = facts.get("subject") if facts.get("event_kind") == "missing" and facts.get("verb") == "nao retornou" else facts.get("object")
    entity = _noun_phrase((frame or {}).get("entity") or _lower_first(reward_entity or "resultado da missão"))
    if facts.get("event_kind") == "discovery" and intent == "proteger":
        return "a equipe responsável reconhece a atuação do grupo e garante apoio à pessoa protegida"
    rewards = {
        "investigar": f"as evidências verificadas sobre {entity} são registradas e disponibilizadas às partes envolvidas",
        "localizar": f"a confirmação sobre {entity} é transmitida às pessoas que aguardavam a informação",
        "recuperar": f"a entrega segura de {entity} é registrada e o grupo recebe apoio para a próxima etapa",
        "proteger": f"as pessoas protegidas confirmam a segurança e oferecem apoio ao grupo",
        "transportar": f"o grupo transportado confirma a chegada em segurança e oferece apoio à equipe",
        "reparar": f"a equipe responsável confirma a estabilidade e pode retomar as atividades",
        "negociar": f"as partes registram o acordo sobre {entity} e convidam o grupo a acompanhar sua execução",
        "impedir": f"as pessoas afetadas reconhecem que a consequência envolvendo {entity} foi evitada",
        "explorar": f"a equipe recebe crédito pela rota documentada até {entity} e pode compartilhar a descoberta",
        "criar": "as pessoas envolvidas aprovam o plano de resposta e liberam os recursos previstos para executá-lo",
    }
    return rewards[intent]


def build_semantic_plan(*, theme: str, mission_type: str, difficulty: str, description: str,
                        universe: str, constraints: str, intent: str, rng: random.Random,
                        knowledge: dict, features: tuple[str, ...] = (),
                        excluded_frame_ids: set[str] | None = None) -> dict:
    """Compose a plan from user facts or one coherent knowledge-base frame."""
    facts = extract_description_facts(description)
    domain = _domain_for_request(theme, universe, knowledge)
    frames = list((domain or {}).get("story_frames", []))
    excluded = excluded_frame_ids or set()
    available = [frame for frame in frames if frame["id"] not in excluded]
    frame = rng.choice(available or frames) if frames and not facts["raw"] else None
    action_mode = classify_type(mission_type) or "acao_neural"
    if action_mode == "sabotagem":
        intent = "impedir"  # Existing v2 label is retained; the narrative perspective is explicit below.
    elif action_mode == "organizacao":
        intent = "criar"
    elif action_mode == "investigacao" and intent not in {"investigar", "localizar"}:
        intent = "investigar"
    elif action_mode == "protecao":
        intent = "proteger"
    elif action_mode == "exploracao":
        intent = "explorar"
    elif action_mode == "diplomacia":
        intent = "negociar"

    target = _event_target(intent, facts, frame, action_mode, theme, universe)
    if facts["raw"]:
        context = facts["raw"]
        if universe.strip() and fold(universe) not in fold(context):
            context = f"{context.rstrip(' .')}. Cenário informado: {universe.strip().rstrip('.')}"
        conflict = facts["raw"]
        motivation = (frame or {}).get("motivation", f"responder ao acontecimento descrito: {facts['raw']}")
        consequence = (frame or {}).get("consequence", "a situação descrita permanecer sem uma resposta verificada")
    elif frame:
        context = f"{_sentence(frame['event'])} {_sentence(frame['conflict'])}"
        if universe.strip() and fold(universe) not in fold(context):
            context += f" Cenário informado: {universe.strip().rstrip('.')}"
        conflict = frame["conflict"].strip().rstrip(".")
        motivation = frame["motivation"]
        consequence = frame["consequence"]
    elif universe.strip():
        context = f"O cenário foi informado como {universe.strip().rstrip('.')}; faltam acontecimentos específicos para detalhar a missão."
        conflict = "Não há um acontecimento específico descrito para o cenário informado"
        motivation = "formular uma tarefa verificável sem presumir fatos não fornecidos"
        consequence = "a missão permanecer sem uma situação concreta identificada"
    else:
        context = f"O tema solicitado é {theme.strip()}, mas não foram informados acontecimentos específicos para contextualizar a tarefa."
        conflict = "Não há um acontecimento específico descrito para o tema solicitado"
        motivation = "formular uma tarefa verificável sem presumir fatos não fornecidos"
        consequence = "a missão permanecer sem uma situação concreta identificada"

    obstacle = _obstacle(intent, facts, frame)
    if action_mode == "sabotagem":
        objective = f"Sabotar {target} ao comprometer uma etapa decisiva e registrar o efeito da ação."
        success = f"uma etapa decisiva de {target} for comprometida e o efeito da sabotagem puder ser verificado"
        obstacle = (frame or {}).get("obstacle", "O plano adversário tem etapas redundantes e sua sequência ainda não foi confirmada.")
        title = f"Sabotar {target}"
        reward = "a equipe recebe uma vantagem estratégica registrada para a próxima etapa"
    elif action_mode == "resgate":
        if facts.get("event_kind") == "failure":
            target = _contract(f"pessoas afetadas pela interrupção de {_definite(facts.get('object', 'um sistema essencial'))}")
        if intent == "localizar":
            objective = f"Localizar {target} e confirmar que cada pessoa foi encontrada."
            success = f"a localização de {target} for confirmada às equipes responsáveis"
            title = f"Localizar {target}"
        elif intent == "recuperar":
            objective = f"Resgatar {target} da situação de risco e registrar a entrega em segurança."
            success = f"a retirada de {target} da situação de risco e a entrega em segurança forem confirmadas"
            title = f"Resgatar {target}"
        else:
            objective = f"Conduzir {target} à equipe responsável pela operação e confirmar a chegada em segurança."
            success = f"a chegada de {target} à equipe responsável pela operação em segurança for confirmada"
            title = f"Conduzir {target} em segurança"
        obstacle = _obstacle(intent, facts, frame)
        reward = ("as pessoas resgatadas confirmam a chegada em segurança e recebem apoio para a continuidade do atendimento"
                  if facts.get("event_kind") == "failure" else _reward(intent, frame, facts))
    else:
        objective = _objective(intent, target, facts, frame)
        success = _success(intent, target, facts, frame)
        reward = _reward(intent, frame, facts)
        title = _title(intent, target, facts, frame)
    if len(title) > 72:
        title = title[:69].rsplit(" ", 1)[0].rstrip(" ,;:") + "…"

    narrative = {"context": context, "event": conflict, "actor": facts.get("subject") or (frame or {}).get("role", ""),
                 "entity": facts.get("object") or (frame or {}).get("entity", ""), "location": (frame or {}).get("place", ""),
                 "motivation": motivation, "consequence": consequence, "objective": objective, "success": success,
                 "obstacle": obstacle, "reward": reward, "title": title, "action_mode": action_mode,
                 "frame_id": (frame or {}).get("id"), "domain_id": (domain or {}).get("id"),
                 "anchors": facts.get("anchors", []), "facts": facts}
    plan = NarrativePlan(intent, target, universe.strip() or theme.strip(), conflict, obstacle,
                         success, reward, difficulty, features)
    return {"plan": plan, "narrative": narrative, "domain": domain}


def validate_semantic_realization(request: dict, plan: NarrativePlan, narrative: dict, fields: dict) -> list[str]:
    """Conservative, explainable checks for plan facts that must survive rendering."""
    errors: list[str] = []
    if fields.get("TEMA") != request["theme"] or fields.get("TIPO") != request["mission_type"]:
        errors.append("solicitacao_nao_preservada")
    desc = request.get("description", "").strip()
    if desc and fold(desc.rstrip(" .")) not in fold(fields.get("CONTEXTO", "")):
        errors.append("descricao_nao_preservada_no_contexto")
    target = plan.target if hasattr(plan, "target") else plan.get("target", "")
    target_tokens = {token for token in re.findall(r"[a-z0-9]+", fold(target))
                     if token not in {"o", "a", "os", "as", "um", "uma", "uns", "umas", "de", "do", "da", "dos", "das", "em", "no", "na", "nos", "nas", "e", "para", "por", "ao", "aos", "com", "que", "sobre", "entre", "pelos", "pelas"}}
    objective_tokens = set(re.findall(r"[a-z0-9]+", fold(fields.get("OBJETIVO", ""))))
    if target_tokens - objective_tokens:
        errors.append("alvo_do_plano_ausente_do_objetivo")
    for anchor in narrative.get("anchors", []):
        if fold(anchor) and fold(anchor) not in fold(fields.get("CONTEXTO", "")):
            errors.append("entidade_fornecida_ausente_do_contexto")
    if narrative.get("facts", {}).get("object"):
        core = {token for token in re.findall(r"[a-z0-9]+", fold(narrative["facts"]["object"]))
                if len(token) > 3 and token not in {"para", "sobre", "entre", "onde", "quando"}}
        obstacle_tokens = set(re.findall(r"[a-z0-9]+", fold(fields.get("OBSTACULO", ""))))
        if core and not core.intersection(obstacle_tokens) and narrative.get("action_mode") != "sabotagem":
            errors.append("obstaculo_sem_relacao_com_entidade_afetada")
    mode = narrative.get("action_mode")
    objective = fold(fields.get("OBJETIVO", ""))
    if mode == "sabotagem" and "sabotar" not in objective:
        errors.append("tipo_sabotagem_realizado_com_acao_incompativel")
    if mode == "protecao" and not any(word in objective for word in ("proteger", "preservar")):
        errors.append("tipo_protecao_realizado_com_acao_incompativel")
    if mode == "organizacao" and not any(word in objective for word in ("organizar", "preparar")):
        errors.append("tipo_organizacao_realizado_com_acao_incompativel")
    constraints = request.get("constraints", "").strip()
    if constraints:
        constraint_tokens = {token for token in re.findall(r"[a-z0-9]+", fold(constraints)) if len(token) > 2}
        obstacle_tokens = set(re.findall(r"[a-z0-9]+", fold(fields.get("OBSTACULO", ""))))
        if constraint_tokens - obstacle_tokens:
            errors.append("restricoes_nao_preservadas")
    universe = request.get("universe", "").strip()
    if universe:
        universe_tokens = {token for token in re.findall(r"[a-z0-9]+", fold(universe)) if len(token) > 3}
        context_tokens = set(re.findall(r"[a-z0-9]+", fold(fields.get("CONTEXTO", ""))))
        if universe_tokens - context_tokens:
            errors.append("universo_nao_preservado")
    if narrative.get("frame_id") and not narrative.get("domain_id"):
        errors.append("frame_sem_perfil_de_origem")
    return errors


def _objective(intent: str, target: str, facts: dict, frame: dict | None) -> str:
    if facts.get("event_kind") == "discovery" and intent == "proteger":
        subject = facts.get("subject") or target
        obj = facts.get("object") or "o elemento encontrado"
        return f"Proteger {subject} e preservar o local onde {obj} foi encontrado até que as pessoas responsáveis assumam a apuração."
    if intent == "investigar": return f"Investigar {target} e registrar evidências que permitam verificar o que ocorreu."
    if intent == "localizar": return f"Localizar {target} e confirmar o local com as pessoas responsáveis."
    if intent == "recuperar": return f"Recuperar {target} e registrar sua entrega em segurança."
    if intent == "proteger": return f"Proteger {target} durante a situação descrita e confirmar que não permaneça exposto ao risco."
    if intent == "transportar": return f"Conduzir {target} até um local seguro e confirmar a chegada."
    if intent == "reparar": return f"Restaurar {target} e verificar seu funcionamento estável."
    if intent == "negociar": return f"Negociar {target}, registrar os termos e obter a aceitação das partes."
    if intent == "impedir":
        if facts.get("event_kind") == "threat" and "cancelamento" in fold(target):
            return f"Impedir o {target} e confirmar que a atividade possa continuar."
        return f"Interromper {target} antes que a consequência prevista ocorra e registrar o resultado."
    if intent == "explorar": return f"Explorar {target}, mapear o percurso e registrar os pontos verificados."
    return f"Organizar {target} em etapas verificáveis e obter a aprovação dos envolvidos."


def _success(intent: str, target: str, facts: dict, frame: dict | None) -> str:
    if facts.get("event_kind") == "discovery" and intent == "proteger":
        subject = facts.get("subject") or "a pessoa envolvida"
        obj = facts.get("object") or "o elemento descoberto"
        return f"{subject} permanecer em segurança e o local onde {obj} foi encontrado ser preservado até a transferência de responsabilidade"
    if intent == "investigar": return f"as evidências sobre {target} forem registradas e a sequência do acontecimento puder ser verificada"
    if intent == "localizar": return f"a localização de {target} for confirmada"
    if intent == "recuperar": return f"a recuperação de {target} e sua entrega em segurança forem confirmadas"
    if intent == "proteger": return f"a segurança de {target} estiver confirmada e a exposição ao risco tiver cessado"
    if intent == "transportar": return f"{target} chegar ao destino em segurança"
    if intent == "reparar": return f"a estabilidade de {target} estiver confirmada após o reparo"
    if intent == "negociar": return f"as partes aceitarem e registrarem {target}"
    if intent == "impedir":
        if facts.get("event_kind") == "threat" and "cancelamento" in fold(target):
            return f"o {target} for evitado e a continuidade da atividade puder ser confirmada"
        return f"{target} for interrompido e o resultado puder ser verificado"
    if intent == "explorar": return f"a equipe tiver mapeado {target} e registrado os pontos de referência"
    return f"{target} for aprovado pelos envolvidos e suas etapas puderem ser verificadas"


def _title(intent: str, target: str, facts: dict, frame: dict | None) -> str:
    if facts.get("event_kind") == "discovery" and intent == "proteger":
        subject = facts.get("subject") or "a pessoa envolvida"
        obj = facts.get("object") or "o elemento descoberto"
        return f"Proteger {subject} após encontrar {obj}"
    if not facts.get("raw") and not frame:
        neutral = {"investigar":"Investigar informações do cenário", "localizar":"Localizar o ponto indicado",
                   "recuperar":"Recuperar o recurso indicado", "proteger":"Proteger as pessoas envolvidas",
                   "transportar":"Conduzir o grupo em segurança", "reparar":"Restaurar o sistema indicado",
                   "negociar":"Negociar uma solução", "impedir":"Interromper o risco indicado",
                   "explorar":"Explorar uma rota indicada", "criar":"Organizar um plano de ação"}
        return neutral[intent]
    verbs = {"investigar":"Investigar", "localizar":"Localizar", "recuperar":"Recuperar", "proteger":"Proteger",
             "transportar":"Conduzir", "reparar":"Restaurar", "negociar":"Negociar", "impedir":"Interromper",
             "explorar":"Explorar", "criar":"Organizar"}
    title = f"{verbs[intent]} {target}"
    if len(title) <= 72:
        return title
    if facts.get("event_kind") == "content" and intent == "investigar":
        return f"Investigar {facts.get('object', 'o conteúdo')} no dispositivo"[:72]
    shortened = title[:69].rsplit(" ", 1)[0].rstrip(" ,;:")
    return shortened + "…"

