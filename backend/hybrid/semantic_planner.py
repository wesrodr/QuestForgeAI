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
        ("combate", "combate"), ("batalha", "combate"), ("luta", "combate"),
        ("sobreviv", "sobrevivencia"), ("escolta", "protecao"),
    )
    return next((action for token, action in rules if token in value), None)


def extract_description_facts(description: str) -> dict:
    """Extract event roles from natural-language premises without making the sentence a noun."""
    raw=unicodedata.normalize("NFC"," ".join(description.strip().split())).rstrip(" .")
    text=fold(raw)
    index_map=[]
    for i,ch in enumerate(raw): index_map.extend([i]*len(fold(ch)))
    index_map.append(len(raw))
    def original(match,name):
        a,b=match.span(name); left=index_map[a] if a<len(index_map) else len(raw); right=index_map[b] if b<len(index_map) else len(raw)
        if b and b-1<len(index_map): right=max(right,index_map[b-1]+1)
        return raw[left:right].strip()
    def trim(value):
        return re.split(r"\s+(?:antes|durante|depois|apos|quando|enquanto|porque|mas|porem)\b|\s+e\s+(?:(?:o|a|os|as|um|uma)\s+|(?:emite|emitem|perdeu|perderam|est\u00e1|est\u00e3o)\b)",value,maxsplit=1,flags=re.I)[0].strip(" ,")
    subject=r"[^,.;!?]+?"
    # Copulas are matched on the original text so the conjunction "e" cannot masquerade as a copula.
    state_match=re.search(r"(?P<subject>^(?:o|a|os|as|um|uma)\s+[\w-]+(?:\s+[\w-]+){0,3})\s+(?P<verb>\u00e9|s\u00e3o|est\u00e1|est\u00e3o|parece|parecem|permanece|permanecem)\s+(?P<state>[^,.;!?]+)",raw,re.I)
    if state_match:
        actor=state_match.group("subject").strip(); state=trim(state_match.group("state"))
        return {"raw":raw,"subject":actor,"object":"","verb":state_match.group("verb"),"state":state,"event_kind":"state","place":"","anchors":[actor,state]}
    changed=re.search(rf"(?P<subject>{subject})\s+(?P<verb>apareceu|surgiu|ficou)\s+(?P<state>rachad[oa]s?|danificad[oa]s?|quebrad[oa]s?|alterad[oa]s?|desligad[oa]s?|bloquead[oa]s?)",text,re.I)
    if changed:
        actor=trim(original(changed,"subject")); state=original(changed,"state")
        return {"raw":raw,"subject":actor,"object":actor,"verb":original(changed,"verb"),"state":state,"event_kind":"alteration","place":"","anchors":[actor,state]}
    lost_contact=re.search(rf"(?P<subject>{subject})\s+(?P<verb>perdeu|perderam|perde)\s+contato\s+com\s+(?P<object>[^,.;!?]+)",text,re.I)
    if lost_contact:
        actor,obj=original(lost_contact,"subject"),trim(original(lost_contact,"object"))
        return {"raw":raw,"subject":actor,"object":obj,"verb":"perdeu contato com","state":"","event_kind":"communication_loss","place":"","anchors":[actor,obj]}
    lost_signal=re.search(rf"(?P<subject>{subject})\s+(?P<verb>perdeu|perderam|perde)\s+(?:o\s+)?sinal\s+(?:perto\s+de|em|no|na)\s+(?P<object>[^,.;!?]+)",text,re.I)
    if lost_signal:
        actor=original(lost_signal,"subject")
        before=re.split(r"\s+(?:mas|porem)\s+",actor,maxsplit=1,flags=re.I)[-1]
        earlier=re.match(r"(.+?)\s+(?:mapeou|mapearam|explorou|exploraram|encontrou|descobriu)\b",before,re.I)
        actor=earlier.group(1).strip() if earlier else trim(before)
        obj=trim(original(lost_signal,"object"))
        return {"raw":raw,"subject":actor,"object":obj,"verb":"perdeu sinal","state":"","event_kind":"communication_loss","place":obj,"anchors":[actor,obj]}
    returned=re.search(rf"(?P<subject>{subject})\s+nao\s+retornou\s+(?:ao|a|para o|para a)\s+(?P<object>[^,.;!?]+)",text,re.I)
    if returned:
        actor,obj=original(returned,"subject"),trim(original(returned,"object"))
        return {"raw":raw,"subject":actor,"object":obj,"verb":"nao retornou","state":"","event_kind":"missing","place":obj,"anchors":[actor,obj]}
    pressure=re.search(rf"(?P<subject>{subject})\s+(?P<verb>tentam?|planejam?)\s+(?P<action>pressionar|cancelar|interromper|impedir)\s+(?P<object>[^,.;!?]+)",text,re.I)
    if pressure:
        actor,obj=trim(original(pressure,"subject")),trim(original(pressure,"object"))
        verb=f"{original(pressure,'verb')} {original(pressure,'action')}"
        return {"raw":raw,"subject":actor,"object":obj,"verb":verb,"state":"","event_kind":"threat","place":"","anchors":[actor,obj]}
    dispute=re.search(rf"(?P<subject>{subject})\s+(?P<verb>disputam|disputa|reivindicam|reivindica|discordam\s+sobre|discorda\s+sobre|contestam|contesta)\s+(?P<object>[^,.;!?]+)",text,re.I)
    if dispute:
        actor,obj=trim(original(dispute,"subject")),trim(original(dispute,"object"))
        return {"raw":raw,"subject":actor,"object":obj,"verb":original(dispute,"verb"),"state":"","event_kind":"dispute","place":"","anchors":[actor,obj]}
    passive=re.search(rf"(?P<object>{subject})\s+(?:foi|foram)\s+(?P<verb>encontrad[oa]s?|descobert[oa]s?|avistad[oa]s?|localizad[oa]s?)\s+(?:em|no|na|num|numa)\s+(?P<place>[^,.;!?]+)",text,re.I)
    if passive:
        obj,place=original(passive,"object"),trim(original(passive,"place"))
        return {"raw":raw,"subject":"","object":obj,"verb":original(passive,"verb"),"state":"","event_kind":"discovery","place":place,"anchors":[obj,place]}
    missing=re.search(rf"(?P<subject>{subject})\s+(?P<verb>desapareceu|sumiu|nao\s+chegou)\b(?P<tail>[^,.;!?]*)",text,re.I)
    if missing:
        actor=original(missing,"subject")
        return {"raw":raw,"subject":actor,"object":actor,"verb":original(missing,"verb"),"state":"","event_kind":"missing","place":"","anchors":[actor]}
    verbs=(r"se\s+rebelaram|se\s+rebelou|perdeu|perderam|destruiu|destruiram|atacou|atacaram|invadiu|invadiram|"
           r"incendiou|incendiaram|capturou|capturaram|controla|controlam|domina|dominam|interrompeu|danificou|"
           r"bloqueou|bloquearam|alterou|ameaca|ameacou|roubou|vazou|falhou|parou|possui|guarda|armazena|carrega|"
           r"registrou|iniciou|iniciaram|libertou|libertaram|contaminou|contaminaram|cobriu|cobriram|isolou|isolaram|"
           r"surgiu|surgiram|revelou|revelaram|mapeou|mapearam|apareceu|apareceram|encontrou|encontraram|descobriu|descobriram")
    active=re.search(rf"(?P<subject>{subject})\s+(?P<verb>{verbs})\s+(?P<object>[^,.;!?]+)",text,re.I)
    if active:
        actor,obj=trim(original(active,"subject")),trim(original(active,"object")); verb=original(active,"verb"); v=fold(verb)
        if "rebel" in v: obj=re.sub(r"^contra\s+","",obj,flags=re.I)
        kind=("damage" if v in {"destruiu","destruiram","incendiou","incendiaram","danificou","cobriu","cobriram"} else
              "rebellion" if "rebel" in v else "control" if v in {"controla","controlam","domina","dominam"} else
              "failure" if v in {"interrompeu","falhou","parou"} else
              "threat" if v in {"atacou","atacaram","invadiu","invadiram","ameaca","ameacou","capturou","capturaram"} else
              "discovery" if v in {"surgiu","surgiram","revelou","revelaram","mapeou","mapearam","apareceu","apareceram","encontrou","encontraram","descobriu","descobriram"} else
              "missing" if v in {"perdeu","perderam"} else "alteration")
        place=""
        if v in {"surgiu","surgiram"}:
            place,obj=obj,actor
        if kind=="failure" and fold(obj).startswith(("em ","no ","na ","num ","numa ")): place,obj=obj,actor
        if v in {"isolou","isolaram"}: kind="isolation"
        if v in {"bloqueou","bloquearam"}: kind="obstruction"
        return {"raw":raw,"subject":actor,"object":obj,"verb":verb,"state":"","event_kind":kind,"place":place,"anchors":[actor,obj]}
    anchor=re.search(r"\b(?:o|a|os|as|um|uma)\s+[\w-]+(?:\s+[\w-]+){0,3}",raw,re.I)
    actor=anchor.group(0).strip() if anchor else ""
    return {"raw":raw,"subject":actor,"object":"","verb":"","state":"","event_kind":"unspecified","place":"","anchors":[actor] if actor else []}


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
    feminine = first.endswith(("a", "\u00e7\u00e3o", "s\u00e3o", "dade", "gem", "\u00eancia", "ura", "ice", "agem"))
    if first.endswith("s"):
        feminine = first.endswith(("as", "\u00e7\u00f5es", "s\u00f5es", "dades", "gens", "\u00eancias", "uras", "ices", "agens"))
    if first in {"mapa", "sistema", "clima", "problema", "programa", "planeta"}:
        feminine = False
    if first in {"corte", "esta\u00e7\u00e3o", "cidade", "col\u00f4nia", "anomalia", "expedi\u00e7\u00e3o", "regi\u00e3o", "tecnologia", "intelig\u00eancia", "aldeia", "floresta", "fortaleza", "caravana", "civiliza\u00e7\u00e3o", "rede", "nave", "lua", "\u00f3rbita", "torre", "ponte"}:
        feminine = True
    plural = first.endswith("s")
    article = ("as" if feminine else "os") if plural else ("a" if feminine else "o")
    return f"{article} {value}"


def _contract(value: str) -> str:
    rules=((r"\bde o\b","do"),(r"\bde a\b","da"),(r"\bde os\b","dos"),(r"\bde as\b","das"),
           (r"\bem o\b","no"),(r"\bem a\b","na"),(r"\bem os\b","nos"),(r"\bem as\b","nas"),
           (r"\ba o\b","ao"),(r"\ba a\b","\u00e0"),(r"\ba os\b","aos"),(r"\ba as\b","\u00e0s"),
           (r"\bpor o\b","pelo"),(r"\bpor a\b","pela"),(r"\bpor os\b","pelos"),(r"\bpor as\b","pelas"))
    for pattern,replacement in rules: value=re.sub(pattern,replacement,value,flags=re.I)
    return value


def _sentence(value: str) -> str:
    value = value.strip().rstrip(" .")
    return value[:1].upper() + value[1:] + "." if value else ""


def _lower_first(value: str) -> str:
    return value[:1].lower() + value[1:] if value else value


_CONTEXT_EQUIVALENCE_GROUPS = (
    {"floresta", "bosque", "mata", "selva"},
    {"criatura", "monstro", "fera"},
    {"ruina", "escombro"},
    {"montanha", "serra", "cordilheira"},
    {"rio", "riacho", "ribeirao"},
    {"cidade", "metropole", "municipio"},
    {"nave", "astronave", "estacao"},
    {"reino", "imperio", "corte"},
)


def _context_frame_candidates(predefined_context: dict, frames: list[dict]) -> list[dict]:
    """Find domain frames linked to a selected context through its entities or setting."""
    def head_terms(value: str) -> set[str]:
        words = [word for word in re.findall(r"[a-z0-9]+", fold(value)) if word not in {"o", "a", "os", "as", "um", "uma", "de", "da", "do", "em", "no", "na"}]
        if not words:
            return set()
        word = words[0]
        if word.endswith("s") and len(word) > 4:
            word = word[:-1]
        return {word}

    anchors = set().union(*(head_terms(predefined_context.get(key, "")) for key in ("subject", "object", "place")))
    if not anchors:
        return []

    def expand(terms: set[str]) -> set[str]:
        expanded = set(terms)
        for group in _CONTEXT_EQUIVALENCE_GROUPS:
            if terms & group:
                expanded.update(group)
        return expanded

    linked_anchors = expand(anchors)
    candidates = []
    for frame in frames:
        # Experimental context-scoped frames must remain attached to the one
        # official context they were reviewed against.
        if frame.get("predefined_context_id") and frame["predefined_context_id"] != predefined_context.get("id"):
            continue
        frame_terms: set[str] = set()
        for key in ("event", "conflict", "entity", "place", "role", "obstacle", "motivation", "consequence"):
            frame_terms.update(head_terms(frame.get(key, "")))
            frame_terms.update(
                word[:-1] if word.endswith("s") and len(word) > 4 else word
                for word in re.findall(r"[a-z0-9]+", fold(frame.get(key, "")))
                if len(word) > 4
            )
        if linked_anchors & expand(frame_terms):
            candidates.append(frame)
    return candidates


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
        if action_mode == "sobrevivencia" and kind == "isolation":
            return _contract(f"pessoas isoladas em {_definite(obj or 'o local afetado')}")
        if action_mode == "sobrevivencia" and kind == "failure":
            return _contract(f"equipe afetada pela falha em {_definite(obj or subject or 'um sistema essencial')}")
        if action_mode == "sobrevivencia" and kind == "damage":
            group = re.search(r"\b(?:equipe|caravana|grupo|moradores|mercadores|colonos|tripula\w*|exploradores)\b", facts.get("raw", ""), re.I)
            if group:
                prefix = facts.get("raw", "")[max(0, group.start()-4):group.start()]
                article = re.search(r"\b(?:a|o|as|os|uma|um)\s+$", prefix, re.I)
                return (article.group(0) if article else "") + group.group(0)
            return _contract(f"pessoas afetadas pelos danos em {_definite(obj or subject)}")
        if kind == "alteration" and intent == "investigar":
            return _contract(f"causa da altera\u00e7\u00e3o de {_definite(obj or subject)}")
        if kind == "discovery" and intent == "explorar" and facts.get("place"):
            return _contract(f"local da descoberta de {_definite(obj or subject)}")
        if kind == "state":
            group = _lower_first(subject or "grupo descrito")
            if action_mode == "intriga" or intent in {"negociar", "criar"}:
                return _contract(f"a media\u00e7\u00e3o de {_definite(group)} entre os representantes")
            if intent == "localizar":
                location = _noun_phrase(facts.get("place") or obj or "local descrito")
                return _contract(f"pontos de presen\u00e7a de {group} em {location}")
            if intent == "investigar":
                return _contract(f"reputa\u00e7\u00e3o de {group} diante dos representantes")
            if intent in {"proteger", "transportar", "recuperar"}:
                return _lower_first(subject or obj or "grupo descrito")
            if intent == "explorar":
                return _noun_phrase(facts.get("place") or obj or subject or "local descrito")
            if intent == "investigar":
                return _contract(f"circunst\u00e2ncias de {_noun_phrase(group)} em {_noun_phrase(obj or facts.get('place') or 'local descrito')}")
            return _contract(f"papel de {group} na situa\u00e7\u00e3o descrita")
        if action_mode == "combate" and kind == "rebellion" and subject:
            return _contract(f"a rebeli\u00e3o de {_definite(subject)}")
        if action_mode == "combate" and kind == "rebellion" and subject:
            return _contract(f"a rebeli\u00e3o de {_definite(subject)}")
        if action_mode == "combate" and subject:
            return _lower_first(subject)
        if kind == "damage" and intent in {"negociar", "criar"}:
            return _contract(f"repara\u00e7\u00e3o de {_definite(obj)} e apoio \u00e0 comunidade")
        if kind == "dispute" and intent in {"negociar", "criar"}:
            return _contract(f"solu\u00e7\u00e3o para a disputa por {_definite(obj)}")
        if kind == "rebellion" and intent in {"negociar", "criar"}:
            return _contract(f"termos de conviv\u00eancia entre {_definite(subject)} e {_definite(obj)}")
        if kind == "control":
            return _contract(f"moradores de {_definite(obj)} afetados pelo controle de {_definite(subject)}")
        if kind == "missing" and facts.get("verb") in {"perdeu", "perderam"} and intent == "explorar":
            return _definite(obj or subject)
        if kind == "communication_loss" and intent == "explorar":
            return _contract(f"local da \u00faltima transmiss\u00e3o de {_definite(subject)}")
        if kind == "discovery" and intent == "proteger" and subject:
            return _lower_first(subject)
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
        if intent == "localizar": return _noun_phrase(frame.get("missing_entity") or entity)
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
    if frame: return frame["obstacle"]
    raw=facts.get("raw","")
    entity=_definite(_lower_first(facts.get("object") or facts.get("subject") or "a situa\u00e7\u00e3o descrita"))
    if facts.get("predefined_context_id"):
        place = _noun_phrase(facts.get("place") or facts.get("object") or "local indicado")
        obj = _noun_phrase(facts.get("object") or facts.get("place") or "situa\u00e7\u00e3o indicada")
        obstacles = {
            "investigar": f"Os registros sobre {obj} ainda est\u00e3o incompletos e precisam ser confrontados antes de confirmar o que ocorreu.",
            "localizar": f"As informa\u00e7\u00f5es sobre {obj} apontam para locais diferentes e precisam ser verificadas.",
            "recuperar": f"O acesso a {place} est\u00e1 restrito e a retirada exige confirmar as condi\u00e7\u00f5es de seguran\u00e7a.",
            "proteger": f"As condi\u00e7\u00f5es em {place} ainda n\u00e3o foram esclarecidas e exigem uma dist\u00e2ncia segura.",
            "transportar": f"A rota at\u00e9 {place} ainda n\u00e3o foi confirmada como segura.",
            "reparar": f"A origem do problema relacionado a {obj} ainda n\u00e3o foi isolada.",
            "negociar": f"As partes divergem sobre {obj} e ainda n\u00e3o aceitaram uma proposta comum.",
            "impedir": f"A amea\u00e7a ligada a {obj} continua ativa e seus efeitos ainda n\u00e3o foram contidos.",
            "explorar": f"O acesso a {place} ainda n\u00e3o foi verificado, e as condi\u00e7\u00f5es da rota permanecem incertas.",
            "criar": f"Os envolvidos ainda n\u00e3o concordaram sobre como responder a {obj}.",
        }
        if intent == "impedir" and facts.get("event_kind") in {"dispute", "state"}:
            obstacles["impedir"] = f"As partes ainda disputam {obj}; a equipe precisa evitar que o impasse se transforme em confronto aberto."
        obstacle = obstacles[intent]
        object_value = facts.get("object", "")
        object_terms = {token for token in re.findall(r"[a-z0-9]+", fold(object_value)) if len(token) > 3}
        obstacle_terms = set(re.findall(r"[a-z0-9]+", fold(obstacle)))
        if object_terms and not object_terms.intersection(obstacle_terms):
            obstacle = obstacle.rstrip(" .") + f" A relação com {_noun_phrase(object_value)} ainda precisa ser confirmada antes da ação."
        return _contract(obstacle)
    if facts.get("event_kind")=="missing" and facts.get("verb")=="nao retornou" and facts.get("object"):
        place=_definite(facts["object"])
        return _contract(f"Os registros sobre {_lower_first(facts.get('subject','a pessoa'))} n\u00e3o explicam sua aus\u00eancia; o acesso a {place} est\u00e1 restrito e precisa ser verificado.")
    if facts.get("event_kind")=="failure":
        return _contract(f"A falha em {entity} impede confirmar quais pessoas foram afetadas; os cuidados essenciais precisam continuar durante a opera\u00e7\u00e3o.")
    if facts.get("event_kind")=="state" and intent in {"negociar","criar"}:
        group=_lower_first(facts.get("subject") or "grupo envolvido")
        if facts.get("predefined_context_id"):
            relation = facts.get("object") or facts.get("place") or "a situação descrita"
            return _contract(f"As partes ainda divergem sobre {relation} diante da presença de {group} e precisam estabelecer critérios comuns.")
        return _contract(f"As partes divergem sobre o papel de {group} na media\u00e7\u00e3o e ainda n\u00e3o aceitaram crit\u00e9rios comuns.")
    if not raw: return "N\u00e3o foram informados participantes ou locais espec\u00edficos; a equipe precisa defini-los antes de executar a tarefa."
    options={
      "investigar":f"Os registros sobre {entity} est\u00e3o incompletos e precisam ser confrontados.",
      "localizar":f"Os \u00faltimos registros sobre {entity} s\u00e3o incompletos e indicam locais diferentes.",
      "recuperar":f"O acesso a {entity} est\u00e1 restrito e a retirada precisa evitar danos.",
      "proteger":f"As condi\u00e7\u00f5es em torno de {entity} ainda n\u00e3o foram esclarecidas e exigem uma dist\u00e2ncia segura.",
      "transportar":f"A rota relacionada a {entity} ainda n\u00e3o foi confirmada como segura.",
      "reparar":f"A origem da falha relacionada a {entity} ainda n\u00e3o foi isolada.",
      "negociar":f"As partes ainda divergem sobre {entity} e n\u00e3o aceitaram uma proposta comum.",
      "impedir":f"A situa\u00e7\u00e3o envolvendo {entity} continua ativa e seus efeitos ainda n\u00e3o foram contidos.",
      "explorar":f"O acesso ao local relacionado a {entity} ainda n\u00e3o foi verificado.",
      "criar":f"As pessoas envolvidas ainda n\u00e3o concordaram sobre como responder a {entity}.",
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
    if facts.get("event_kind") == "state" and intent in {"negociar", "criar"}:
        group = _lower_first(facts.get("subject") or "grupo envolvido")
        return _contract(f"os representantes reconhecem a media\u00e7\u00e3o conclu\u00edda e registram os termos acordados com {group}")
    if facts.get("event_kind") == "dispute" and intent == "criar":
        return _contract(f"as partes registram a divis\u00e3o de responsabilidades sobre {facts.get('object', 'o tema da disputa')} e reconhecem a media\u00e7\u00e3o conclu\u00edda pelo grupo")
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


def _expanded_description_context(facts: dict) -> str:
    raw=facts.get("raw","").rstrip(" .")
    subject=_lower_first(facts.get("subject", ""))
    obj=_lower_first(facts.get("object", ""))
    kind=facts.get("event_kind", "unspecified")
    if kind == "state" and facts.get("predefined_context_id"):
        place = _noun_phrase(facts.get("place") or obj or "local descrito")
        return _contract(f"{_sentence(raw)} A presen\u00e7a de {subject or 'os envolvidos'} afeta {place}; a equipe precisa verificar as condi\u00e7\u00f5es e os pap\u00e9is antes de agir.")
    if kind == "exploration" and facts.get("predefined_context_id"):
        return f"{_sentence(raw)} A expedi\u00e7\u00e3o precisa registrar as condi\u00e7\u00f5es do local e confirmar uma rota segura antes de avan\u00e7ar."
    if kind=="state" and not facts.get("predefined_context_id"):
        clause=f"{subject} {facts.get('verb','').lower()} {facts.get('state','').lower()}".strip()
        return f"{_sentence(raw)} A informa\u00e7\u00e3o de que {clause} influencia a confian\u00e7a entre as pessoas envolvidas; elas aceitam dialogar, mas ainda precisam definir responsabilidades e crit\u00e9rios verific\u00e1veis."
    developments={
        "damage":f"A destrui\u00e7\u00e3o deixou {obj or 'a comunidade afetada'} sem condi\u00e7\u00f5es normais de uso, e a extens\u00e3o dos danos ainda precisa ser verificada.",
        "missing":f"A aus\u00eancia de {_noun_phrase(subject or obj or 'uma pessoa')} impede confirmar seu paradeiro e interrompe decis\u00f5es que dependem dessa informa\u00e7\u00e3o.",
        "communication_loss":f"Sem contato com {obj or 'a equipe'}, n\u00e3o h\u00e1 confirma\u00e7\u00e3o da posi\u00e7\u00e3o nem das condi\u00e7\u00f5es de {subject or 'quem est\u00e1 na miss\u00e3o'}.",
        "dispute":f"Enquanto o impasse sobre {obj or 'a decis\u00e3o'} continuar, as partes n\u00e3o conseguem estabelecer uma decis\u00e3o comum.",
        "discovery":f"A origem e as caracter\u00edsticas de {_definite(obj or 'achado')} ainda precisam ser confirmadas antes de definir como agir.",
        "rebellion":f"A ruptura entre {subject or 'o grupo'} e {obj or 'seus respons\u00e1veis'} impede coordenar as pr\u00f3ximas a\u00e7\u00f5es.",
        "control":f"As decis\u00f5es sobre {obj or 'a cidade'} est\u00e3o sob influ\u00eancia de {subject or 'um sistema'}, e os moradores n\u00e3o t\u00eam controle confirmado sobre seus efeitos.",
        "failure":f"A falha em {_definite(obj or subject or 'um sistema')} deixou a opera\u00e7\u00e3o sem uma condi\u00e7\u00e3o essencial, cuja causa ainda precisa ser identificada.",
        "isolation":f"O isolamento de {_definite(obj or 'a comunidade')} interrompeu o acesso da equipe e dificultou a chegada de ajuda.",
        "obstruction":f"O bloqueio de {_definite(obj or 'a passagem')} interrompeu o trajeto e exp\u00f5e quem depende dessa rota a atrasos.",
        "threat":f"A amea\u00e7a contra {obj or 'o grupo'} permanece ativa, e as pessoas envolvidas ainda n\u00e3o sabem quando ela voltar\u00e1 a agir.",
    }
    return f"{_sentence(raw)} {developments.get(kind, 'As consequ\u00eancias ainda precisam ser verificadas antes de definir uma resposta.')}"


def build_semantic_plan(*, theme: str, mission_type: str, difficulty: str, description: str,
                        universe: str, constraints: str, intent: str, rng: random.Random,
                        knowledge: dict, features: tuple[str, ...] = (),
                        excluded_frame_ids: set[str] | None = None,
                        predefined_context: dict | None = None,
                        allow_related_frame: bool = True) -> dict:
    """Compose a plan from user facts or one coherent knowledge-base frame."""
    if predefined_context:
        # Context options arrive as typed facts, never as a free-text description.
        facts = {
            "raw": predefined_context["event"],
            "subject": predefined_context["subject"],
            "verb": predefined_context["verb"],
            "object": predefined_context["object"],
            "place": predefined_context["place"],
            "state": predefined_context.get("state", ""),
            "event_kind": predefined_context["event_kind"],
            "anchors": [predefined_context["object"]],
            "predefined_context_id": predefined_context["id"],
        }
    else:
        facts = extract_description_facts(description)
    domain = _domain_for_request(theme, universe, knowledge)
    frames = list((domain or {}).get("story_frames", []))
    excluded = excluded_frame_ids or set()
    available = [frame for frame in frames if frame["id"] not in excluded]
    frame = rng.choice(available) if available and not facts["raw"] else None
    if allow_related_frame and predefined_context and not description.strip() and not universe.strip():
        related = _context_frame_candidates(predefined_context, available)
        if related:
            frame = rng.choice(related)
            # The selected context stays in the scene; its linked story frame adds a
            # concrete, varied event without replacing the user's chosen setting.
            facts = {
                "raw": "", "subject": "", "object": "", "verb": "", "place": "",
                "state": "", "event_kind": "unspecified", "anchors": [],
                "predefined_context_id": predefined_context["id"],
            }
        else:
            # Never reselect an excluded frame when this context's alternatives
            # have been exhausted by a bounded batch generation.
            frame = None
    action_mode = classify_type(mission_type) or "acao_neural"
    if facts.get("event_kind") == "state":
        frame = None
    if action_mode == "sabotagem":
        intent = "impedir"
    elif action_mode == "organizacao":
        intent = "criar"
    elif action_mode == "investigacao" and intent not in {"investigar", "localizar"}:
        intent = "investigar"
    elif action_mode == "protecao":
        intent = "proteger"
    elif action_mode == "exploracao" and intent not in {"explorar", "localizar"}:
        intent = "explorar"
    elif action_mode == "diplomacia" and intent not in {"negociar", "criar"}:
        intent = "negociar"
    elif action_mode == "combate" and intent not in {"impedir", "proteger"}:
        intent = "impedir"
    elif action_mode == "sobrevivencia" and intent not in {"proteger", "transportar", "recuperar"}:
        intent = "proteger"
    target = _event_target(intent, facts, frame, action_mode, theme, universe)
    if action_mode == "combate" and facts.get("subject"):
        target = _lower_first(facts["subject"])
    elif action_mode == "sobrevivencia" and facts.get("event_kind") in {"failure", "isolation"}:
        target = _event_target(intent, facts, frame, action_mode, theme, universe)
    if facts["raw"]:
        context = _expanded_description_context(facts)
        if predefined_context:
            setting = _noun_phrase(predefined_context["setting"])
            context = f"{context.rstrip(' .')}. {_contract(f'No cenário de {setting}, a resposta precisa considerar as relações entre os envolvidos e as condições do local.')}"
        if universe.strip() and fold(universe) not in fold(context):
            context = f"{context.rstrip(' .')}. Cenário informado: {universe.strip().rstrip('.')}"
        conflict = facts["raw"]
        motivation = (frame or {}).get("motivation", f"responder ao acontecimento descrito: {facts['raw']}")
        consequence = (frame or {}).get("consequence", "a situação descrita permanecer sem uma resposta verificada")
    elif frame:
        if predefined_context:
            context = f"{_sentence(predefined_context['event'])} {_sentence(frame['event'])} {_sentence(frame['conflict'])} {_sentence(frame['consequence'])}"
        else:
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
    if action_mode == "combate":
        affected = _noun_phrase(facts.get("object") or (frame or {}).get("place") or "local afetado")
        if intent == "proteger":
            objective = _contract(f"Proteger {target} e manter {affected} fora do alcance do conflito.")
            success = _contract(f"{target} permanecer em seguran\u00e7a enquanto o conflito deixar de amea\u00e7ar {affected}")
            title = f"Proteger {target} durante o conflito"
            reward = "as pessoas protegidas reconhecem a escolta e garantem apoio para a pr\u00f3xima etapa"
        elif facts.get("event_kind") in {"dispute", "state"}:
            issue = facts.get("object") or "a quest\u00e3o em aberto"
            objective = _contract(f"Conter a escalada entre {target} e manter a disputa por {issue} dentro de limites seguros.")
            success = _contract(f"o confronto entre {target} cessar e as partes puderem retomar a discuss\u00e3o de {issue} em seguran\u00e7a")
            title = f"Conter o confronto entre {target}"
            reward = "as partes confirmam o fim do confronto e retomam a negocia\u00e7\u00e3o em seguran\u00e7a"
        else:
            objective = _contract(f"Conter {target} e proteger {affected} de novas investidas.")
            success = _contract(f"a amea\u00e7a representada por {target} cessar e as pessoas em {affected} poderem retomar suas atividades em seguran\u00e7a")
            title = f"Conter {target}"
            reward = "a comunidade afetada retoma suas atividades depois que a amea?a for contida"
    elif action_mode == "sabotagem":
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
    if predefined_context:
        narrative["predefined_context_id"] = predefined_context["id"]
        narrative["context_label"] = predefined_context["label"]
        narrative["predefined_context_event_kind"] = predefined_context["event_kind"]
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
        if fold(anchor):
            if narrative.get("predefined_context_id"):
                anchor_terms = {token for token in re.findall(r"[a-z0-9]+", fold(anchor)) if len(token) > 3}
                context_terms = set(re.findall(r"[a-z0-9]+", fold(fields.get("CONTEXTO", ""))))
                if anchor_terms and not anchor_terms.intersection(context_terms):
                    errors.append("entidade_fornecida_ausente_do_contexto")
            elif fold(anchor) not in fold(fields.get("CONTEXTO", "")):
                errors.append("entidade_fornecida_ausente_do_contexto")
    if narrative.get("facts", {}).get("object"):
        if str(narrative.get("composition_version", "")).startswith("combinatorial-"):
            relevant_entity = plan.target if hasattr(plan, "target") else plan.get("target", "")
        else:
            relevant_entity = narrative["facts"]["object"]
        core = {token for token in re.findall(r"[a-z0-9]+", fold(relevant_entity))
                if len(token) > 3 and token not in {"para", "sobre", "entre", "onde", "quando", "equipe", "resposta"}}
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
        return f"Proteger {subject} e preservar o local onde {obj} foi encontrado at\u00e9 que as pessoas respons\u00e1veis assumam a apura\u00e7\u00e3o."
    if intent == "investigar": return f"Investigar {target} e registrar evid\u00eancias que permitam verificar o que ocorreu."
    if intent == "localizar": return f"Localizar {target} e confirmar o local com as pessoas respons\u00e1veis."
    if intent == "recuperar": return f"Recuperar {target} e registrar sua entrega em seguran\u00e7a."
    if intent == "proteger": return f"Proteger {target} durante a situa\u00e7\u00e3o descrita e confirmar a seguran\u00e7\u00e3a da entidade envolvida."
    if intent == "transportar": return f"Conduzir {target} at\u00e9 um local seguro e confirmar a chegada."
    if intent == "reparar": return f"Restaurar {target} e verificar seu funcionamento est\u00e1vel."
    if intent == "negociar": return f"Negociar {target}, registrar os termos e obter a aceita\u00e7\u00e3o das partes."
    if intent == "impedir":
        if facts.get("event_kind") == "threat" and "cancelamento" in fold(target):
            return f"Impedir o {target} e confirmar que a atividade possa continuar."
        return f"Interromper {target} antes que a consequ\u00eancia prevista ocorra e registrar o resultado."
    if intent == "explorar": return f"Explorar {target}, mapear o percurso e registrar os pontos verificados."
    return f"Organizar {target} em etapas verific\u00e1veis e obter a aprova\u00e7\u00e3o dos envolvidos."


def _success(intent: str, target: str, facts: dict, frame: dict | None) -> str:
    if facts.get("event_kind") == "discovery" and intent == "proteger":
        subject = facts.get("subject") or "a pessoa envolvida"
        obj = facts.get("object") or "o elemento descoberto"
        return f"{subject} permanecer em seguran\u00e7a e o local onde {obj} foi encontrado ser preservado at\u00e9 a transfer\u00eancia de responsabilidade"
    if intent == "investigar": return f"as evid\u00eancias sobre {target} forem registradas e a sequ\u00eancia do acontecimento puder ser verificada"
    if intent == "localizar": return f"a localiza\u00e7\u00e3o de {target} for confirmada"
    if intent == "recuperar": return f"a recupera\u00e7\u00e3o de {target} e sua entrega em seguran\u00e7a forem confirmadas"
    if intent == "proteger": return f"a seguran\u00e7a de {target} estiver confirmada e a exposi\u00e7\u00e3o ao risco tiver cessado"
    if intent == "transportar": return f"{target} chegar ao destino em seguran\u00e7a"
    if intent == "reparar": return f"a estabilidade de {target} estiver confirmada ap\u00f3s o reparo"
    if intent == "negociar": return f"as partes aceitarem e registrarem {target}"
    if intent == "impedir": return f"{target} for interrompido e o resultado puder ser verificado"
    if intent == "explorar": return f"a equipe tiver mapeado {target} e registrado os pontos de refer\u00eancia"
    return f"{target} for aprovado pelos envolvidos e suas etapas puderem ser verificadas"


def _title(intent: str, target: str, facts: dict, frame: dict | None) -> str:
    if facts.get("event_kind") == "control" and intent == "proteger":
        return "Proteger os moradores da cidade"
    if facts.get("event_kind") == "alteration" and intent == "investigar":
        return _contract(f"Investigar a altera\u00e7\u00e3o de {_definite(facts.get('object') or facts.get('subject', ''))}")[:72]
    if facts.get("event_kind") == "state" and intent in {"negociar", "criar"}:
        group = _lower_first(facts.get("subject") or "grupo envolvido")
        return _contract(f"Acordo mediado por {_definite(group)}")
    if facts.get("event_kind") == "discovery" and intent == "proteger":
        subject = facts.get("subject") or "a pessoa envolvida"
        obj = facts.get("object") or "o elemento descoberto"
        return f"Proteger {subject} ap\u00f3s encontrar {obj}"
    if not facts.get("raw") and not frame:
        neutral = {"investigar":"Investigar informa\u00e7\u00f5es do cen\u00e1rio", "localizar":"Localizar o ponto indicado", "recuperar":"Recuperar o recurso indicado", "proteger":"Proteger as pessoas envolvidas", "transportar":"Conduzir o grupo em seguran\u00e7a", "reparar":"Restaurar o sistema indicado", "negociar":"Negociar uma solu\u00e7\u00e3o", "impedir":"Interromper o risco indicado", "explorar":"Explorar uma rota indicada", "criar":"Organizar um plano de a\u00e7\u00e3o"}
        return neutral[intent]
    verbs = {"investigar":"Investigar", "localizar":"Localizar", "recuperar":"Recuperar", "proteger":"Proteger", "transportar":"Conduzir", "reparar":"Restaurar", "negociar":"Negociar", "impedir":"Interromper", "explorar":"Explorar", "criar":"Organizar"}
    title = f"{verbs[intent]} {target}"
    if len(title) <= 72: return title
    shortened = title[:69].rsplit(" ", 1)[0].rstrip(" ,;:")
    return shortened + "\u2026"

