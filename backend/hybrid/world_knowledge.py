"""Leitura e consulta de conhecimento narrativo extensível em JSON local."""

from __future__ import annotations

import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

DATA_PATH = Path(__file__).with_name("world_knowledge.json")


def _normalize(value: str) -> str:
    value = unicodedata.normalize("NFC", value).casefold()
    value = "".join(ch for ch in unicodedata.normalize("NFD", value) if unicodedata.category(ch) != "Mn")
    return " ".join(re.findall(r"[a-z0-9]+", value))


@lru_cache(maxsize=8)
def load_knowledge(path: Path = DATA_PATH) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema") != "questforge-world-knowledge-v1":
        raise ValueError("Versão incompatível da base de conhecimento narrativo.")
    return data


def match_domains(text: str, knowledge: dict | None = None) -> list[dict]:
    data = knowledge or load_knowledge()
    normalized = f" {_normalize(text)} "
    found = []
    for domain in data["domains"]:
        aliases = [domain["label"], *domain["aliases"]]
        score = sum(f" {_normalize(alias)} " in normalized for alias in aliases)
        if score:
            found.append((score, domain))
    return [domain for _, domain in sorted(found, key=lambda item: (-item[0], item[1]["id"]))]


def concepts_and_relations(knowledge: dict | None = None) -> tuple[int, int]:
    data = knowledge or load_knowledge()
    concepts = sum(1 + sum(len(domain[key]) for key in ("roles", "places", "objects", "events", "risks")) for domain in data["domains"])
    relations = sum(sum(len(domain[key]) for key in ("roles", "places", "objects", "events", "risks")) for domain in data["domains"])
    return concepts, relations


def contextual_plan_values(domain: dict, intent: str, rng) -> tuple[str, str]:
    """Choose a related event/risk and a concrete noun-phrase target."""
    supported={"investigar","localizar","recuperar","proteger","transportar","reparar","negociar","impedir","explorar","criar"}
    if intent not in supported: raise ValueError(f"Inten\u00e7\u00e3o sem estrat\u00e9gia causal: {intent}")
    events,risks=domain.get("events",[]),domain.get("risks",[])
    if not events or not risks: raise ValueError(f"Perfil causal incompleto: {domain.get('id','<sem id>')}")
    cues={"celebration":(("apresent","ilumina"),("abertura","atra\u00e7\u00e3o"),("concurso","convites"),("premia\u00e7\u00e3o","decora\u00e7\u00e3o")),
          "sport":(("final","trof\u00e9u"),("partida","placar"),("partida","equipamento")),
          "music":(("estreia","partitura"),("apresenta\u00e7\u00e3o","microfone"),("ensaio","instrumento")),
          "cinema":(("filmagem","cart\u00e3o"),("cena","figurino"),("roteiro","vers\u00f5es"))}
    pairs=[]
    for event,risk in zip(events,risks):
        en,rn=_normalize(event),_normalize(risk)
        shared=(set(en.split())&set(rn.split()))-{"a","o","os","as","de","da","do","e","em","um","uma"}
        if shared or any(a in en and b in rn for a,b in cues.get(domain.get("id"),())):
            pairs.append((event.strip(),risk.strip()))
    if not pairs: pairs=[(risk.strip(),risk.strip()) for risk in risks if risk.strip()]
    event,risk=rng.choice(pairs); raw=risk.strip().rstrip('.')
    match=re.match(r'^(?:o|a|os|as|um|uma) (.+?) (?:n\u00e3o chegou|desapareceu|sumiu|falhou|parou|deixou de responder|foi danificado|foi trocado|foram trocados|foi alterado|perdeu contato|est\u00e1 bloqueado|est\u00e1 bloqueada|foi perdido|foi interrompida)',raw,re.IGNORECASE)
    entity=match.group(1).strip() if match else ""
    access_match=re.search(r"perdeu acesso (?:ao|a) ([^,.!?;]+)",raw,re.IGNORECASE)
    if access_match: entity=access_match.group(1).strip()
    rn=_normalize(raw)
    malfunction=any(w in rn.split() for w in ("falhou","parou","deixou","interrompida","superaquecendo","danificado","bloqueado","bloqueada"))
    missing=any(w in rn.split() for w in ("desapareceu","sumiu","perdido","perdida","trocados","trocada","alterado","errada","errado","nao"))
    if malfunction:
        options={"investigar":["origem da falha","causa da interrup\u00e7\u00e3o","componente danificado"],
          "localizar":["painel de controle reserva","componente de reposi\u00e7\u00e3o","equipamento de ilumina\u00e7\u00e3o reserva"],
          "recuperar":["componente de reposi\u00e7\u00e3o","equipamento de ilumina\u00e7\u00e3o reserva"],"reparar":[entity or "sistema afetado"],
          "explorar":["dep\u00f3sito de manuten\u00e7\u00e3o","local do componente de reposi\u00e7\u00e3o","acesso ao painel de controle"],
          "proteger":["equipe respons\u00e1vel pela opera\u00e7\u00e3o","pessoas no local"],
          "transportar":["equipamento de reposi\u00e7\u00e3o at\u00e9 o local","componente reserva at\u00e9 a equipe"],
          "negociar":["plano de substitui\u00e7\u00e3o","acordo para interromper a atividade"],
          "impedir":["interrup\u00e7\u00e3o da atividade","agravamento da falha"],"criar":["plano de conting\u00eancia","procedimento de reparo"]}
    elif missing:
        item=entity or "recurso desaparecido"
        options={"investigar":["circunst\u00e2ncias do desaparecimento","\u00faltimo local onde o recurso foi visto"],
          "localizar":[item,"\u00faltimo local onde o recurso foi visto"],"recuperar":[item],"reparar":[item],
          "explorar":["\u00e1rea da \u00faltima localiza\u00e7\u00e3o conhecida","rota at\u00e9 o local de armazenamento"],
          "proteger":["equipe respons\u00e1vel pela busca","pessoas envolvidas na opera\u00e7\u00e3o"],
          "transportar":[f"{item} at\u00e9 um local seguro"],"negociar":[f"devolu\u00e7\u00e3o de {item}"],
          "impedir":["novo desaparecimento de recursos","perda de outras pe\u00e7as"],"criar":["plano de busca e recupera\u00e7\u00e3o"]}
    else:
        item=entity or ((domain.get("objects") or ["recurso afetado"])[0])
        options={"investigar":["causa do problema","origem da altera\u00e7\u00e3o"],"localizar":[item],"recuperar":[item],"reparar":[item],
          "explorar":["\u00e1rea relacionada ao problema","rota at\u00e9 o ponto afetado"],"proteger":["pessoas afetadas","equipe respons\u00e1vel"],
          "transportar":[f"{item} at\u00e9 um local seguro"],"negociar":["solu\u00e7\u00e3o aceita pelas partes"],
          "impedir":["agravamento do problema"],"criar":["plano de resposta"]}
    target=rng.choice(options[intent])
    if intent=="impedir" and any(w in rn.split() for w in ("errada","errado","erradas","errados","trocados","trocada")):
        target="atraso na distribui\u00e7\u00e3o"
    if intent=="transportar":
        target=re.split(r"\s+at\u00e9\s+",target,flags=re.IGNORECASE)[0]
    if "perdeu acesso" in rn or "acesso ao equipamento" in rn:
        equipment=entity or "equipamento afetado"
        access_targets={"investigar":[f"causa da perda de acesso ao {equipment}"],"localizar":[f"ponto de acesso ao {equipment}"],
          "recuperar":[f"credencial de acesso ao {equipment}"],"reparar":[f"acesso ao {equipment}"],"explorar":[f"\u00e1rea de acesso ao {equipment}"],
          "proteger":["equipe que perdeu o acesso"],"transportar":[equipment],"negociar":[f"recupera\u00e7\u00e3o do acesso ao {equipment}"],
          "impedir":["perda de acesso a outros equipamentos"],"criar":[f"plano para restabelecer o acesso ao {equipment}"]}
        target=rng.choice(access_targets[intent])
    temporal=any(mark in rn for mark in ("antes da estreia","antes da final","antes do evento"))
    if entity and (intent=="reparar" or (intent=="localizar" and "deixou de responder" in rn)): target=entity
    conflict=(risk[0].upper()+risk[1:].rstrip(".")) if temporal or _normalize(event)==_normalize(risk) else f"Durante {event.rstrip('.')}, {risk[0].lower()+risk[1:].rstrip('.')} .".replace(" .",".")
    return target,conflict



def custom_contextual_plan_values(description: str, intent: str, rng) -> tuple[str, str]:
    """Extract a concrete anchor from a user description for unknown universes."""
    allowed={"investigar","localizar","recuperar","proteger","transportar","reparar","negociar","impedir","explorar","criar"}
    if intent not in allowed: raise ValueError(f"Inten\u00e7\u00e3o sem estrat\u00e9gia causal: {intent}")
    raw=description.strip().rstrip(".")
    match=re.search(r"\b(?:perdeu|perderam|recuperou|falhou|parou|danificou|bloqueou|interrompeu)\s+(o|a|os|as|um|uma)\s+([^,.!?;]+)",raw,re.IGNORECASE)
    article=match.group(1).casefold() if match else "o"
    entity=match.group(2).strip() if match else "recurso mencionado na descri\u00e7\u00e3o"
    if not match:
        subject=re.search(r"\b(o|a|um|uma)\s+([^,.!?;]+?)\s+(perdeu|falhou|parou|perdeu estabilidade)",raw,re.IGNORECASE)
        if subject:
            article=subject.group(1).casefold(); entity=subject.group(2).strip()
    normalized=_normalize(raw)
    state="perda" if any(v in normalized.split() for v in ("perdeu","perderam","desapareceu","sumiu")) else "falha"
    targets={
      "investigar":[f"causa da {state} do {entity}",f"origem do problema com {entity}"],
      "localizar":[f"{article} {entity}",f"localiza\u00e7\u00e3o de {entity}"],
      "recuperar":[f"{article} {entity}"],"reparar":[f"{article} {entity}"],
      "explorar":[f"local de armazenamento do {entity}",f"acesso ao ponto de armazenamento do {entity}"],
      "proteger":[f"abastecimento relacionado a {entity}",f"equipe respons\u00e1vel por {entity}"],
      "transportar":[f"{article} {entity} at\u00e9 o local seguro"],
      "negociar":[f"plano de distribui\u00e7\u00e3o relacionado a {entity}"],
      "impedir":[f"interrup\u00e7\u00e3o do servi\u00e7o de {entity}"],
      "criar":[f"plano de conting\u00eancia para {entity}"]}
    target=rng.choice(targets[intent])
    conflict=f"A {state} do {entity} compromete a situa\u00e7\u00e3o descrita."
    return target,conflict
