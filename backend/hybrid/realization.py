"""Realização em português a partir de um único plano semântico."""

from __future__ import annotations

import re

from backend.hybrid.constraints import NarrativePlan
from backend.hybrid.knowledge_base import INTENTS

FEATURE_CONTEXT = {
    "tecnologia": "sistemas tecnológicos relevantes",
    "urbano": "ambiente urbano",
    "historico": "referências históricas",
    "sobrenatural": "fenômenos sobrenaturais",
    "isolamento": "isolamento geográfico",
    "conflito_social": "grupos com interesses distintos",
    "risco_ambiental": "riscos ambientais",
}


def realize(request: dict, plan: NarrativePlan, variant: int = 0, causal_plan=None, narrative: dict | None = None) -> dict:
    """Render approved plan facts with intent-specific, grammatical clauses."""
    theme=request["theme"]; difficulty=request["difficulty"]; mission_type=request["type"]
    description=request.get("description", "").strip(); constraints=request.get("constraints", "").strip()
    if narrative is not None:
        context = narrative["context"].strip()
        title = narrative["title"].strip()
        objective = narrative["objective"].strip()
        is_combinatorial = str(narrative.get("composition_version", "")).startswith("combinatorial-")
        if plan.secondary_intent:
            secondary_target = plan.secondary_target.strip()
            objective += f"; depois, {INTENTS[plan.secondary_intent]['verb']} {secondary_target}."
        if not is_combinatorial:
            objective += f" A missão termina quando {narrative['success'].strip().rstrip('.')} .".replace(" .", ".")
        obstacle = narrative["obstacle"].strip().rstrip(".")
        if obstacle:
            obstacle = obstacle[0].upper() + obstacle[1:] + "."
        if difficulty.casefold() == "difícil" and not is_combinatorial:
            obstacle += " O prazo exige concluir uma etapa intermediária antes da ação final."
        elif difficulty.casefold() in {"média", "médio"} and not is_combinatorial:
            obstacle += " Uma informação precisa ser confirmada antes de agir."
        if constraints:
            obstacle += f" Restrições: {constraints.rstrip('.')} .".replace(" .", ".")
        reward = narrative["reward"].strip().rstrip(".")
        reward = reward[0].lower() + reward[1:] if reward else reward
        reward_text = f"Após a condição de sucesso ser confirmada, {reward.rstrip('.')} .".replace(" .", ".")
        fields = {"TEMA": theme, "DIFICULDADE": difficulty, "TIPO": mission_type, "TITULO": title,
                  "CONTEXTO": context, "OBJETIVO": objective, "OBSTACULO": obstacle, "RECOMPENSA": reward_text}
        for key in ("TITULO", "CONTEXTO", "OBJETIVO", "OBSTACULO", "RECOMPENSA"):
            value = fields[key]
            for pattern, replacement in ((r"\bde o\b", "do"), (r"\bde a\b", "da"), (r"\bde os\b", "dos"),
                                         (r"\bde as\b", "das"), (r"\bem o\b", "no"), (r"\bem a\b", "na"),
                                         (r"\bem os\b", "nos"), (r"\bem as\b", "nas"),
                                         (r"\ba o\b", "ao"), (r"\ba a\b", "à"), (r"\ba os\b", "aos"), (r"\ba as\b", "às"),
                                         (r"\bpor o\b", "pelo"), (r"\bpor a\b", "pela"), (r"\bpor os\b", "pelos"), (r"\bpor as\b", "pelas")):
                value = re.sub(pattern, replacement, value)
            fields[key] = value
        if is_combinatorial:
            fields["CONTEXTO"] = fields["CONTEXTO"].rstrip(" .") + "."
        return fields
    cp=causal_plan.to_dict() if hasattr(causal_plan, "to_dict") else (causal_plan or {})
    event=cp.get("trigger",plan.conflict).strip().rstrip(".").removeprefix("Durante ")
    raw_target=cp.get("target",plan.target).strip()
    def phrase(value):
        value=value.strip()
        if value[:2].casefold() in ("o ","a ") or value[:3].casefold() in ("os ","as ","um ","uma "): return value
        first=value.split()[0].casefold() if value.split() else ""
        feminine_nouns={"equipe","pessoa","comunidade","atividade","evidencia","organização"}
        masculine={"mapa","sistema","problema","tema","clima","drama","programa"}
        feminine=first in feminine_nouns or (first not in masculine and first.endswith(("a","ção","são","gem","ência","ura","dade","agem")))
        return f"{'a' if feminine else 'o'} {value}"
    target=phrase(raw_target)
    titles={"investigar":[f"Investigar {target}",f"A causa de {target}",f"Pistas sobre {target}",f"Apurar {target}"],
        "localizar":[f"Busca por {target}",f"Em busca de {target}",f"Localiza\u00e7\u00e3o de {target}",f"Encontrar {target}"],
        "recuperar":[f"Recuperar {target}",f"Resgate de {target}",f"De volta: {target}",f"Retomar {target}"],
        "reparar":[f"Reparo de {target}",f"Restaurar {target}",f"Consertar {target}",f"Restabelecer {target}"],
        "explorar":[f"Rota at\u00e9 {target}",f"Caminho at\u00e9 {target}",f"Explorar {target}",f"Percurso seguro: {target}"],
        "proteger":[f"Proteger {target}",f"Em seguran\u00e7a: {target}",f"Defesa de {target}",f"Manter {target} a salvo"],
        "transportar":[f"Levar {target} em seguran\u00e7a",f"Trajeto seguro para {target}",f"Rumo ao destino com {target}",f"Conduzir {target}"],
        "negociar":[f"Acordo sobre {target}",f"Negociar {target}",f"Uma solu\u00e7\u00e3o para {target}",f"Media\u00e7\u00e3o por {target}"],
        "impedir":[f"Conter o risco: {target}",f"Evitar novos danos",f"Risco em curso",f"Conter a ameaça"],
        "criar":[f"Plano para {target}",f"Preparar {target}",f"Organizar {target}",f"Etapas para {target}"]}
    title=titles[plan.intent][variant%len(titles[plan.intent])]
    if len(title)>72: title=title[:69].rsplit(" ",1)[0]+"..."
    if description: context=description.rstrip(".")
    elif ", " in event:
        event_name,consequence=event.split(", ",1)
        context=f"Durante {event_name}, {consequence[0].lower()+consequence[1:]}"
    else: context=event[0].upper()+event[1:]
    requester=cp.get("requester","").strip()
    if requester and requester!="respons\u00e1vel pelo cen\u00e1rio":
        actor=phrase(requester)
        context=f"{actor[0].upper()+actor[1:]} relata o problema: {context[0].lower()+context[1:]}"
    actions={"investigar":f"Identificar {target} e registrar uma evid\u00eancia verific\u00e1vel",
        "localizar":f"Localizar {target} e confirmar sua posi\u00e7\u00e3o","recuperar":f"Recuperar {target} e registrar sua entrega em seguran\u00e7a",
        "reparar":f"Reparar {target} e verificar a estabilidade",
        "explorar":f"Mapear uma rota segura at\u00e9 {target} e confirmar que o caminho est\u00e1 livre",
        "proteger":f"Manter {target} em seguran\u00e7a at\u00e9 o fim do risco imediato",
        "transportar":f"Levar {target} à equipe responsável pela operação","negociar":f"Negociar uma solu\u00e7\u00e3o para {target}, aceita e registrada pelas partes",
        "impedir":f"Impedir a ocorr\u00eancia de {target}","criar":f"Preparar {target} com etapas verific\u00e1veis e aceitas pelos envolvidos"}
    objective=actions[plan.intent]+"."
    success={"investigar":f"a identifica\u00e7\u00e3o de {target} e o registro de uma evid\u00eancia verific\u00e1vel",
        "localizar":f"a confirma\u00e7\u00e3o da localiza\u00e7\u00e3o de {target}",
        "recuperar":f"a recupera\u00e7\u00e3o de {target} e o registro da entrega em seguran\u00e7a",
        "reparar":f"a conclus\u00e3o do reparo de {target} e a confirma\u00e7\u00e3o de sua estabilidade",
        "explorar":f"o mapeamento da rota at\u00e9 {target} e a confirma\u00e7\u00e3o de que est\u00e1 liberada",
        "proteger":f"a confirma\u00e7\u00e3o de que {target} est\u00e1 em seguran\u00e7a",
        "transportar":f"a entrega de {target} à equipe responsável pela operação seja confirmada",
        "negociar":f"o registro de uma solu\u00e7\u00e3o para {target} aceita pelas partes",
        "impedir":f"a equipe confirmar que {target} n\u00e3o ocorreu",
        "criar":f"a aprova\u00e7\u00e3o de {target}, com etapas verific\u00e1veis"}
    if plan.secondary_intent:
        secondary_target=phrase(plan.secondary_target)
        secondary_action=f"{INTENTS[plan.secondary_intent]['verb']} {secondary_target}"
        objective=f"{objective[:-1]}; depois, {secondary_action}."
        secondary_success=plan.secondary_success.replace("o alvo",secondary_target)
        objective+=f" A primeira etapa termina ap\u00f3s {success[plan.intent]}. A segunda termina quando {secondary_success}."
    else:
        objective+=f" A miss\u00e3o termina ap\u00f3s {success[plan.intent]}."
    obstacles=cp.get("obstacles",[plan.obstacle]); obstacle=(obstacles[0] if obstacles else plan.obstacle).strip().rstrip(".")
    obstacle += "."
    if difficulty.casefold()=="dif\u00edcil": obstacle+=" O prazo exige concluir uma etapa intermedi\u00e1ria antes da a\u00e7\u00e3o final."
    elif difficulty.casefold() in {"m\u00e9dia", "m\u00e9dio"}: obstacle+=" Uma informa\u00e7\u00e3o precisa ser confirmada antes de agir."
    if constraints: obstacle+=f" Restri\u00e7\u00f5es: {constraints.rstrip('.')} .".replace(" .",".")
    reward=cp.get("reward",plan.reward).strip().rstrip(".").replace("o alvo",raw_target)
    reward_text=f"Ap\u00f3s a conclus\u00e3o da miss\u00e3o, {reward[0].lower()+reward[1:]}"
    fields={"TEMA":theme,"DIFICULDADE":difficulty,"TIPO":mission_type,"TITULO":title,"CONTEXTO":context,"OBJETIVO":objective,"OBSTACULO":obstacle,"RECOMPENSA":reward_text+"."}
    # Apply Portuguese contractions only to generated prose, never to user labels.
    for key in ("TITULO","CONTEXTO","OBJETIVO","OBSTACULO","RECOMPENSA"):
        value=fields[key]
        for pattern,replacement in ((r"\bde o\b","do"),(r"\bde a\b","da"),(r"\bde os\b","dos"),(r"\bde as\b","das"),
                                    (r"\ba o\b","ao"),(r"\ba a\b","\u00e0"),(r"\bpor o\b","pelo"),(r"\bpor a\b","pela")):
            value=re.sub(pattern,replacement,value)
        fields[key]=value
    fields["OBSTACULO"]=fields["OBSTACULO"].rstrip(" .")+"."
    return fields


def serialize_text(fields: dict[str, str]) -> str:
    order = ("TEMA", "DIFICULDADE", "TIPO", "TITULO", "CONTEXTO", "OBJETIVO", "OBSTACULO", "RECOMPENSA")
    return "\n".join(f"[{tag}] {fields[tag]}" for tag in order) + "\n[FIM]"
