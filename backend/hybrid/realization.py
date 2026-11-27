"""Realização em português a partir de um único plano semântico."""

from __future__ import annotations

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


def realize(request: dict, plan: NarrativePlan, variant: int = 0) -> dict:
    theme = request["theme"]
    difficulty = request["difficulty"]
    mission_type = request["type"]
    universe = request.get("universe", "")
    description = request.get("description", "")
    constraints = request.get("constraints", "")
    setting = universe or theme
    titles = {
        "investigar": ["A origem do evento", "Pistas sob pressão", "O relato incompleto", "Evidências em conflito"],
        "localizar": ["Em busca do alvo", "O último sinal", "Pistas até o destino", "Além do ponto de acesso"],
        "recuperar": ["O recurso perdido", "Retirada em segurança", "Antes da próxima etapa", "O caminho de volta"],
        "proteger": ["Até o destino seguro", "Uma rota protegida", "Manter a passagem", "Proteção sob pressão"],
        "transportar": ["Travessia em segurança", "A rota de retirada", "Chegada antes do prazo", "O grupo precisa avançar"],
        "reparar": ["Sistema em risco", "Restaurar o funcionamento", "A falha principal", "Reparo sob pressão"],
        "negociar": ["Termos para um acordo", "Interesses em conflito", "Uma decisão compartilhada", "A mesa de negociação"],
        "impedir": ["Antes que a ameaça avance", "Interromper a sequência", "O prazo da operação", "Evitar novos danos"],
        "explorar": ["Rota não mapeada", "O ponto de referência", "Além da passagem", "Mapear o percurso"],
        "criar": ["Um plano em comum", "Etapas para avançar", "O acordo de execução", "Decisão entre as partes"],
    }
    variants = titles[plan.intent]
    title = f"{variants[variant % len(variants)]} — {theme}"
    context_parts = [f"No universo de {setting}, {plan.conflict[0].lower() + plan.conflict[1:]}"]
    if description:
        context_parts = [description.rstrip("."), f"Nesse cenário, {plan.conflict[0].lower() + plan.conflict[1:]}"]
    feature_phrases = [FEATURE_CONTEXT[name] for name in plan.features if name in FEATURE_CONTEXT][:2]
    if feature_phrases:
        context_parts.append("A ambientação envolve " + " e ".join(feature_phrases))
    context = ". ".join(part.rstrip(".") for part in context_parts) + "."
    if plan.secondary_intent:
        objective = (f"{INTENTS[plan.intent]['verb'].capitalize()} {plan.target}; depois, "
                     f"{INTENTS[plan.secondary_intent]['verb']} {plan.secondary_target}. "
                     f"A missão estará concluída quando {plan.success} e {plan.secondary_success}"
                     + (", após o grupo cumprir uma etapa intermediária antes do prazo." if difficulty.casefold() == "difícil" else "."))
    else:
        objective = (f"{INTENTS[plan.intent]['verb'].capitalize()} {plan.target}; a tarefa estará concluída quando {plan.success}"
                     + (", após o grupo cumprir uma etapa intermediária antes do prazo." if difficulty.casefold() == "difícil" else "."))
    obstacle = plan.obstacle
    if difficulty.casefold() == "média":
        obstacle += " Além disso, uma informação importante só pode ser confirmada por uma segunda fonte."
    elif difficulty.casefold() == "difícil":
        obstacle += " O grupo também precisa cumprir uma etapa intermediária antes do prazo, sem comprometer a segurança dos envolvidos."
    if constraints:
        obstacle += f" Restrições da missão: {constraints.rstrip('.')}."
    reward = plan.reward
    fields = {
        "TEMA": theme,
        "DIFICULDADE": difficulty,
        "TIPO": mission_type,
        "TITULO": title,
        "CONTEXTO": context,
        "OBJETIVO": objective,
        "OBSTACULO": obstacle,
        "RECOMPENSA": reward,
    }
    return fields


def serialize_text(fields: dict[str, str]) -> str:
    order = ("TEMA", "DIFICULDADE", "TIPO", "TITULO", "CONTEXTO", "OBJETIVO", "OBSTACULO", "RECOMPENSA")
    return "\n".join(f"[{tag}] {fields[tag]}" for tag in order) + "\n[FIM]"
