"""API pública do gerador neuro-simbólico offline."""

from __future__ import annotations

import random
from dataclasses import dataclass

import torch

from backend.hybrid.constraints import NarrativePlan, validate_plan
from backend.hybrid.context_interpreter import interpret
from backend.hybrid.knowledge_base import INTENTS, OBSTACLES, REWARDS
from backend.hybrid.neural_model import INTENT_LABELS, NarrativePlanner, allowed_intents_for_type, infer_intent, intent_groups_for_type
from backend.hybrid.realization import realize, serialize_text
from backend.hybrid.validation import validate_mission


@dataclass
class MissionRequest:
    theme: str
    mission_type: str
    difficulty: str = "Média"
    description: str = ""
    universe: str = ""
    constraints: str = ""
    seed: int | None = None


class QuestForgeHybrid:
    def __init__(self, planner: NarrativePlanner | None = None):
        self.planner = planner or NarrativePlanner()
        self.planner.eval()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            self.random_planner = NarrativePlanner()
        self.random_planner.eval()

    def generate_one(self, request: MissionRequest, mode: str = "neural") -> dict:
        required = {"theme": request.theme, "mission_type": request.mission_type, "difficulty": request.difficulty}
        if any(not isinstance(v, str) or not v.strip() for v in required.values()):
            raise ValueError("Tema, tipo e dificuldade são obrigatórios e não podem estar vazios.")
        if request.difficulty.casefold() not in {"fácil", "média", "difícil"}:
            raise ValueError("Dificuldade deve ser Fácil, Média ou Difícil.")
        rng = random.Random(request.seed)
        torch_gen = torch.Generator().manual_seed(request.seed if request.seed is not None else random.SystemRandom().randrange(2**63))
        context = interpret(request.theme, request.mission_type, request.description, request.universe, request.constraints)
        if mode not in {"neural", "random_weights", "uniform"}:
            raise ValueError("mode deve ser neural, random_weights ou uniform.")
        if mode == "random_weights":
            active_model = self.random_planner
            use_neural = True
        else:
            active_model = self.planner
            use_neural = mode == "neural"
        intent, probabilities = infer_intent(active_model, request.theme, request.mission_type, request.difficulty, request.description, request.universe, request.constraints, torch_gen, use_neural)
        target_by_intent = {
            "investigar": "a causa do evento e uma evidência que a confirme",
            "localizar": "a pessoa ou o objeto mencionado no relato",
            "recuperar": "o recurso necessário para resolver a crise",
            "proteger": "as pessoas ameaçadas durante a operação",
            "transportar": "o grupo até o destino seguro indicado",
            "reparar": "o sistema que mantém o local em funcionamento",
            "negociar": "um acordo que respeite os limites das partes",
            "impedir": "a ameaça descrita antes que cause novos danos",
            "explorar": "uma rota segura até o ponto de referência",
            "criar": "um plano executável aceito pelos envolvidos",
        }
        if request.description.strip():
            contextual_targets = {
                "investigar": "a causa do fenômeno descrito",
                "localizar": "o elemento mencionado na descrição",
                "recuperar": "o recurso relacionado à situação descrita",
                "proteger": "as pessoas envolvidas na situação descrita",
                "transportar": "o grupo até um local seguro no cenário descrito",
                "reparar": "o sistema afetado pela situação descrita",
                "negociar": "um acordo que resolva a situação descrita",
                "impedir": "a ameaça indicada na descrição",
                "explorar": "uma rota segura no local descrito",
                "criar": "um plano para responder à situação descrita",
            }
            target_by_intent = contextual_targets
        target = target_by_intent[intent]
        request_intents = allowed_intents_for_type(request.mission_type)
        is_compound = any(marker in request.mission_type.casefold() for marker in (" e ", "+", "composta"))
        secondary_intent = None
        secondary_target = ""
        secondary_success = ""
        if is_compound and len(request_intents) > 1:
            groups = intent_groups_for_type(request.mission_type)
            distinct_components = [group for group in reversed(groups) if intent not in group and any(candidate != intent for candidate in group)]
            secondary_pool = distinct_components[0] if distinct_components else (groups[-1] if len(groups) > 1 else request_intents)
            secondary_candidates = [candidate for candidate in secondary_pool if candidate != intent]
            if not secondary_candidates:
                secondary_candidates = [candidate for candidate in request_intents if candidate != intent]
            if probabilities:
                secondary_intent = max(secondary_candidates, key=lambda candidate: probabilities[INTENT_LABELS.index(candidate)])
            else:
                secondary_intent = secondary_candidates[0]
            secondary_target = target_by_intent.get(secondary_intent, {
                "investigar": "a causa do evento", "localizar": "o alvo indicado", "recuperar": "o recurso necessário",
                "proteger": "as pessoas envolvidas", "transportar": "o grupo até um local seguro", "reparar": "o sistema afetado",
                "negociar": "um acordo entre as partes", "impedir": "a ameaça em curso", "explorar": "a rota até o destino", "criar": "um plano de ação",
            }[secondary_intent])
            secondary_success = INTENTS[secondary_intent]["success"]
        description = request.description.strip()
        if description:
            conflict_by_intent = {
                "investigar": "a causa do fenômeno ainda não foi identificada",
                "localizar": "o último registro do alvo termina dentro da área descrita",
                "recuperar": "o recurso necessário foi deixado na área afetada",
                "proteger": "as pessoas envolvidas continuam expostas ao risco",
                "transportar": "o grupo precisa atravessar o local para chegar em segurança",
                "reparar": "a falha no sistema impede uma resposta segura",
                "negociar": "as partes discordam sobre como responder ao problema",
                "impedir": "a ameaça descrita continua ativa",
                "explorar": "ainda não existe uma rota segura pelo local",
                "criar": "as equipes envolvidas ainda não concordaram sobre as próximas etapas",
            }
            conflict = conflict_by_intent[intent]
        else:
            conflict_by_intent = {
                "investigar": "um fenômeno recente ainda não teve sua causa identificada",
                "localizar": "uma pessoa ou um recurso desapareceu sem deixar uma rota clara",
                "recuperar": "um recurso necessário foi perdido durante uma operação",
                "proteger": "uma comunidade está exposta a uma ameaça crescente",
                "transportar": "um grupo precisa deixar uma área de risco",
                "reparar": "um sistema essencial deixou de funcionar",
                "negociar": "dois grupos precisam resolver um impasse",
                "impedir": "uma ameaça pode causar novos danos se não for interrompida",
                "explorar": "uma rota até um ponto de referência continua desconhecida",
                "criar": "as partes envolvidas ainda não definiram um plano comum",
            }
            conflict = conflict_by_intent[intent]
        setting = request.universe or request.theme
        success = INTENTS[intent]["success"]
        plan = NarrativePlan(intent, target, setting, conflict, OBSTACLES[intent], success, REWARDS[intent], request.difficulty, tuple(context["features"]), secondary_intent, secondary_target, secondary_success)
        plan_errors = validate_plan(plan)
        if plan_errors:
            raise RuntimeError(f"Não foi possível construir plano consistente: {plan_errors}")
        fields = realize({"theme": request.theme, "type": request.mission_type, "difficulty": request.difficulty,
                          "description": request.description, "universe": request.universe, "constraints": request.constraints}, plan, rng.randrange(4))
        text = serialize_text(fields)
        validation = validate_mission(text, request.theme, request.mission_type, plan)
        if not validation["valid"]:
            raise RuntimeError(f"Missão rejeitada pelas restrições: {validation['errors']}")
        return {"strategy": "QuestForge neuro-simbólico", "text": text, "fields": fields, "plan": plan.to_dict(), "context": context, "neural_intent_probabilities": probabilities, "validation": validation, "seed": request.seed}

    def generate(self, request: MissionRequest, count: int = 1) -> list[dict]:
        if isinstance(count, bool) or not isinstance(count, int) or count < 1 or count > 100:
            raise ValueError("count deve estar entre 1 e 100.")
        results = []
        base_seed = request.seed
        for i in range(count):
            seed = None if base_seed is None else base_seed + i
            current = MissionRequest(request.theme, request.mission_type, request.difficulty, request.description, request.universe, request.constraints, seed)
            results.append(self.generate_one(current))
        return results
