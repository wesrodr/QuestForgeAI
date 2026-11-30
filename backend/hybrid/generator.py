"""API pública do gerador neuro-simbólico offline."""

from __future__ import annotations

import random
from dataclasses import dataclass

import torch

from backend.hybrid.constraints import validate_plan
from backend.hybrid.context_interpreter import interpret
from backend.hybrid.knowledge_base import INTENTS
from backend.hybrid.neural_model import INTENT_LABELS, NarrativePlanner, allowed_intents_for_type, infer_intent, intent_groups_for_type
from backend.hybrid.realization import realize, serialize_text
from backend.hybrid.validation import validate_mission
from backend.hybrid.world_knowledge import load_knowledge
from backend.hybrid.causal_planner import build_causal_plan, validate_causal_plan
from backend.hybrid.predefined_contexts import context_for


@dataclass
class MissionRequest:
    theme: str
    mission_type: str
    difficulty: str = "Média"
    description: str = ""
    universe: str = ""
    constraints: str = ""
    seed: int | None = None
    context_id: str | None = None
    avoid_intent: str | None = None


class QuestForgeHybrid:
    def __init__(self, planner: NarrativePlanner | None = None):
        self.planner = planner or NarrativePlanner()
        self.planner.eval()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            self.random_planner = NarrativePlanner()
        self.random_planner.eval()

    def generate_one(self, request: MissionRequest, mode: str = "neural", exclude_frame_ids=None) -> dict:
        from backend.hybrid.semantic_planner import build_semantic_plan, validate_semantic_realization

        required = {"theme": request.theme, "mission_type": request.mission_type, "difficulty": request.difficulty}
        if any(not isinstance(value, str) or not value.strip() for value in required.values()):
            raise ValueError("Tema, tipo e dificuldade são obrigatórios e não podem estar vazios.")
        if request.difficulty.casefold() not in {"fácil", "médio", "média", "difícil"}:
            raise ValueError("Dificuldade deve ser Fácil, Médio ou Difícil.")
        if mode not in {"neural", "random_weights", "uniform"}:
            raise ValueError("mode deve ser neural, random_weights ou uniform.")
        predefined_context = context_for(request.theme, request.context_id)
        rng = random.Random(request.seed)
        context = interpret(request.theme, request.mission_type, request.description, request.universe, request.constraints)
        active_model = self.random_planner if mode == "random_weights" else self.planner
        intent, probabilities = infer_intent(
            active_model, request.theme, request.mission_type, request.difficulty,
            request.description, request.universe, request.constraints, rng,
            use_neural=mode != "uniform",
            context_features=tuple(predefined_context["features"]) if predefined_context else (),
            avoid_intent=request.avoid_intent,
        )
        knowledge = load_knowledge()
        excluded = set(exclude_frame_ids or ())
        last_errors = []
        for attempt in range(3):
            bundle = build_semantic_plan(
                theme=request.theme, mission_type=request.mission_type, difficulty=request.difficulty,
                description=request.description, universe=request.universe, constraints=request.constraints,
                intent=intent, rng=rng, knowledge=knowledge, features=tuple(context["features"]),
                excluded_frame_ids=excluded,
                predefined_context=predefined_context,
            )
            plan, narrative = bundle["plan"], bundle["narrative"]
            request_intents = allowed_intents_for_type(request.mission_type)
            is_official_intrigue = request.mission_type.casefold() == "diplomacia e intriga social"
            is_compound = not is_official_intrigue and any(marker in request.mission_type.casefold() for marker in (" e ", "+", "composta"))
            if is_compound and len(request_intents) > 1:
                groups = intent_groups_for_type(request.mission_type)
                distinct = [group for group in reversed(groups) if plan.intent not in group and any(x != plan.intent for x in group)]
                pool = distinct[0] if distinct else (groups[-1] if len(groups) > 1 else request_intents)
                candidates = [candidate for candidate in pool if candidate != plan.intent]
                if not candidates:
                    candidates = [candidate for candidate in request_intents if candidate != plan.intent]
                if candidates:
                    secondary = max(candidates, key=lambda candidate: probabilities[INTENT_LABELS.index(candidate)]) if probabilities else candidates[0]
                    plan.secondary_intent = secondary
                    plan.secondary_target = f"etapa complementar relacionada a {plan.target}"
                    plan.secondary_success = INTENTS[secondary]["success"]
            plan_errors = validate_plan(plan)
            if plan_errors:
                last_errors = plan_errors
                if narrative.get("frame_id"):
                    excluded.add(narrative["frame_id"])
                    continue
                break
            causal_plan = build_causal_plan(
                plan.intent, plan.target, narrative["event"], narrative["obstacle"], narrative["reward"],
                request.difficulty, requester=narrative.get("actor") or "grupo responsável pelo cenário",
                location=narrative.get("location") or "",
            )
            causal_errors = validate_causal_plan(causal_plan)
            fields = realize(
                {"theme": request.theme, "type": request.mission_type, "difficulty": request.difficulty,
                 "description": request.description, "universe": request.universe, "constraints": request.constraints},
                plan, rng.randrange(4), causal_plan=causal_plan, narrative=narrative,
            )
            validation = validate_mission(serialize_text(fields), request.theme, request.mission_type, plan)
            semantic_errors = validate_semantic_realization(
                {"theme": request.theme, "mission_type": request.mission_type, "description": request.description,
                 "universe": request.universe, "constraints": request.constraints}, plan, narrative, fields,
            )
            if causal_errors or not validation["valid"] or semantic_errors:
                last_errors = causal_errors + validation["errors"] + semantic_errors
                if narrative.get("frame_id"):
                    excluded.add(narrative["frame_id"])
                    continue
                break
            context["selected_domain"] = narrative.get("domain_id")
            context["selected_frame"] = narrative.get("frame_id")
            context["event_facts"] = narrative.get("facts", {})
            context["contextual_policy"] = "descrição do usuário" if request.description.strip() else ("universo explícito" if request.universe.strip() else "tema")
            if predefined_context:
                context["predefined_context_id"] = predefined_context["id"]
                context["contextual_policy"] = "contexto temático estruturado"
            return {
                "strategy": "QuestForgeAI v24 neuro-simbólico",
                "text": serialize_text(fields), "fields": fields, "plan": plan.to_dict(),
                "causal_plan": causal_plan.to_dict(), "context": context,
                "narrative_plan": narrative, "neural_intent_probabilities": probabilities,
                "context_id": predefined_context["id"] if predefined_context else None,
                "validation": validation, "causal_validation": {"valid": True, "errors": []},
                "semantic_validation": {"valid": True, "errors": []}, "seed": request.seed,
            }
        raise RuntimeError(f"Plano contextual rejeitado após no máximo 3 tentativas: {last_errors}")

    def generate(self, request: MissionRequest, count: int = 1) -> list[dict]:
        if isinstance(count, bool) or not isinstance(count, int) or count < 1 or count > 100:
            raise ValueError("count deve estar entre 1 e 100.")
        results = []
        used_frame_ids = set()
        base_seed = request.seed
        for i in range(count):
            seed = None if base_seed is None else base_seed + i
            current = MissionRequest(request.theme, request.mission_type, request.difficulty, request.description, request.universe, request.constraints, seed, request.context_id)
            result = self.generate_one(current, exclude_frame_ids=used_frame_ids)
            results.append(result)
            frame_id = result.get("narrative_plan", {}).get("frame_id")
            if frame_id:
                used_frame_ids.add(frame_id)
        return results
