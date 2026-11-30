"""API pública do gerador neuro-simbólico offline."""

from __future__ import annotations

import random
import re
import unicodedata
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


def _signature_text(value: str) -> str:
    value=unicodedata.normalize("NFD",value.casefold())
    value="".join(ch for ch in value if unicodedata.category(ch)!="Mn")
    return " ".join(re.findall(r"[a-z0-9]+",value))


def _mission_signatures(result: dict) -> tuple[str, str, str]:
    plan=result.get("plan",{}); narrative=result.get("narrative_plan",{}); causal=result.get("causal_plan",{})
    exact=_signature_text(result.get("text",""))
    plan_sig="|".join(_signature_text(str(value)) for value in (
        result.get("context_id") or "",plan.get("intent",""),plan.get("target",""),
        narrative.get("event",""),narrative.get("obstacle","")
    ))
    route=tuple(action.get("name","") for action in causal.get("actions",[]))
    facts=narrative.get("facts",{})
    target_tokens=set(_signature_text(plan.get("target","")).split())
    event_shape=[token for token in _signature_text(narrative.get("event","")).split() if token not in target_tokens and len(token)>3]
    obstacle_shape=[token for token in _signature_text(narrative.get("obstacle","")).split() if token not in target_tokens and len(token)>3]
    causal_sig="|".join((_signature_text(result.get("context_id") or ""),_signature_text(plan.get("intent","")),
        _signature_text(narrative.get("predefined_context_event_kind","") or facts.get("event_kind","") or ""),
        _signature_text(narrative.get("causal_strategy","") or ""),",".join(route),
        " ".join(event_shape)," ".join(obstacle_shape)))
    return exact,plan_sig,causal_sig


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
    def __init__(self, planner: NarrativePlanner | None = None, knowledge: dict | None = None,
                 composition_mode: str = "official"):
        if composition_mode not in {"official", "combinatorial"}:
            raise ValueError("composition_mode deve ser official ou combinatorial.")
        self.planner = planner or NarrativePlanner()
        # Optional isolated knowledge injection is used by local experiments only.
        # The default remains the official on-disk production knowledge base.
        self.knowledge = knowledge
        self.composition_mode = composition_mode
        self.planner.eval()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            self.random_planner = NarrativePlanner()
        self.random_planner.eval()

    def generate_one(self, request: MissionRequest, mode: str = "neural", exclude_frame_ids=None) -> dict:
        from backend.hybrid.semantic_planner import build_semantic_plan, validate_semantic_realization
        from backend.hybrid.combinatorial_planner import compose_narrative, validate_combinatorial_realization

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
        intent_override = None
        if self.composition_mode == "combinatorial" and predefined_context and request.mission_type.casefold() == "sobrevivência":
            # Recovery is reserved for a missing/lost entity; for other event
            # kinds the neural selector chooses between safeguarding and escort.
            if predefined_context.get("event_kind") != "missing":
                intent_override = ["proteger", "transportar"]
        intent, probabilities = infer_intent(
            active_model, request.theme, request.mission_type, request.difficulty,
            request.description, request.universe, request.constraints, rng,
            use_neural=mode != "uniform",
            context_features=tuple(predefined_context["features"]) if predefined_context else (),
            avoid_intent=request.avoid_intent,
            allowed_intents_override=intent_override,
        )
        knowledge = self.knowledge if self.knowledge is not None else load_knowledge()
        excluded = set(exclude_frame_ids or ())
        last_errors = []
        for attempt in range(3):
            bundle = build_semantic_plan(
                theme=request.theme, mission_type=request.mission_type, difficulty=request.difficulty,
                description=request.description, universe=request.universe, constraints=request.constraints,
                intent=intent, rng=rng, knowledge=knowledge, features=tuple(context["features"]),
                excluded_frame_ids=excluded,
                predefined_context=predefined_context,
                allow_related_frame=self.composition_mode != "combinatorial",
            )
            if (self.composition_mode == "combinatorial" and predefined_context
                    and request.mission_type.casefold() == "sobrevivência"
                    and bundle["plan"].intent == "transportar"
                    and predefined_context.get("event_kind") != "missing"):
                subject = str(predefined_context.get("subject", "")).casefold()
                transportable_subject = any(role in subject for role in (
                    "equipe", "grupo", "pessoa", "explorador", "tripula", "morador", "colono",
                    "caravana", "mensageiro", "viajante", "representante", "sobrevivente"))
                if not transportable_subject:
                    # Transportation needs a person or group grounded in the
                    # selected event; otherwise survival protection is the
                    # compatible response the semantic layer can support.
                    bundle["plan"].intent = "proteger"
            # Type-level safeguards inside the semantic planner can narrow the
            # neural proposal (for example, diplomacy excludes an investigation).
            # The composer must follow the realized plan intent, never the rejected
            # pre-safeguard proposal.
            intent = bundle["plan"].intent
            composition = None
            if self.composition_mode == "combinatorial":
                bundle, composition = compose_narrative(bundle, intent=intent, rng=rng,
                    context=predefined_context, difficulty=request.difficulty, seed=request.seed)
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
                causal_route=composition["causal_route"] if composition else None,
                cause=narrative.get("causal_structure",{}).get("cause","") if composition else "",
                motivation=narrative.get("motivation","") if composition else "",
                consequence=narrative.get("consequence","") if composition else "",
                purpose=composition["strategy"] if composition else "",
                obstacles=tuple(narrative.get("difficulty_plan", {}).get("obstacles", ())) if composition else None,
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
            combinatorial_errors = validate_combinatorial_realization(
                request={"theme": request.theme, "mission_type": request.mission_type,
                         "difficulty": request.difficulty}, plan=plan, narrative=narrative, fields=fields,
            ) if composition else []
            if causal_errors or not validation["valid"] or semantic_errors or combinatorial_errors:
                last_errors = causal_errors + validation["errors"] + semantic_errors + combinatorial_errors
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
                "combinatorial_validation": ({"valid": True, "errors": []} if composition else None),
                "composition": composition,
            }
        raise RuntimeError(f"Plano contextual rejeitado após no máximo 3 tentativas: {last_errors}")

    def generate(self, request: MissionRequest, count: int = 1) -> list[dict]:
        if isinstance(count, bool) or not isinstance(count, int) or count < 1 or count > 100:
            raise ValueError("count deve estar entre 1 e 100.")
        results = []
        used_frame_ids = set()
        seen_exact=set(); seen_plans=set(); seen_causal=set()
        base_seed = request.seed
        for i in range(count):
            seed = None if base_seed is None else base_seed + i
            current = MissionRequest(request.theme, request.mission_type, request.difficulty, request.description, request.universe, request.constraints, seed, request.context_id, request.avoid_intent)
            result=None; attempts=0; duplicate_reason=None; intent_avoidance_retries=[]
            for attempt in range(4):
                attempts=attempt+1
                attempt_request=current
                if intent_avoidance_retries:
                    attempt_request=MissionRequest(request.theme,request.mission_type,request.difficulty,
                        request.description,request.universe,request.constraints,seed,request.context_id,
                        intent_avoidance_retries[-1])
                try:
                    candidate=self.generate_one(attempt_request,exclude_frame_ids=used_frame_ids)
                except RuntimeError:
                    # Exhausting frame exclusions may make the fallback premise
                    # fail a validator. Retry once at the same root seed with the
                    # unfiltered base; never mutate the request seed.
                    if not used_frame_ids:
                        raise
                    candidate=self.generate_one(current,exclude_frame_ids=set())
                    duplicate_reason="excluded_alternatives_failed_validation"
                signatures=_mission_signatures(candidate)
                if signatures[0] not in seen_exact and signatures[1] not in seen_plans and signatures[2] not in seen_causal:
                    result=candidate
                    duplicate_reason=None
                    break
                duplicate_reason=("exact_text" if signatures[0] in seen_exact else
                                  "same_narrative_plan" if signatures[1] in seen_plans else "same_causal_structure")
                allowed=allowed_intents_for_type(request.mission_type)
                duplicate_intent=candidate.get("plan",{}).get("intent")
                if request.avoid_intent is None and len(allowed)>1 and duplicate_intent in allowed:
                    intent_avoidance_retries.append(duplicate_intent)
                duplicate_frame=candidate.get("narrative_plan",{}).get("frame_id")
                if duplicate_frame:
                    used_frame_ids.add(duplicate_frame)
                can_avoid_intent=request.avoid_intent is None and len(allowed)>1
                if (not duplicate_frame and not can_avoid_intent) or attempt==3:
                    result=candidate
                    break
            if result is None:
                result=candidate
            signatures=_mission_signatures(result)
            unique=(signatures[0] not in seen_exact and signatures[1] not in seen_plans and signatures[2] not in seen_causal)
            result["deduplication"]={"status":"unique" if unique else "space_exhausted","attempts":attempts,
                "duplicate_reason":None if unique else duplicate_reason,"root_seed":seed,"seed_changed":False,
                "intent_avoidance_retries":intent_avoidance_retries,"attempt_limit":4}
            results.append(result)
            seen_exact.add(signatures[0]); seen_plans.add(signatures[1]); seen_causal.add(signatures[2])
        return results
