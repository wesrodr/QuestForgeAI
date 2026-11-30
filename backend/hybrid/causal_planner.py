"""Planejador causal leve: ações STRIPS, pré-condições e estado final."""
from __future__ import annotations
from dataclasses import asdict, dataclass

@dataclass
class CausalAction:
    name: str
    preconditions: tuple[str, ...]
    effects: tuple[str, ...]
    entity: str

@dataclass
class CausalPlan:
    initial_state: tuple[str, ...]
    trigger: str
    affected_character: str
    requester: str
    motivation: str
    central_problem: str
    consequence: str
    goal: str
    target: str
    actions: tuple[CausalAction, ...]
    obstacles: tuple[str, ...]
    success_conditions: tuple[str, ...]
    desired_final_state: tuple[str, ...]
    reward: str
    difficulty: str
    entity_state: str = ""
    event: str = ""
    location: str = ""
    cause: str = ""
    action: str = ""
    action_target: str = ""
    purpose: str = ""
    reward_unlock_condition: str = ""
    causal_route: tuple[str, ...] = ()
    def to_dict(self): return asdict(self)

def build_causal_plan(intent: str, target: str, event: str, obstacle: str, reward: str, difficulty: str,
                      requester: str = "respons\u00e1vel local", location: str = "",
                      causal_route: tuple[str, ...] | None = None,
                      cause: str = "", motivation: str = "", consequence: str = "", purpose: str = "",
                      obstacles: tuple[str, ...] | None = None) -> CausalPlan:
    event=event.strip().rstrip("."); target=target.strip(); obstacle=obstacle.strip().rstrip(".")
    obstacle_items=tuple(x.strip().rstrip(".") for x in (obstacles or (obstacle,)) if x.strip())
    overcome_effects=tuple(f"obstacle:overcome:{item}" for item in obstacle_items)
    normalized=event.casefold()
    state=next((word for word in ("desapareceu","falhou","perdeu acesso","foi danificado","foi interrompida","est\u00e1 bloqueado") if word in normalized),"problema ativo")
    problem=f"problem:{event}"; target_state=f"target:{target}"; overcome=f"obstacle:overcome:{obstacle}"
    goal=f"goal:{intent}:{target}"; resolved=f"problem:resolved:{event}"; verified=f"success:verified:{target}"
    initial=("mission:active",problem,target_state)
    if causal_route:
        actions_list=[CausalAction("superar_obstaculos",("mission:active",target_state),overcome_effects,target)]
        previous=()
        for index,stage in enumerate(causal_route):
            stage_effect=f"route:{index}:{stage}:{target}"
            required=tuple((problem,target_state)+overcome_effects+previous)
            actions_list.append(CausalAction(stage,required,(stage_effect,),target))
            previous=(stage_effect,)
        actions_list.extend((CausalAction(f"executar_{intent}",(problem,target_state)+previous,(goal,),target),
                             CausalAction("verificar_resultado",(goal,),(resolved,verified),target)))
        actions=tuple(actions_list)
    else:
        actions=(CausalAction("superar_obstaculos",("mission:active",target_state),overcome_effects,target),
                 CausalAction(f"executar_{intent}",(problem,target_state,overcome),(goal,),target),
                 CausalAction("verificar_resultado",(goal,),(resolved,verified),target))
    return CausalPlan(initial,event,target,requester,motivation or f"resolver {event}",event,consequence or "A atividade relacionada permanece amea\u00e7ada",goal,target,actions,
        obstacle_items,(resolved,verified),(resolved,verified),reward,difficulty,
        entity_state=state,event=event,location=location,cause=cause or "causa subjacente ainda n\u00e3o identificada",action=intent,action_target=target,
        purpose=purpose or "solucionar o problema central",reward_unlock_condition=verified,
        causal_route=tuple(causal_route or ()))

def validate_causal_plan(plan: CausalPlan) -> list[str]:
    errors=[]; state=set(plan.initial_state)
    if plan.action and plan.action != plan.goal.split(":",2)[1]: errors.append("action_intent_mismatch")
    if plan.action_target and plan.action_target != plan.target: errors.append("action_target_mismatch")
    if plan.event and plan.event != plan.trigger: errors.append("event_trigger_mismatch")
    if plan.reward_unlock_condition and plan.reward_unlock_condition not in plan.success_conditions: errors.append("reward_unlock_not_verified")
    if any(mark in plan.target.casefold() for mark in (" falhou"," desapareceu"," n\u00e3o chegou"," sumiu")): errors.append("target_is_event_sentence")
    if not plan.trigger or plan.trigger != plan.central_problem: errors.append("trigger_not_causal_to_problem")
    if not plan.target or not plan.goal: errors.append("goal_or_target_missing")
    if not plan.requester or not plan.affected_character: errors.append("entity_not_introduced")
    if not 1 <= len(plan.obstacles) <= 3 or any(not item.strip() for item in plan.obstacles): errors.append("obstacle_missing_or_count_invalid")
    else:
        expected_effects={f"obstacle:overcome:{item}" for item in plan.obstacles}
        if not any(a.name=="superar_obstaculos" and a.entity==plan.target and set(a.effects)==expected_effects for a in plan.actions): errors.append("obstacle_not_linked_to_target")
    if not plan.actions: errors.append("actions_missing")
    for i,a in enumerate(plan.actions):
        missing=set(a.preconditions)-state
        if missing: errors.append(f"impossible_precondition:{i}"); break
        state.update(a.effects)
    if not set(plan.success_conditions)<=state: errors.append("success_unreachable")
    if not set(plan.desired_final_state)<=state: errors.append("final_state_unreachable")
    if not plan.reward or not any(x.startswith("success:verified:") for x in plan.success_conditions): errors.append("reward_not_caused_by_success")
    if len({a.name for a in plan.actions})!=len(plan.actions): errors.append("duplicate_or_circular_actions")
    if plan.causal_route:
        names=[action.name for action in plan.actions]
        starter="superar_obstaculos" if "superar_obstaculos" in names else "superar_obstaculo"
        start=names.index(starter)+1 if starter in names else 0
        if tuple(names[start:start+len(plan.causal_route)])!=plan.causal_route:
            errors.append("causal_route_not_preserved")
        if len(plan.actions)<len(plan.causal_route)+3:
            errors.append("causal_route_incomplete")
    return errors
