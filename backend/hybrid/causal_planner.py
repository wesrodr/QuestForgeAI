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
    def to_dict(self): return asdict(self)

def build_causal_plan(intent: str, target: str, event: str, obstacle: str, reward: str, difficulty: str,
                      requester: str = "respons\u00e1vel local", location: str = "") -> CausalPlan:
    event=event.strip().rstrip("."); target=target.strip(); obstacle=obstacle.strip().rstrip(".")
    normalized=event.casefold()
    state=next((word for word in ("desapareceu","falhou","perdeu acesso","foi danificado","foi interrompida","est\u00e1 bloqueado") if word in normalized),"problema ativo")
    problem=f"problem:{event}"; target_state=f"target:{target}"; overcome=f"obstacle:overcome:{obstacle}"
    goal=f"goal:{intent}:{target}"; resolved=f"problem:resolved:{event}"; verified=f"success:verified:{target}"
    initial=("mission:active",problem,target_state)
    actions=(CausalAction("superar_obstaculo",("mission:active",target_state),(overcome,),target),
             CausalAction(f"executar_{intent}",(problem,target_state,overcome),(goal,),target),
             CausalAction("verificar_resultado",(goal,),(resolved,verified),target))
    return CausalPlan(initial,event,target,requester,f"resolver {event}",event,"A atividade relacionada permanece amea\u00e7ada",goal,target,actions,
        (obstacle,),(resolved,verified),(resolved,verified),reward,difficulty,
        entity_state=state,event=event,location=location,cause="causa subjacente ainda n\u00e3o identificada",action=intent,action_target=target,
        purpose="solucionar o problema central",reward_unlock_condition=verified)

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
    if len(plan.obstacles)!=1 or not plan.obstacles[0].strip(): errors.append("obstacle_missing")
    elif not any(a.name=="superar_obstaculo" and a.entity==plan.target and a.effects==(f"obstacle:overcome:{plan.obstacles[0]}",) for a in plan.actions): errors.append("obstacle_not_linked_to_target")
    if not plan.actions: errors.append("actions_missing")
    for i,a in enumerate(plan.actions):
        missing=set(a.preconditions)-state
        if missing: errors.append(f"impossible_precondition:{i}"); break
        state.update(a.effects)
    if not set(plan.success_conditions)<=state: errors.append("success_unreachable")
    if not set(plan.desired_final_state)<=state: errors.append("final_state_unreachable")
    if not plan.reward or not any(x.startswith("success:verified:") for x in plan.success_conditions): errors.append("reward_not_caused_by_success")
    if len({a.name for a in plan.actions})!=len(plan.actions): errors.append("duplicate_or_circular_actions")
    return errors
