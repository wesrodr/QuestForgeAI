import unittest
from dataclasses import replace
from backend.hybrid.causal_planner import build_causal_plan, validate_causal_plan

class CausalPlannerTests(unittest.TestCase):
    def make_plan(self):
        return build_causal_plan("reparar", "painel de iluminação", "o painel falhou antes da apresentação", "acesso ao depósito está bloqueado", "equipamento reserva disponibilizado", "Difícil")
    def test_valid_plan_reaches_final_state(self):
        self.assertEqual(validate_causal_plan(self.make_plan()), [])
    def test_rejects_unrelated_obstacle(self):
        p=self.make_plan(); actions=list(p.actions); actions[0]=replace(actions[0], effects=("obstacle:other",))
        self.assertIn("obstacle_not_linked_to_target", validate_causal_plan(replace(p,actions=tuple(actions))))
    def test_rejects_unreachable_success(self):
        p=self.make_plan()
        self.assertIn("success_unreachable", validate_causal_plan(replace(p,success_conditions=("never:achieved",))))
    def test_rejects_impossible_precondition(self):
        p=self.make_plan(); actions=list(p.actions); actions[0]=replace(actions[0],preconditions=("missing:fact",))
        self.assertTrue(any(x.startswith("impossible_precondition") for x in validate_causal_plan(replace(p,actions=tuple(actions)))))
