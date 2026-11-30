import unittest
from dataclasses import replace
from pathlib import Path

from backend.hybrid.causal_planner import build_causal_plan, validate_causal_plan
from backend.hybrid.combinatorial_planner import validate_combinatorial_realization
from backend.hybrid.constraints import NarrativePlan
from backend.hybrid.generator import MissionRequest, QuestForgeHybrid
from backend.hybrid.neural_model import load_planner
from backend.hybrid.realization import serialize_text
from backend.hybrid.validation import validate_mission

CHECKPOINT=Path(__file__).resolve().parents[2]/"checkpoints"/"hybrid"/"narrative_planner_best_v2.pt"

class CombinatorialPlannerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine=QuestForgeHybrid(load_planner(CHECKPOINT),composition_mode="combinatorial")

    def test_combinatorial_plan_is_reproducible_for_same_seed(self):
        request=MissionRequest("Fantasia","Exploração","Médio",seed=33411,context_id="ruinas-magicas")
        a=self.engine.generate_one(request); b=self.engine.generate_one(request)
        self.assertEqual(a["text"],b["text"])
        self.assertEqual(a["causal_plan"]["causal_route"],b["causal_plan"]["causal_route"])
        self.assertEqual(a["seed"],request.seed)
        self.assertTrue(a["combinatorial_validation"]["valid"])

    def test_negative_structurally_complete_mission_has_broken_causal_links(self):
        plan=NarrativePlan("explorar","rota até a torre","Fantasia","um portal abriu","acesso difícil","rota mapeada","apoio local","Médio",())
        fields={"TEMA":"Fantasia","DIFICULDADE":"Médio","TIPO":"Exploração","TITULO":"A festa da colheita",
          "CONTEXTO":"Um portal abriu perto da floresta e altera o caminho.",
          "OBJETIVO":"Organizar uma festa para os moradores.",
          "OBSTACULO":"O dragão exige uma senha para liberar o castelo.",
          "RECOMPENSA":"Após a conclusão, o rei concede uma medalha pela vitória no torneio."}
        self.assertTrue(validate_mission(serialize_text(fields),"Fantasia","Exploração",plan)["valid"])
        narrative={"causal_structure":{"trigger":"um portal abriu","strategy":"mapear_por_segmentos","reward_condition":"rota mapeada"}}
        errors=validate_combinatorial_realization(request={"theme":"Fantasia","mission_type":"Exploração","difficulty":"Médio"},plan=plan,narrative=narrative,fields=fields)
        self.assertIn("goal_disconnected_from_target",errors)
        self.assertIn("obstacle_disconnected_from_target",errors)
        self.assertIn("reward_disconnected_from_target",errors)

    def test_causal_route_is_explicit_and_validator_rejects_broken_order(self):
        route=("inspecionar_segmento","registrar_referencia","verificar_retorno")
        plan=build_causal_plan("explorar","a rota segura","um portal abriu","o acesso está limitado","o mapa fica registrado","Médio",causal_route=route)
        self.assertEqual(validate_causal_plan(plan),[])
        broken=replace(plan,causal_route=("pular_etapas",))
        self.assertIn("causal_route_not_preserved",validate_causal_plan(broken))

    def test_bounded_batch_does_not_change_seed_and_reports_exhaustion(self):
        request=MissionRequest("Fantasia","Exploração","Médio",seed=44200,context_id="aldeia-dragoes")
        results=self.engine.generate(request,40)
        self.assertEqual([x["seed"] for x in results],list(range(44200,44240)))
        self.assertTrue(all(x["deduplication"]["seed_changed"] is False for x in results))
        self.assertTrue(all(x["deduplication"]["attempts"]<=4 for x in results))
        self.assertTrue(any(x["deduplication"]["status"]=="space_exhausted" for x in results))

if __name__=="__main__": unittest.main()
