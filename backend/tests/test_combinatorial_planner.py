import unittest
from dataclasses import replace
from pathlib import Path

from backend.hybrid.causal_planner import build_causal_plan, validate_causal_plan
from backend.hybrid.combinatorial_planner import _agreement_error, validate_combinatorial_realization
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
        self.assertNotIn("A missão termina quando",a["fields"]["OBJETIVO"])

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
        self.assertIn("obstacle_irrelevant_to_goal",errors)
        self.assertIn("obstacle_does_not_interfere_with_goal",errors)
        self.assertIn("reward_disconnected_from_target",errors)

    def test_negative_grammar_and_redundancy_are_detected(self):
        plan=NarrativePlan("criar","um plano de evacuação","Fantasia","a ponte cedeu","acesso bloqueado","plano aprovado","apoio local","Médio",())
        narrative={"causal_structure":{"trigger":"a ponte cedeu","strategy":"plano_em_etapas","reward_condition":"plano aprovado"},
                   "difficulty_plan":{"level":"Médio","step_count":3,"required_resources":"equipe","failure_consequence":"evacuação atrasada","requirements":"comparar alternativas"},
                   "objective":"O equipe cria um plano para um plano de evacuação.","obstacle":"A equipe espera de a ponte um sinal irrelevante.","reward":"a equipe recebe apoio local"}
        fields={"TEMA":"Fantasia","TIPO":"Diplomacia e intriga social","DIFICULDADE":"Médio","TITULO":"Plano de evacuação",
                "CONTEXTO":"A ponte cedeu e bloqueou a passagem.","OBJETIVO":"O equipe cria um plano para um plano de evacuação.",
                "OBSTACULO":"A equipe espera de a ponte um sinal irrelevante.","RECOMPENSA":"Após o sucesso, a equipe recebe apoio local."}
        plan.intent="criar"
        errors=validate_combinatorial_realization(request={"theme":"Fantasia","mission_type":"Diplomacia e intriga social","difficulty":"Médio"},plan=plan,narrative=narrative,fields=fields)
        self.assertIn("nested_semantic_redundancy",errors)
        self.assertIn("uncontracted_article_preposition",errors)
        self.assertIn("obstacle_irrelevant_to_goal",errors)
        self.assertIn("obstacle_has_no_interference_condition",errors)
        self.assertIn("agreement_or_interpolation_error",errors)

    def test_negative_target_is_unrelated_to_event_and_causal_fields_contradict(self):
        plan=NarrativePlan("criar","a festa de colheita","Fantasia","um portal abriu","acesso difícil","plano aprovado","apoio local","Médio",())
        narrative={"causal_structure":{"trigger":"um portal abriu","strategy":"plano_em_etapas","reward_condition":"plano aprovado",
                      "intent":"investigar","goal":"outro objetivo","obstacle":"outro obstáculo"},
                   "facts":{"object":"a torre antiga","subject":"os moradores","place":"a floresta"},
                   "difficulty_plan":{"level":"Médio","step_count":3,"required_resources":"equipe","failure_consequence":"atraso","requirements":"comparar alternativas"},
                   "objective":"Organizar a festa de colheita e obter aprovação.","obstacle":"A proposta da festa depende de requisitos ainda não acordados.","reward":"o apoio local fica disponível após a proposta aprovada"}
        fields={"TEMA":"Fantasia","TIPO":"Diplomacia e intriga social","DIFICULDADE":"Médio","TITULO":"Festa de colheita",
                "CONTEXTO":"Um portal abriu perto da floresta.","OBJETIVO":"Organizar a festa de colheita e obter aprovação.",
                "OBSTACULO":"A proposta da festa depende de requisitos ainda não acordados.","RECOMPENSA":"Após o sucesso, o apoio local fica disponível para a festa."}
        errors=validate_combinatorial_realization(request={"theme":"Fantasia","mission_type":"Diplomacia e intriga social","difficulty":"Médio"},plan=plan,narrative=narrative,fields=fields)
        self.assertIn("goal_not_linked_to_initial_event",errors)
        self.assertIn("causal_component_mismatch",errors)

    def test_difficulty_changes_operational_plan_for_same_seed(self):
        common={"theme":"Fantasia","mission_type":"Exploração","seed":958321,"context_id":"ruinas-magicas"}
        easy=self.engine.generate_one(MissionRequest(**common,difficulty="Fácil"))
        hard=self.engine.generate_one(MissionRequest(**common,difficulty="Difícil"))
        easy_plan=easy["narrative_plan"]["difficulty_plan"]
        hard_plan=hard["narrative_plan"]["difficulty_plan"]
        self.assertNotEqual(easy["narrative_plan"]["objective"],hard["narrative_plan"]["objective"])
        self.assertGreater(hard_plan["step_count"],easy_plan["step_count"])
        self.assertGreater(hard_plan["obstacle_count"],easy_plan["obstacle_count"])
        self.assertNotEqual(hard_plan["risk"],easy_plan["risk"])
        self.assertNotEqual(hard_plan["required_resources"],easy_plan["required_resources"])

    def test_agreement_heuristic_uses_explicit_gender_knowledge(self):
        for valid in ("os quatro cientistas chegaram", "o sistema est\u00e1 ativo", "uma moto ficou parada"):
            with self.subTest(valid=valid):
                self.assertFalse(_agreement_error(valid))
        for invalid in ("o equipe chegou", "a mapa foi encontrado", "as equipe chegaram"):
            with self.subTest(invalid=invalid):
                self.assertTrue(_agreement_error(invalid))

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
