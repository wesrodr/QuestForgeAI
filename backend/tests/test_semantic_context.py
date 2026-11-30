import unittest
from pathlib import Path
from unittest.mock import patch

from backend.hybrid.generator import MissionRequest, QuestForgeHybrid
from backend.hybrid.neural_model import load_planner
from backend.hybrid.semantic_planner import validate_semantic_realization


CHECKPOINT = Path(__file__).resolve().parents[2] / "checkpoints" / "hybrid" / "narrative_planner_best_v2.pt"


class SemanticContextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = QuestForgeHybrid(load_planner(CHECKPOINT))

    def test_runner_discovery_drives_protection_objective_and_excludes_unrequested_world_facts(self):
        request = MissionRequest("Corredor", "Proteção", "Média", "Ao correr, o corredor encontrou um corpo", seed=15015)
        result = self.engine.generate_one(request)
        text = result["text"].casefold()
        self.assertIn("o corredor encontrou um corpo", text)
        self.assertIn("proteger o corredor", result["fields"]["OBJETIVO"].casefold())
        self.assertIn("corpo", result["fields"]["OBJETIVO"].casefold())
        self.assertNotIn("cristais", text)
        self.assertNotIn("subaquática", text)
        self.assertTrue(result["semantic_validation"]["valid"])

    def test_sabotage_is_realized_as_sabotage_not_generic_prevention(self):
        result = self.engine.generate_one(MissionRequest("Futebol", "Sabotagem", "Difícil", seed=25015))
        self.assertIn("sabotar", result["fields"]["OBJETIVO"].casefold())
        self.assertNotIn("Impedir a ocorrência", result["fields"]["OBJETIVO"])
        self.assertEqual(result["narrative_plan"]["action_mode"], "sabotagem")
        self.assertTrue(result["semantic_validation"]["valid"])

    def test_sabotage_semantic_validator_rejects_replaced_action(self):
        request = MissionRequest("Futebol", "Sabotagem", seed=25016)
        result = self.engine.generate_one(request)
        fields = dict(result["fields"])
        fields["OBJETIVO"] = "Impedir um problema genérico."
        errors = validate_semantic_realization(
            {"theme": request.theme, "mission_type": request.mission_type, "description": "", "universe": "", "constraints": ""},
            result["plan"], result["narrative_plan"], fields,
        )
        self.assertIn("tipo_sabotagem_realizado_com_acao_incompativel", errors)

    def test_known_sport_frames_change_causal_plans_across_seeds(self):
        results = [self.engine.generate_one(MissionRequest("Futebol", "Investigação", seed=26000 + seed)) for seed in range(40)]
        frame_ids = {item["narrative_plan"]["frame_id"] for item in results}
        conflicts = {item["plan"]["conflict"] for item in results}
        targets = {item["plan"]["target"] for item in results}
        self.assertGreaterEqual(len(frame_ids), 8)
        self.assertGreaterEqual(len(conflicts), 8)
        self.assertGreaterEqual(len(targets), 5)

    def test_batch_avoids_reusing_frame_when_alternatives_exist(self):
        results = self.engine.generate(MissionRequest("Futebol", "Organização", seed=27000), 5)
        frame_ids = [item["narrative_plan"]["frame_id"] for item in results]
        self.assertEqual(len(frame_ids), len(set(frame_ids)))

    def test_batch_preserves_avoided_intent_and_returns_distinct_missions(self):
        request = MissionRequest(
            "Fantasia", "Exploração", "Médio", seed=27010,
            context_id="floresta-criaturas", avoid_intent="explorar",
        )
        results = self.engine.generate(request, 3)
        self.assertTrue(all(item["plan"]["intent"] == "localizar" for item in results))
        signatures = {item["text"] for item in results}
        self.assertEqual(len(signatures), 3)

    def test_same_seed_is_reproducible_and_different_seeds_use_local_rng_only(self):
        request = MissionRequest("Futebol", "Investigação", seed=28000)
        first = self.engine.generate_one(request)
        repeated = self.engine.generate_one(request)
        alternatives = [self.engine.generate_one(MissionRequest("Futebol", "Investigação", seed=28001 + i)) for i in range(20)]
        self.assertEqual(first["text"], repeated["text"])
        self.assertGreater(len({item["narrative_plan"]["frame_id"] for item in alternatives}), 1)

    def test_predefined_exploration_context_uses_neural_alternatives_across_seeds(self):
        request = lambda seed: MissionRequest(
            "Fantasia", "Explora\u00e7\u00e3o", "M\u00e9dio", seed=seed, context_id="floresta-criaturas",
        )
        first = self.engine.generate_one(request(0))
        self.assertEqual(first["text"], self.engine.generate_one(request(0))["text"])
        results = [self.engine.generate_one(request(seed)) for seed in range(20)]
        intents = {item["plan"]["intent"] for item in results}
        frames = {item["narrative_plan"]["frame_id"] for item in results}
        objectives = {item["fields"]["OBJETIVO"] for item in results}
        self.assertTrue({"explorar", "localizar"}.issubset(intents))
        self.assertGreaterEqual(len(frames), 4)
        self.assertGreater(len(objectives), 2)
        for result in results:
            self.assertIn("floresta encantada abriga criaturas m\u00edticas", result["fields"]["CONTEXTO"].casefold())
            self.assertTrue(result["validation"]["valid"])
            self.assertTrue(result["causal_validation"]["valid"])
            self.assertTrue(result["semantic_validation"]["valid"])

    def test_locate_intent_targets_the_frame_entity_not_fabricated_records(self):
        domain = {
            "id": "fantasy_test", "label": "Fantasia", "aliases": ["fantasia"],
            "story_frames": [{
                "id": "fantasy_route_test", "role": "exploradora", "place": "labirinto de vidro",
                "event": "um caminho novo aparece entre duas torres",
                "conflict": "os reflexos escondem a saída correta",
                "entity": "rota entre as torres", "motivation": "mapear o caminho",
                "consequence": "a equipe pode ficar presa", "obstacle": "os reflexos indicam direções diferentes",
                "reward": "a guilda reconhece o mapa",
            }],
        }
        with patch("backend.hybrid.generator.load_knowledge", return_value={"domains": [domain]}), patch(
            "backend.hybrid.generator.infer_intent", return_value=("localizar", []),
        ):
            result = self.engine.generate_one(MissionRequest("Fantasia", "Exploração", seed=525993071179382))
        self.assertIn("rota entre as torres", result["fields"]["TITULO"].casefold())
        self.assertIn("rota entre as torres", result["fields"]["OBJETIVO"].casefold())
        self.assertNotIn("registros", result["text"].casefold())
        self.assertTrue(result["validation"]["valid"])
        self.assertTrue(result["causal_validation"]["valid"])
        self.assertTrue(result["semantic_validation"]["valid"])

    def test_unknown_theme_uses_user_event_without_selecting_mentioned_profile(self):
        result = self.engine.generate_one(MissionRequest(
            "Zorvax-9", "Tipo personalizado", "Média",
            "Uma pesquisadora encontrou registros de futebol em um arquivo orbital.", seed=29001,
        ))
        self.assertIn("futebol em um arquivo orbital", result["fields"]["CONTEXTO"].casefold())
        self.assertIsNone(result["context"]["selected_domain"])
        self.assertIn("arquivo orbital", result["fields"]["OBJETIVO"].casefold())

    def test_alternating_settings_does_not_leak_previous_profile(self):
        sequence = [
            MissionRequest("Civiliza\u00e7\u00e3o submarina", "Diplomacia", universe="Cidade submarina alimentada por cristais", seed=30001),
            MissionRequest("Corredor", "Prote\u00e7\u00e3o", description="Ao correr, o corredor encontrou um corpo", seed=30002),
            MissionRequest("Fantasia medieval", "Explora\u00e7\u00e3o", seed=30003),
            MissionRequest("Futebol", "Investiga\u00e7\u00e3o", seed=30004),
            MissionRequest("Cyberpunk", "Investiga\u00e7\u00e3o", seed=30005),
            MissionRequest("Escola", "Mist\u00e9rio", description="Uma estudante encontrou uma mensagem escondida", seed=30006),
            MissionRequest("Pirataria", "Explora\u00e7\u00e3o", seed=30007),
            MissionRequest("Hospital", "Resgate", seed=30008),
            MissionRequest("Terror psicol\u00f3gico", "Investiga\u00e7\u00e3o", seed=30009),
            MissionRequest("Festival", "Organiza\u00e7\u00e3o", seed=30010),
        ]
        outputs = [self.engine.generate_one(item) for item in sequence]
        self.assertIn("cristais", outputs[0]["fields"]["CONTEXTO"].casefold())
        self.assertNotIn("cristais", outputs[1]["text"].casefold())
        self.assertNotIn("submar", outputs[2]["text"].casefold())
        self.assertNotIn("fantasia medieval", outputs[3]["text"].casefold())
        self.assertNotIn("futebol", outputs[4]["text"].casefold())
        self.assertNotIn("cyberpunk", outputs[5]["fields"]["CONTEXTO"].casefold())
        self.assertNotIn("pirataria", outputs[7]["text"].casefold())
        self.assertNotIn("hospital", outputs[8]["text"].casefold())
        self.assertNotIn("terror psicol\u00f3gico", outputs[9]["text"].casefold())
    def test_custom_constraints_and_universe_are_retained(self):
        request = MissionRequest(
            "Arquipélago orbital", "Diplomacia", "Difícil",
            "Duas estações disputam a rota de abastecimento.",
            "Plataformas suspensas conectadas por elevadores de carga",
            "Sem confronto armado; preservar a rota de abastecimento.", 30101,
        )
        result = self.engine.generate_one(request)
        self.assertIn("plataformas suspensas", result["fields"]["CONTEXTO"].casefold())
        self.assertIn("sem confronto armado", result["fields"]["OBSTACULO"].casefold())
        self.assertIn("rota de abastecimento", result["fields"]["OBSTACULO"].casefold())
        self.assertTrue(result["semantic_validation"]["valid"])


    def test_lost_object_stays_the_target_of_investigation(self):
        result = self.engine.generate_one(MissionRequest(
            "Festas", "Investiga\u00e7\u00e3o", "M\u00e9dia",
            "A organiza\u00e7\u00e3o perdeu a lista de fornecedores horas antes da festa.", seed=31001,
        ))
        objective = result["fields"]["OBJETIVO"].casefold()
        self.assertIn("lista de fornecedores", objective)
        self.assertNotIn("organiza\u00e7\u00e3o perdeu a", objective)
        self.assertTrue(result["semantic_validation"]["valid"])
    def test_missing_person_rescue_targets_the_person_not_the_place(self):
        result = self.engine.generate_one(MissionRequest(
            "M\u00fasica", "Resgate", "Dif\u00edcil",
            "A cantora n\u00e3o retornou ao camarim ap\u00f3s o ensaio.", seed=31002,
        ))
        objective = result["fields"]["OBJETIVO"].casefold()
        self.assertIn("cantora", objective)
        self.assertNotIn("conduzir o ensaio", objective)
        self.assertIn("ao camarim", result["fields"]["OBSTACULO"].casefold())
        self.assertTrue(result["semantic_validation"]["valid"])
    def test_sabotage_description_keeps_the_opponent_action_as_target(self):
        result = self.engine.generate_one(MissionRequest(
            "Futebol", "Sabotagem", "Dif\u00edcil",
            "Mensagens tentam pressionar a arbitragem antes da partida decisiva.", seed=31003,
        ))
        self.assertIn("sabotar", result["fields"]["OBJETIVO"].casefold())
        self.assertIn("pressionar a arbitragem", result["plan"]["target"].casefold())
        self.assertTrue(result["semantic_validation"]["valid"])

    def test_discovery_without_object_article_is_extracted(self):
        result = self.engine.generate_one(MissionRequest(
            "Escola", "Investiga\u00e7\u00e3o", "F\u00e1cil",
            "Uma bibliotec\u00e1ria encontrou anota\u00e7\u00f5es no cat\u00e1logo antigo.", seed=31101,
        ))
        self.assertIn("anota\u00e7\u00f5es", result["plan"]["target"].casefold())
        self.assertIn("cat\u00e1logo antigo", result["fields"]["OBJETIVO"].casefold())
        self.assertTrue(result["semantic_validation"]["valid"])

    def test_free_mediation_type_and_dispute_relation_are_respected(self):
        result = self.engine.generate_one(MissionRequest(
            "Meu universo", "Tipo personalizado: media\u00e7\u00e3o comunit\u00e1ria", "M\u00e9dia",
            "Tr\u00eas comunidades discordam sobre o calend\u00e1rio de acesso a uma fonte.", seed=31102,
        ))
        self.assertIn("negociar", result["fields"]["OBJETIVO"].casefold())
        self.assertIn("calend\u00e1rio de acesso", result["plan"]["target"].casefold())
        self.assertTrue(result["semantic_validation"]["valid"])

    def test_passive_replacement_event_preserves_the_affected_entity(self):
        result = self.engine.generate_one(MissionRequest(
            "Ateli\u00ea de restaura\u00e7\u00e3o", "Investiga\u00e7\u00e3o", "M\u00e9dia",
            "Uma gravura foi substitu\u00edda antes da abertura da exposi\u00e7\u00e3o.", seed=31103,
        ))
        self.assertIn("gravura", result["plan"]["target"].casefold())
        self.assertIn("gravura foi substitu\u00edda", result["fields"]["CONTEXTO"].casefold())
        self.assertTrue(result["semantic_validation"]["valid"])


if __name__ == "__main__":
    unittest.main()
