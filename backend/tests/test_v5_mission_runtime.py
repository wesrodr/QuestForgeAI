import unittest
from pathlib import Path
from threading import RLock
from types import SimpleNamespace
from unittest.mock import patch

import torch
from fastapi.testclient import TestClient

from backend.api.main import app
from backend.training.v5_tokenizer import V5ByteBPETokenizer
from backend.api.service import QuestForgeService
from backend.api.schemas import V5ExperimentalGenerateResponse
from backend.v5_mission_runtime import (
    _valid_utf8_prefix,
    generate_free_detailed,
    generate_raw,
    parse_and_validate,
)


TOKENIZER_PATH = Path(__file__).resolve().parents[2] / "artifacts/v5/tokenizer/tokenizer.json"
VALID = (
    "[TITULO] Resgate no vale\n"
    "[CONTEXTO] Uma ponte foi danificada pela chuva.\n"
    "[OBJETIVO] Levar os moradores para um abrigo seguro.\n"
    "[OBSTACULO] A correnteza bloqueia a travessia.\n"
    "[RECOMPENSA] O abrigo recebe suprimentos.\n"
    "[FIM]\n[EOS]"
)


class _HighestSpecialModel(torch.nn.Module):
    """Adversarial logits: control tokens and invalid bytes outrank prose."""
    def __init__(self, special_ids):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))
        self.block_size = 512
        self.vocab_size = 8192
        self.special_ids = special_ids
        self.observed_training_modes = []

    def forward(self, sequence):
        self.observed_training_modes.append(self.training)
        logits = torch.full((1, sequence.size(1), self.vocab_size), -40.0, device=sequence.device)
        last = int(sequence[0, -1].item())
        for tag in ("[BOS]", "[EOS]", "[PAD]"):
            logits[0, -1, self.special_ids[tag]] = 100.0
        logits[0, -1, 169] = 90.0  # standalone UTF-8 continuation byte is invalid
        logits[0, -1, 65] = 30.0   # 'A'
        logits[0, -1, 10] = 20.0   # newline after field text
        if last == 65:
            logits[0, -1, 10] = 110.0
        return logits, None


class V5MissionRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not TOKENIZER_PATH.is_file():
            raise unittest.SkipTest("V5 DVC tokenizer has not been pulled")
        cls.tokenizer = V5ByteBPETokenizer.load(TOKENIZER_PATH)

    def test_utf8_prefix_accepts_incomplete_tail_but_rejects_bad_sequences(self):
        self.assertTrue(_valid_utf8_prefix(b"palavra"))
        self.assertTrue(_valid_utf8_prefix(b"\xc3"))
        self.assertTrue(_valid_utf8_prefix(b"\xc3\xa9"))
        self.assertFalse(_valid_utf8_prefix(b"\xa9"))
        self.assertFalse(_valid_utf8_prefix(b"\xc3A"))

    def test_field_tag_injection_matches_training_bpe_boundary(self):
        full = self.tokenizer.encode("[TITULO] Aranhas de vilas")
        tag_plus_separate_space_and_content = (self.tokenizer.encode("[TITULO] ")
                                               + self.tokenizer.encode("Aranhas de vilas"))
        tag_only_plus_leading_space_content = (self.tokenizer.encode("[TITULO]")
                                               + self.tokenizer.encode(" Aranhas de vilas"))
        self.assertNotEqual(tag_plus_separate_space_and_content, full)
        self.assertEqual(tag_only_plus_leading_space_content, full)
        prompt = "[BOS][TEMA] Fantasia\n[TIPO] Exploração\n[DIFICULDADE] Médio\n[CONTEXTO_IN] Aranhas de vilas\n"
        target = "[TITULO] Aranhas de vilas\n[CONTEXTO] Uma aldeia precisa de ajuda.\n"
        self.assertEqual(self.tokenizer.encode(prompt + target),
                         self.tokenizer.encode(prompt) + self.tokenizer.encode(target))

    def test_generation_bans_bos_eos_pad_and_invalid_utf8_bytes(self):
        model = _HighestSpecialModel(self.tokenizer.special_ids)
        raw, _ = generate_raw(
            model, self.tokenizer,
            "[BOS][TEMA] Fantasia\n[TIPO] Explora\u00e7\u00e3o\n[DIFICULDADE] M\u00e9dio\n[CONTEXTO_IN] Uma ponte cedeu.\n",
            seed=1234, max_new_tokens=96, top_k=40,
        )
        checked = parse_and_validate(raw, "Fantasia", "Explora\u00e7\u00e3o", "M\u00e9dio")
        # This mock emits only one-character fragments; the stricter validator must reject it.
        self.assertFalse(checked["accepted"])
        self.assertTrue(any(error.startswith("field_too_short_or_fragment:") for error in checked["errors"]))
        self.assertTrue(model.training)  # caller's mode is restored
        self.assertFalse(any(model.observed_training_modes))  # dropout is disabled during sampling
        for control in ("[BOS]", "[EOS]", "[PAD]"):
            if control == "[EOS]":
                self.assertTrue(raw.endswith("[FIM]\n[EOS]"))
                self.assertEqual(raw.count("[EOS]"), 1)
            else:
                self.assertNotIn(control, raw)
        self.assertNotIn("\ufffd", raw)
        self.assertEqual(raw.count("[FIM]"), 1)

    def test_same_seed_reproduces_raw_output(self):
        model = _HighestSpecialModel(self.tokenizer.special_ids)
        prompt = "[BOS][TEMA] Fantasia\n[TIPO] Explora\u00e7\u00e3o\n[DIFICULDADE] M\u00e9dio\n[CONTEXTO_IN] Uma ponte cedeu.\n"
        first = generate_raw(model, self.tokenizer, prompt, seed=60102, max_new_tokens=96)
        second = generate_raw(model, self.tokenizer, prompt, seed=60102, max_new_tokens=96)
        self.assertEqual(first, second)

    def test_free_decoder_preserves_utf8_and_suppresses_pad_bos(self):
        model = _HighestSpecialModel(self.tokenizer.special_ids)
        prompt = "[BOS][TEMA] Fantasia\n[TIPO] Exploração\n[DIFICULDADE] Médio\n[CONTEXTO_IN] Uma ponte cedeu.\n"
        result = generate_free_detailed(model, self.tokenizer, prompt, seed=801, max_new_tokens=24)
        self.assertNotIn("[BOS]", result["raw"])
        self.assertNotIn("[PAD]", result["raw"])
        self.assertNotIn("\ufffd", result["raw"])
        self.assertGreater(result["tokens"], 0)

    def test_rejects_premature_eos_and_control_tokens_in_fields(self):
        broken = VALID.replace("[OBJETIVO]", "[EOS]\n[OBJETIVO]")
        checked = parse_and_validate(broken, "Fantasia", "Explora\u00e7\u00e3o", "M\u00e9dio")
        self.assertFalse(checked["accepted"])
        self.assertIn("premature_or_repeated_eos", checked["errors"])

    def test_accepts_complete_fim_without_optional_eos(self):
        raw = VALID.replace("[FIM]\n[EOS]", "[FIM]")
        checked = parse_and_validate(raw, "Fantasia", "Exploração", "Médio")
        self.assertTrue(checked["accepted"], checked["errors"])

    def test_rejects_cut_off_phrase_even_when_markers_look_complete(self):
        broken = VALID.replace("[OBJETIVO] Levar os moradores para um abrigo seguro.",
                               "[OBJETIVO] Levar os moradores para")
        checked = parse_and_validate(broken, "Fantasia", "Exploração", "Médio")
        self.assertFalse(checked["accepted"])
        self.assertTrue(any(error in checked["errors"] for error in
                            ("dangling_phrase:OBJETIVO", "sentence_incomplete_or_unpunctuated:OBJETIVO")))

    def test_flags_reward_that_only_repeats_obstacle(self):
        raw = VALID.replace("[RECOMPENSA] O abrigo recebe suprimentos.",
                            "[RECOMPENSA] A correnteza bloqueia a travessia.")
        checked = parse_and_validate(raw, "Fantasia", "Exploração", "Médio")
        self.assertIn("reward_repeats_obstacle_without_resolution_signal", checked["errors"])

    def test_flags_context_input_mismatch_and_reports_exact_copy_separately(self):
        checked = parse_and_validate(VALID, "Fantasia", "Exploração", "Médio",
                                     context_in="A estação orbital perdeu contato com a colônia.")
        self.assertIn("context_input_mismatch", checked["errors"])
        exact = parse_and_validate(VALID, "Fantasia", "Exploração", "Médio",
                                   context_in="Uma ponte foi danificada pela chuva.")
        self.assertTrue(exact["lexical_anchor_diagnostics"]["context_exact_copy_of_input"])

    def test_reports_possible_pseudoword_without_treating_bpe_as_oov(self):
        raw = VALID.replace("Resgate no vale", "Xqvzxqvzx vale")
        checked = parse_and_validate(raw, "Fantasia", "Exploração", "Médio")
        self.assertIn("Xqvzxqvzx", checked["lexical_anchor_diagnostics"]["possible_pseudoword_candidates"]["TITULO"])

    def test_rejects_excessive_repeated_phrase(self):
        raw = VALID.replace("Levar os moradores para um abrigo seguro.",
                            "Levar os moradores, rota segura, rota segura, rota segura.")
        checked = parse_and_validate(raw, "Fantasia", "Exploração", "Médio")
        self.assertIn("excessive_repetition:OBJETIVO", checked["errors"])

    def test_structurally_complete_but_unconnected_narrative_gets_semantic_warnings(self):
        incoherent = VALID.replace("Levar os moradores para um abrigo seguro.",
                                   "Catalogar moedas antigas no arquivo central.")
        checked = parse_and_validate(incoherent, "Fantasia", "Exploração", "Médio")
        self.assertTrue(checked["schema_complete"])
        self.assertIn("objective_context_has_no_lexical_anchor", checked["semantic_warnings"])

    def test_rejects_literal_control_markers_inside_field_content(self):
        for marker, error in (("[BOS]", "bos_in_mission_output"), ("[PAD]", "pad_in_mission_output")):
            with self.subTest(marker=marker):
                raw = VALID.replace("[TITULO] Resgate no vale", f"[TITULO] {marker} Resgate no vale")
                checked = parse_and_validate(raw, "Fantasia", "Explora\u00e7\u00e3o", "M\u00e9dio")
                self.assertFalse(checked["accepted"])
                self.assertIn(error, checked["errors"])
                self.assertIn("internal_marker_in_field:TITULO", checked["errors"])
                self.assertNotIn("TITULO", checked["fields"])

    def test_rejects_duplicate_and_out_of_order_fields(self):
        duplicate = VALID.replace("[CONTEXTO]", "[TITULO] Duplicado\n[CONTEXTO]")
        result = parse_and_validate(duplicate, "Fantasia", "Explora\u00e7\u00e3o", "M\u00e9dio")
        self.assertIn("duplicate_field:TITULO", result["errors"])
        lines = VALID.splitlines()
        lines[1], lines[2] = lines[2], lines[1]
        wrong_order = "\n".join(lines)
        result = parse_and_validate(wrong_order, "Fantasia", "Explora\u00e7\u00e3o", "M\u00e9dio")
        self.assertIn("field_order_or_unexpected_control_token", result["errors"])

    def test_rejects_missing_fim_empty_fields_and_replacement_character(self):
        cases = (
            VALID.replace("[FIM]", ""),
            VALID.replace("[OBJETIVO] Levar os moradores para um abrigo seguro.", "[OBJETIVO] "),
            VALID.replace("Resgate no vale", "Resgate \ufffd vale"),
        )
        expected = ("fim_missing_or_truncated", "empty_field:OBJETIVO", "unicode_replacement_character")
        for text, error in zip(cases, expected):
            with self.subTest(error=error):
                self.assertIn(error, parse_and_validate(text, "Fantasia", "Explora\u00e7\u00e3o", "M\u00e9dio")["errors"])

    def test_service_keeps_raw_output_for_audit_but_returns_clean_fields(self):
        service = QuestForgeService.__new__(QuestForgeService)
        service.v5_model = object()
        service.v5_tokenizer = object()
        service.v5_checkpoint_identifier = "checkpoint_frozen.pt"
        service.v5_training_contexts = {("Fantasia", "Exploração", "Médio"): [
            {"id": "ponte-danificada", "event": "Uma ponte foi danificada pela chuva."},
        ]}
        service._lock = RLock()
        request = SimpleNamespace(
            quantidade=1, seed=10, tema="Fantasia", tipo="Explora\u00e7\u00e3o",
            dificuldade="M\u00e9dio", contexto_id=None,
        )
        with patch("backend.api.service.generate_v5_detailed", return_value={
            "raw": VALID, "tokens": 61, "termination_reason": "fim_eos"}):
            response = service.generate_v5_mission_experimental(request)
        response = V5ExperimentalGenerateResponse.model_validate(response)
        mission = response.missoes[0]
        self.assertEqual(mission.saida_neural_bruta, VALID)
        self.assertEqual(mission.titulo, "Resgate no vale")
        for visible_field in (mission.titulo, mission.contexto, mission.objetivo, mission.obstaculo, mission.recompensa):
            self.assertNotIn("[FIM]", visible_field)
            self.assertNotIn("[EOS]", visible_field)
        self.assertTrue(mission.validacao.valid)
        self.assertNotIn("context_input_mismatch", mission.validacao.errors)
        self.assertFalse(mission.metadados["fallback"])
        self.assertEqual(mission.fonte, "transformer")
        self.assertEqual(mission.metadados["contexto_automatico"], "Uma ponte foi danificada pela chuva.")
        self.assertEqual(mission.metadados["tentativas"], "1")

    def test_candidate_selection_retries_rejected_neural_output_and_stops_on_acceptance(self):
        service = QuestForgeService.__new__(QuestForgeService)
        service.v5_model = object()
        service.v5_tokenizer = object()
        service.v5_checkpoint_identifier = "run02.pt"
        service.v5_checkpoint_sha256 = "checkpoint-hash"
        service.v5_training_contexts = {("Fantasia", "Exploração", "Médio"): [
            {"id": "ponte", "event": "Uma ponte foi danificada pela chuva."},
        ]}
        service._lock = RLock()
        request = SimpleNamespace(quantidade=1, seed=42, tema="Fantasia", tipo="Exploração",
                                  dificuldade="Médio", contexto_id=None)
        rejected = {"raw": VALID.replace("[FIM]", ""), "tokens": 60, "termination_reason": "fim"}
        accepted = {"raw": VALID, "tokens": 61, "termination_reason": "fim_eos"}
        with patch("backend.api.service.generate_v5_detailed", side_effect=[rejected, accepted]) as generate:
            response = service.generate_v5_mission_experimental(request)
        mission = response["missoes"][0]
        self.assertEqual(generate.call_count, 2)
        self.assertTrue(mission["validacao"]["valid"])
        self.assertEqual(response["selecao_candidatos"]["tentativas"], 2)
        self.assertEqual(response["selecao_candidatos"]["aprovacao_por_candidato"], 0.5)
        self.assertEqual(response["selecao_candidatos"]["rejeicoes"][0]["seed"], 42)
        self.assertEqual(mission["fonte"], "transformer")

    def test_candidate_selection_has_eight_attempt_ceiling_and_reports_total_failure(self):
        service = QuestForgeService.__new__(QuestForgeService)
        service.v5_model = object()
        service.v5_tokenizer = object()
        service.v5_checkpoint_identifier = "run02.pt"
        service.v5_checkpoint_sha256 = "checkpoint-hash"
        service.v5_training_contexts = {("Fantasia", "Exploração", "Médio"): [
            {"id": "ponte", "event": "Uma ponte foi danificada pela chuva."},
        ]}
        service._lock = RLock()
        request = SimpleNamespace(quantidade=1, seed=42, tema="Fantasia", tipo="Exploração",
                                  dificuldade="Médio", contexto_id=None)
        rejected = {"raw": "", "tokens": 0, "termination_reason": "no_valid_token"}
        with patch("backend.api.service.generate_v5_detailed", return_value=rejected) as generate:
            response = service.generate_v5_mission_experimental(request)
        mission = response["missoes"][0]
        self.assertEqual(generate.call_count, 8)
        self.assertFalse(mission["validacao"]["valid"])
        self.assertEqual(response["selecao_candidatos"]["tentativas"], 8)
        self.assertFalse(response["selecao_candidatos"]["solicitacao_aceita"])
        self.assertEqual(response["selecao_candidatos"]["sucesso_por_solicitacao"], 0.0)

    def test_train_context_index_ignores_validation_and_test_rows(self):
        import tempfile
        from pathlib import Path
        content = (
            '{"split": "train", "theme": "Fantasia", "mission_type": "Exploração", "difficulty": "Médio", "context_id": "train", "context_in": "[CONTEXTO_IN] Contexto treino"}\n'
            '{"split": "validation", "theme": "Fantasia", "mission_type": "Exploração", "difficulty": "Médio", "context_id": "validation", "context_in": "[CONTEXTO_IN] Contexto validação"}\n'
            '{"split": "test", "theme": "Fantasia", "mission_type": "Exploração", "difficulty": "Médio", "context_id": "test", "context_in": "[CONTEXTO_IN] Contexto teste"}\n'
        )
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "pairs.jsonl"
            path.write_text(content, encoding="utf-8")
            indexed = QuestForgeService._load_v5_training_contexts(path)
        self.assertEqual(indexed[("Fantasia", "Exploração", "Médio")], [{"id": "train", "event": "Contexto treino"}])

    def test_experimental_route_rejects_unsupported_train_combination(self):
        service = QuestForgeService.__new__(QuestForgeService)
        service.v5_model = object()
        service.v5_tokenizer = object()
        service.v5_training_contexts = {("Fantasia", "Exploração", "Médio"): [
            {"id": "train-only", "event": "Uma ponte cedeu."},
        ]}
        request = SimpleNamespace(quantidade=1, seed=17, tema="Medieval", tipo="Investigação",
                                  dificuldade="Fácil", contexto_id=None)
        with self.assertRaisesRegex(ValueError, "não possui contexto"):
            service.generate_v5_mission_experimental(request)

    def test_http_v5_experimental_contract_preserves_raw_audit_field(self):
        fake_response = {
            "quantidade": 1,
            "missoes": [{
                "tema": "Fantasia", "tipo": "Explora\u00e7\u00e3o", "dificuldade": "M\u00e9dio",
                "titulo": "Resgate no vale", "contexto": "Uma ponte foi danificada pela chuva.",
                "objetivo": "Levar os moradores para um abrigo seguro.",
                "obstaculo": "A correnteza bloqueia a travessia.",
                "recompensa": "O abrigo recebe suprimentos.", "seed": 42,
                "contexto_id": "ponte-danificada", "estrategia": "MiniGPT V5 neural-only experimental",
                "avisos": [], "validacao": {"valid": True, "errors": []},
                "metadados": {"motor": "MiniGPT V5 experimental", "origem_geracao": "Transformer V5",
                              "checkpoint": "checkpoint_frozen.pt", "modo_experimental": True,
                              "status_geracao": "aceita_validadores_automaticos", "fallback": False,
                              "fallbacks": "0", "gerados_tokens": "61", "diagnosticos_semanticos": "{}"},
                "saida_neural_bruta": VALID,
                "fonte": "transformer",
            }],
        }
        with TestClient(app) as client:
            service = app.state.questforge_service
            with patch.object(service, "generate_v5_mission_experimental", return_value=fake_response):
                response = client.post(
                    "/api/v1/missions/generate/transformer-v5-experimental",
                    json={"tema": "Fantasia", "tipo": "Explora\u00e7\u00e3o", "dificuldade": "M\u00e9dio", "seed": 42},
                )
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(body["missoes"][0]["saida_neural_bruta"], VALID)
        self.assertNotIn("[EOS]", body["missoes"][0]["objetivo"])


if __name__ == "__main__":
    unittest.main()
