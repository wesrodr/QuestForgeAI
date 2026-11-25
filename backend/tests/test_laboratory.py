"""Testes não interativos da interface do laboratório de geração."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from backend.generation import laboratory


class LaboratoryTests(unittest.TestCase):
    def run_with_inputs(self, values, **kwargs):
        inputs = iter(values)
        output = []
        laboratory.run_laboratory(
            input_fn=lambda _prompt: next(inputs),
            output_fn=output.append,
            **kwargs,
        )
        return output

    def test_loads_once_allows_parameter_changes_and_repeats_prompt(self):
        model, tokenizer = object(), object()
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "questforge_iter_0500.pt"
            checkpoint.touch()
            with patch.object(laboratory, "load_generator", return_value=(model, tokenizer)) as load:
                with patch.object(laboratory, "generate_text", return_value="texto gerado") as generate:
                    output = self.run_with_inputs(
                        ["", "1", "Uma missão", "2", "0.5", "12", "4", "0"],
                        checkpoint_path=checkpoint,
                    )

        load.assert_called_once_with(checkpoint, device="cuda:0" if laboratory.torch.cuda.is_available() else "cpu")
        self.assertEqual(generate.call_count, 2)
        self.assertEqual(generate.call_args.kwargs["temperature"], 0.5)
        self.assertEqual(generate.call_args.kwargs["max_new_tokens"], 12)
        self.assertTrue(any("Tempo de geração" in line for line in output))
        self.assertTrue(any(line == "texto gerado" for line in output))

    def test_empty_prompt_is_reported_without_generation(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.pt"
            checkpoint.touch()
            with patch.object(laboratory, "load_generator", return_value=(object(), object())):
                with patch.object(laboratory, "generate_text") as generate:
                    output = self.run_with_inputs(["2", "1", "", "0"], checkpoint_path=checkpoint)
        generate.assert_not_called()
        self.assertTrue(any("prompt não pode estar vazio" in line.lower() for line in output))

    def test_missing_checkpoint_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing.pt"
            with patch.object(laboratory, "load_generator") as load:
                output = self.run_with_inputs(["2"], checkpoint_path=missing)
        load.assert_not_called()
        self.assertTrue(any("Checkpoint não encontrado" in line for line in output))

    def test_checkpoint_load_error_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.pt"
            checkpoint.touch()
            with patch.object(laboratory, "load_generator", side_effect=ValueError("inválido")):
                output = self.run_with_inputs(["2"], checkpoint_path=checkpoint)
        self.assertTrue(any("Falha ao carregar" in line and "inválido" in line for line in output))

    def test_unavailable_cuda_can_be_rejected_and_cpu_selected(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.pt"
            checkpoint.touch()
            with patch.object(laboratory.torch.cuda, "is_available", return_value=False):
                with patch.object(laboratory, "load_generator", return_value=(object(), object())) as load:
                    output = self.run_with_inputs(["1", "2", "0"], checkpoint_path=checkpoint)
        load.assert_called_once_with(checkpoint, device="cpu")
        self.assertTrue(any("CUDA não está disponível" in line for line in output))

    def test_generation_failure_is_reported_and_session_continues(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.pt"
            checkpoint.touch()
            with patch.object(laboratory, "load_generator", return_value=(object(), object())):
                with patch.object(laboratory, "generate_text", side_effect=RuntimeError("erro de geração")):
                    output = self.run_with_inputs(["2", "1", "Prompt", "0"], checkpoint_path=checkpoint)
        self.assertTrue(any("Falha durante a geração" in line for line in output))
        self.assertIn("Laboratório encerrado.", output)


if __name__ == "__main__":
    unittest.main()
