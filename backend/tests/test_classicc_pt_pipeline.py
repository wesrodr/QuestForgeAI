import io
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

try:
    from experiments import classicc_pt_pipeline as pipeline
except ImportError as exc:
    if "classicc_pt_pipeline" not in str(exc):
        raise
    pipeline = None
    LEGACY_PIPELINE_AVAILABLE = False
else:
    LEGACY_PIPELINE_AVAILABLE = True


def portuguese_text():
    words = [
        "A", "equipe", "observou", "mudanças", "importantes", "durante", "a", "pesquisa",
        "realizada", "na", "região", "costeira", "onde", "moradores", "registraram", "dados",
        "sobre", "chuvas", "ventos", "temperatura", "plantas", "animais", "e", "rios",
        "pesquisadores", "compararam", "relatos", "antigos", "com", "medições", "recentes",
        "para", "compreender", "como", "as", "estações", "afetam", "o", "trabalho",
        "local", "escolas", "também", "participaram", "das", "atividades", "e", "organizaram",
        "novas", "observações", "em", "cadernos", "ilustrados", "com", "mapas", "e",
        "descrições", "detalhadas", "dos", "caminhos", "percorridos", "pela", "comunidade",
        "durante", "várias", "semanas", "de", "estudo", "cuidadoso", "e", "colaborativo",
    ]
    return " ".join(words) + ".\n\nOs registros preservam acentos, pontuação e a ordem original das observações."


class FakeBudget:
    def __init__(self, payload):
        self.payload = payload
        self.calls = 0

    def request(self, _url, start, stop):
        self.calls += 1
        return self.payload[start:stop+1]


@unittest.skipUnless(LEGACY_PIPELINE_AVAILABLE, "Legacy ClassiCC V4 acquisition code is archived; tests remain with its documentation.")
class ClassiCCPipelineTests(unittest.TestCase):
    def test_clean_text_preserves_portuguese_and_paragraphs(self):
        text = portuguese_text()
        cleaned, reason = pipeline.clean_text(text)
        self.assertIsNone(reason)
        self.assertEqual(cleaned, text)
        self.assertIn("mudanças", cleaned)
        self.assertIn("\n\n", cleaned)

    def test_html_scripts_and_entities_are_cleaned_without_lowercasing(self):
        plain = portuguese_text()
        html_text = "<article><p>" + plain.replace("&", "&amp;") + "</p><script>conteudo_injetado()</script></article>"
        cleaned, reason = pipeline.clean_text(html_text)
        self.assertIsNone(reason)
        self.assertNotIn("conteudo_injetado", cleaned)
        self.assertIn("mudanças", cleaned)

    def test_personal_data_and_corrupt_encoding_are_rejected(self):
        text = portuguese_text()
        self.assertEqual(pipeline.clean_text(text + " contato teste@example.org")[1], "possible_personal_data")
        self.assertEqual(pipeline.clean_text(text + "\ufffd")[1], "replacement_character")
        self.assertEqual(pipeline.clean_text(text + "\x00")[1], "nul_byte")

    def test_cpf_and_phone_detection_is_more_conservative_than_legacy_regex(self):
        self.assertTrue(pipeline._valid_cpf("529.982.247-25"))
        self.assertFalse(pipeline._valid_cpf("529.982.247-24"))
        ordinary = "O relatório apresenta o número 11987654321 entre várias estatísticas."
        self.assertIn("phone_pattern", pipeline.legacy_pii_flags(ordinary))
        self.assertNotIn("phone_high_confidence", pipeline.pii_flags(ordinary))
        explicit = "Contato: telefone (11) 98765-4321 para informações."
        self.assertIn("phone_high_confidence", pipeline.pii_flags(explicit))
        portugal = "Contacto: telemóvel +351 912 345 678 para informações."
        self.assertIn("phone_high_confidence", pipeline.pii_flags(portugal))

    def test_same_id_does_not_discard_different_url_or_content(self):
        seen_urls = {"https://example.org/a"}
        seen_hashes = {"hash-a"}
        self.assertIsNone(pipeline.candidate_duplicate_reason("https://example.org/b", "hash-b", seen_urls, seen_hashes))
        self.assertEqual(pipeline.candidate_duplicate_reason("https://example.org/a", "hash-b", seen_urls, seen_hashes), "duplicate_url")
        self.assertEqual(pipeline.candidate_duplicate_reason("https://example.org/b", "hash-a", seen_urls, seen_hashes), "exact_duplicate")

    def test_default_acquisition_row_cap_is_25000_per_run(self):
        self.assertEqual(pipeline.DEFAULT_MAX_DOCUMENTS, 25_000)

    def test_urls_are_canonicalized_without_query_or_fragment(self):
        self.assertEqual(
            pipeline.canonical_url("HTTPS://WWW.EXAMPLE.COM/path/?utm_source=x#top"),
            "https://example.com/path",
        )

    def test_simhash_lsh_detects_near_duplicate_and_keeps_unrelated_document(self):
        text = " ".join(f"termo{i}" for i in range(1000))
        close = text.replace("termo500", "palavra500")
        unrelated = " ".join(f"assunto{i}" for i in range(1000))
        index = pipeline.NearDuplicateIndex()
        self.assertFalse(index.add_or_match(text))
        self.assertTrue(index.matches(close))
        self.assertFalse(index.matches(unrelated))

    def test_group_split_is_deterministic_and_approximately_98_2(self):
        groups = [pipeline.split_for_group(f"group-{i}", seed=1701) for i in range(5000)]
        self.assertEqual(groups, [pipeline.split_for_group(f"group-{i}", seed=1701) for i in range(5000)])
        self.assertEqual(pipeline.split_for_group("same-url-family", 10), pipeline.split_for_group("same-url-family", 10))
        validation = sum(group == "validation" for group in groups)
        self.assertGreater(validation, 60)
        self.assertLess(validation, 140)

    def test_windows_do_not_join_document_boundaries(self):
        first = list(range(20))
        second = list(range(100, 120))
        windows = pipeline.make_windows(first, block_size=8) + pipeline.make_windows(second, block_size=8)
        self.assertTrue(all(max(x) < 100 or min(x) >= 100 for x, _ in windows))
        self.assertTrue(all(len(x) == len(y) <= 8 for x, y in windows))
        self.assertEqual(windows[0], (list(range(8)), list(range(1, 9))))

    def test_parquet_row_iteration_and_resume_preserve_absolute_offsets(self):
        class RowGroup:
            def __init__(self, rows): self.num_rows = rows
        class Metadata:
            num_row_groups = 2
            def row_group(self, index): return RowGroup((2, 3)[index])
        class Batch:
            def __init__(self, values): self.values = values
            def to_pylist(self): return [{"id": value} for value in self.values]
        class FakeParquet:
            metadata = Metadata()
            groups = (("a", "b"), ("c", "d", "e"))
            def iter_batches(self, batch_size, row_groups, columns):
                self.assert_columns = columns
                values = self.groups[row_groups[0]]
                for start in range(0, len(values), batch_size):
                    yield Batch(values[start:start+batch_size])
        parquet = FakeParquet()
        self.assertEqual(list(pipeline.iter_record_rows(parquet, 0, 2)), list(zip([{"id": x} for x in "abcde"], range(5))))
        self.assertEqual(list(pipeline.iter_record_rows(parquet, 2, 2)), list(zip([{"id": x} for x in "cde"], range(2, 5))))

    def test_collation_masks_padding_targets(self):
        x, y = pipeline.collate_windows([([5, 6, 7], [6, 7, 8]), ([9], [10])], block_size=4)
        self.assertEqual(x.tolist(), [[5, 6, 7, 0], [9, 0, 0, 0]])
        self.assertEqual(y.tolist(), [[6, 7, 8, -100], [10, -100, -100, -100]])

    def test_bounded_range_reader_is_compatible_with_parquet_and_caches_blocks(self):
        table = pa.table({"id": ["a", "b"], "text": ["alpha", "beta"]})
        sink = pa.BufferOutputStream()
        pq.write_table(table, sink)
        payload = sink.getvalue().to_pybytes()
        budget = FakeBudget(payload)
        reader = pipeline.BoundedRangeReader("unused://test", len(payload), budget, block_size=64)
        parquet = pq.ParquetFile(reader)
        self.assertEqual(parquet.read().to_pydict(), {"id": ["a", "b"], "text": ["alpha", "beta"]})
        self.assertGreater(budget.calls, 0)
        self.assertLess(budget.calls, 30)

    def test_acquisition_resume_is_per_run_and_same_id_distinct_content_is_retained(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / "dataset" / "external" / "classicc_pt"
            raw, meta = data / "raw", data / "metadata"
            artifacts = root / "artifacts"
            rows = []
            for index, word in enumerate(("moradores", "pesquisadores")):
                text = portuguese_text().replace("moradores", word) + f" Observação adicional {index}."
                rows.append({"id": "id-repetido", "url": f"https://exemplo.org/{index}", "text": text,
                             "edu_score": 1.0, "stem_score": 1.0, "toxic_score": 0.0})

            class RowGroup:
                num_rows = len(rows)
            class Metadata:
                num_row_groups = 1
                def row_group(self, _index): return RowGroup()
            class Batch:
                def to_pylist(self): return rows
            class FakeParquet:
                schema = SimpleNamespace(names=sorted(pipeline.EXPECTED_FIELDS))
                metadata = Metadata()
                def iter_batches(self, batch_size, row_groups, columns):
                    self.requested_columns = columns
                    yield Batch()

            snapshot = {"revision": "revision-test", "license_metadata": None,
                        "parquet_files": [{"path": "data/train-00000-of-00001.parquet", "size_bytes": 100, "url": "https://unused.invalid/file"}]}
            args = SimpleNamespace(target_tokens=100_000, max_documents=1, max_transfer_bytes=1_000_000,
                                   max_disk_bytes=1_000_000, max_cache_bytes=0, min_free_bytes=0,
                                   max_seconds=30, shards=1, batch_size=64, progress_every=1,
                                   range_cache_blocks=16, seed=42)
            with patch.object(pipeline, "DATA", data), patch.object(pipeline, "RAW", raw), \
                 patch.object(pipeline, "META", meta), patch.object(pipeline, "ARTIFACTS", artifacts), \
                 patch.object(pipeline, "_hub_metadata", return_value=(snapshot, {})), \
                 patch.object(pipeline, "_check_space", return_value=SimpleNamespace(free=10**12)), \
                 patch("pyarrow.parquet.ParquetFile", return_value=FakeParquet()):
                first = pipeline.acquire(args)
                second = pipeline.acquire(args)
                stored = [json.loads(line) for line in (raw / "candidates.jsonl").read_text(encoding="utf-8").splitlines()]
                state = json.loads((meta / "acquisition_state.json").read_text(encoding="utf-8"))
            self.assertEqual(first["documents_examined_this_run"], 1)
            self.assertEqual(second["documents_examined_this_run"], 1)
            self.assertEqual(second["docs_examined_total"], 2)
            self.assertEqual(len(stored), 2)
            self.assertNotEqual(stored[0]["normalized_sha256"], stored[1]["normalized_sha256"])
            self.assertEqual(stored[0]["id"], stored[1]["id"])
            self.assertEqual([item["row_index"] for item in stored], [0, 1])
            self.assertEqual(state["id_collision_distinct_content"], 1)

    def test_score_summary_keeps_regression_values_outside_zero_to_five(self):
        summary = pipeline.score_summary([-2.0, 0.0, 1.0, 7.0])
        self.assertEqual(summary["min"], -2.0)
        self.assertEqual(summary["max"], 7.0)
        self.assertEqual(summary["count"], 4)

    def test_official_tokenizer_preserves_utf8_byte_roundtrip(self):
        tokenizer = pipeline.load_tokenizer()
        text = "Ação, descrição e missão."
        self.assertEqual(tokenizer.decode(tokenizer.encode(text)), text)
        self.assertEqual(tokenizer.vocab_size, 4096)


if __name__ == "__main__":
    unittest.main()
