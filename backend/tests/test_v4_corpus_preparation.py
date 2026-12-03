import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:
    import experiments.prepare_v4_corpora as prep
    from experiments.prepare_v4_corpora import JsonArrayStream, canonical, surface_hash, valid_text, window_count_256
except ModuleNotFoundError as exc:
    if exc.name != "experiments.prepare_v4_corpora":
        raise
    prep = None
    JsonArrayStream = canonical = surface_hash = valid_text = window_count_256 = None
    LEGACY_IMPLEMENTATION_AVAILABLE = False
else:
    LEGACY_IMPLEMENTATION_AVAILABLE = True


@unittest.skipUnless(LEGACY_IMPLEMENTATION_AVAILABLE, "Retired V4 corpus preparation code; its detailed audit remains in docs.")
class V4CorpusPreparationTests(unittest.TestCase):
    def test_unicode_canonicalization_preserves_portuguese_accents(self):
        self.assertEqual(canonical("Ação\r\nna floresta"), "Ação\nna floresta")

    def test_normalized_hash_ignores_case_and_spacing(self):
        self.assertEqual(surface_hash("Água   e fogo"), surface_hash("água e\nfogo"))

    def test_rejects_corrupt_and_empty_content(self):
        self.assertEqual(valid_text("Texto\x00 quebrado")[1], "corrupt_character")
        self.assertEqual(valid_text("")[1], "too_short")

    def test_incremental_array_reader_handles_small_chunks(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "items.json"
            path.write_text(json.dumps([{"texto": "ação"}, {"texto": "coração"}], ensure_ascii=False), encoding="utf-8")
            rows = list(JsonArrayStream(path, chunk_size=7))
        self.assertEqual([row["texto"] for row in rows], ["ação", "coração"])

    def test_incremental_array_reader_does_not_require_loading_array(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "items.json"
            path.write_text("[1,\n2,\n3]", encoding="utf-8")
            self.assertEqual(list(JsonArrayStream(path, chunk_size=2)), [1, 2, 3])

    def test_window_counts_match_the_256_token_training_window(self):
        self.assertEqual([window_count_256(x) for x in (0, 1, 256, 257, 512, 513)], [0, 0, 0, 1, 1, 2])

    def test_reference_loader_checks_source_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); text="A missão preserva a ação e a intenção."
            row={"text":text,"normalized_sha256":surface_hash(text)}
            (root/'records.jsonl').write_text(json.dumps(row,ensure_ascii=False)+'\n',encoding='utf-8')
            ref={"source":"wikipedia_pt","source_file":"records.jsonl","line":0,"normalized_sha256":surface_hash(text)}
            self.assertEqual(prep.resolve_pretraining_reference(ref,root)['text'],text)

    def test_authored_mission_preparation_keeps_only_official_train_and_validation(self):
        base=prep.ROOT/'dataset/processed/v4'; base.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='missions_test_',dir=base) as tmp:
            with mock.patch.object(prep,'OUT',Path(tmp)):
                result=prep.prepare_missions(prep.load_tokenizer())
                self.assertEqual(result['accepted'],{'train':400,'validation':50})
                self.assertEqual(result['reserved_test_records'],50)
                self.assertFalse(result['test_records_parsed'])

    def test_local_parquet_and_story_sources_resume_without_repeating_accepted_rows(self):
        wiki=prep.ROOT/'dataset/external/wikipedia_pt/raw/data/train-00000-of-00006.parquet'
        stories=prep.ROOT/'dataset/external/historinhas/raw/historinhas_train.json'
        if not wiki.exists() or not stories.exists():
            self.skipTest('optional local pilot sources are absent')
        base=prep.ROOT/'dataset/processed/v4'
        base.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='resume_test_',dir=base) as tmp:
            out=Path(tmp)
            tok=prep.load_tokenizer(); shared=set()
            with mock.patch.object(prep,'OUT',out):
                first=prep.process_text_sources(tok,1_000_000,1,shared)
                second=prep.process_text_sources(tok,1_000_000,2,shared)
            for name in ('wikipedia_pt','historinhas'):
                self.assertEqual(first[[x['source'] for x in first].index(name)]['accepted_unique_documents'],1)
                self.assertEqual(second[[x['source'] for x in second].index(name)]['accepted_unique_documents'],2)
                seen=set()
                for split in ('train','validation'):
                    path=out/'corpora'/name/f'{split}.jsonl'
                    if path.exists():
                        for line in path.read_text(encoding='utf-8').splitlines():
                            digest=json.loads(line)['normalized_sha256']
                            self.assertNotIn(digest,seen)
                            seen.add(digest)
                self.assertEqual(len(seen),2)


if __name__ == "__main__":
    unittest.main()
