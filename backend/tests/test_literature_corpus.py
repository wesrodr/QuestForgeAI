import tempfile
import unittest
from pathlib import Path

from backend.training.literature_corpus import clean_text, prepare_corpus


class TestLiteratureCorpus(unittest.TestCase):
    def test_cleaning_preserves_prose_and_paragraphs(self):
        text = "Título\r\n\r\nAção e coração.\r\n\r\n42\r\nFonte: http://example.test\r\n"
        cleaned, counts = clean_text(text)
        self.assertEqual(cleaned, "Título\n\nAção e coração.\n")
        self.assertEqual(counts["page_number_lines"], 1)
        self.assertEqual(counts["editorial_lines"], 1)

    def test_exact_duplicate_and_whole_work_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source"
            output = source / "processed"
            (source / "Author").mkdir(parents=True)
            content = "A primeira obra.\r\n\r\nSegundo parágrafo.\r\n".encode("cp1252")
            (source / "Author" / "work.txt").write_bytes(content)
            (source / "work.txt").write_bytes(content)
            report = prepare_corpus(source, output)
            self.assertEqual(report["initial_txt_files"], 2)
            self.assertEqual(report["unique_exact_works"], 1)
            self.assertEqual(report["exact_duplicate_files"], 1)
            self.assertEqual(report["split_counts"], {"train": 1, "validation": 0})
            self.assertTrue((output / "train" / "W001.txt").is_file())


if __name__ == "__main__":
    unittest.main()
