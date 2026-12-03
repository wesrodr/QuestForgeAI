import json
from pathlib import Path
import unittest

from backend.training.data_splits import reproduce_family_split


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = PROJECT_ROOT / "dataset" / "splits_manifest.json"


class TestGroupedDataSplit(unittest.TestCase):
    @unittest.skipUnless(MANIFEST_PATH.is_file(),
                         "Manifesto de split do dataset V4 arquivado; teste histórico requer restauração do backup.")
    def test_frozen_manifest_is_reproducible_and_keeps_families_together(self):
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        assignment, candidate_seed, _score = reproduce_family_split(
            manifest["records"], seed=manifest["seed"],
            search_count=manifest["search_count"],
        )
        self.assertEqual(candidate_seed, manifest["candidate_seed"])
        self.assertEqual(
            [assignment[i] for i in range(len(assignment))],
            [record["split"] for record in manifest["records"]],
        )
        self.assertEqual(manifest["counts"], {"train": 400, "validation": 50, "test": 50})
        family_split = {}
        for record in manifest["records"]:
            prior = family_split.setdefault(record["family"], record["split"])
            self.assertEqual(prior, record["split"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
