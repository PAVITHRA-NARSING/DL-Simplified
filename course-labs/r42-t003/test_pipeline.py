import json
import unittest
from pathlib import Path

from pipeline import (
    build_split_manifest,
    evaluate_majority_baseline,
    fit_majority_class,
    validate_records,
    validate_split_manifest,
)


FIXTURE = Path(__file__).with_name("fixture.json")
MANIFEST = Path(__file__).with_name("manifest.json")


class MajorityBaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = json.loads(FIXTURE.read_text(encoding="utf-8"))
        cls.manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))

    def test_fixture_has_six_synthetic_records_and_both_pixel_patterns(self):
        self.assertEqual(len(self.records), 6)
        self.assertEqual([row["label"] for row in self.records], [0, 0, 0, 1, 1, 1])
        self.assertEqual(validate_records(self.records), None)
        for record in self.records[:3]:
            self.assertTrue(all(pixel == 0 for row in record["pixels"] for pixel in row))
        diagonal = [[255, 0, 0, 0], [0, 255, 0, 0], [0, 0, 255, 0], [0, 0, 0, 255]]
        for record in self.records[3:]:
            self.assertEqual(record["pixels"], diagonal)

    def test_fixture_ids_are_unique_and_groups_are_declared(self):
        ids = [record["record_id"] for record in self.records]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(all(record["group_id"] for record in self.records))

    def test_rejects_duplicate_ids_bad_pixels_and_bad_labels(self):
        records = [dict(row) for row in self.records]
        records[1] = dict(records[1], record_id=records[0]["record_id"])
        with self.assertRaisesRegex(ValueError, "duplicate record_id"):
            validate_records(records)

        records = [dict(row) for row in self.records]
        records[0] = dict(records[0], pixels=[[0, 0], [0, 0]])
        with self.assertRaisesRegex(ValueError, "exactly 4 rows"):
            validate_records(records)

        records = [dict(row) for row in self.records]
        records[0] = dict(records[0], label=2)
        with self.assertRaisesRegex(ValueError, "label must be integer 0 or 1"):
            validate_records(records)

    def test_seeded_group_split_matches_checked_in_manifest(self):
        self.assertEqual(build_split_manifest(self.records, seed=0), self.manifest)
        self.assertEqual(build_split_manifest(self.records, seed=0), build_split_manifest(self.records, seed=0))
        validate_split_manifest(self.records, self.manifest)

    def test_split_manifest_rejects_group_leakage(self):
        leaking = {
            "train": ["zero-01"],
            "validation": ["diagonal-01", "zero-03", "diagonal-03"],
            "test": ["zero-02", "diagonal-02"],
        }
        with self.assertRaisesRegex(ValueError, "group_id crosses splits"):
            validate_split_manifest(self.records, leaking)

    def test_split_manifest_requires_complete_nonoverlapping_ids(self):
        missing = {"train": ["zero-01"], "validation": ["zero-03", "diagonal-03"], "test": ["zero-02", "diagonal-02"]}
        with self.assertRaisesRegex(ValueError, "assign every record exactly once"):
            validate_split_manifest(self.records, missing)

    def test_majority_parameters_use_training_labels_only_and_ties_choose_zero(self):
        model = fit_majority_class(self.records, self.manifest["train"])
        self.assertEqual(model, {"class_counts": {0: 1, 1: 1}, "prediction": 0})

        changed_held_out = [dict(row) for row in self.records]
        for row in changed_held_out:
            if row["record_id"] in self.manifest["validation"] + self.manifest["test"]:
                row["label"] = 1 - row["label"]
        self.assertEqual(fit_majority_class(changed_held_out, self.manifest["train"]), model)

    def test_rejects_empty_or_unknown_training_ids(self):
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            fit_majority_class(self.records, [])
        with self.assertRaisesRegex(ValueError, "unknown training record IDs"):
            fit_majority_class(self.records, ["missing"])

    def test_held_out_metric_uses_only_test_records(self):
        result = evaluate_majority_baseline(self.records, self.manifest)
        self.assertEqual(result["training_ids"], self.manifest["train"])
        self.assertEqual(result["test_ids"], self.manifest["test"])
        self.assertEqual(result["predicted_class"], 0)
        self.assertEqual(result["accuracy"], 0.5)
        self.assertEqual(result["confusion"], {
            "true_negative": 1,
            "false_positive": 0,
            "false_negative": 1,
            "true_positive": 0,
        })
        self.assertEqual({row["record_id"] for row in result["predictions"]}, set(self.manifest["test"]))


if __name__ == "__main__":
    unittest.main()
