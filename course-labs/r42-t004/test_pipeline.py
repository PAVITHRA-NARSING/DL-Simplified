import json
import unittest
from pathlib import Path

from pipeline import classification_metrics, mean_absolute_error


FIXTURE = Path(__file__).with_name("fixture.json")
MANIFEST = Path(__file__).with_name("manifest.json")


class MetricTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = json.loads(FIXTURE.read_text(encoding="utf-8"))
        cls.manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))

    def test_fixture_has_six_synthetic_images_and_valid_grouped_splits(self):
        self.assertEqual(len(self.records), 6)
        self.assertEqual([row["label"] for row in self.records], [0, 0, 0, 1, 1, 1])
        ids = [row["record_id"] for row in self.records]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(all(row.get("group_id") for row in self.records))
        for row in self.records[:3]:
            self.assertTrue(all(pixel == 0 for line in row["pixels"] for pixel in line))
        diagonal = [[255, 0, 0, 0], [0, 255, 0, 0], [0, 0, 255, 0], [0, 0, 0, 255]]
        for row in self.records[3:]:
            self.assertEqual(row["pixels"], diagonal)
        self.assertEqual(set(self.manifest), {"train", "validation", "test"})
        self.assertTrue(all(self.manifest[name] for name in ("train", "validation", "test")))
        assigned = {}
        for split, record_ids in self.manifest.items():
            for record_id in record_ids:
                self.assertNotIn(record_id, assigned)
                assigned[record_id] = split
        self.assertEqual(set(assigned), set(ids))
        group_splits = {}
        for row in self.records:
            group_splits.setdefault(row["group_id"], set()).add(assigned[row["record_id"]])
        self.assertTrue(all(len(splits) == 1 for splits in group_splits.values()))

    def test_classification_example_binary_metrics_and_confusion(self):
        result = classification_metrics([1, 1, 0, 0], [1, 0, 1, 0])
        self.assertEqual(result["binary"], {"precision": 0.5, "recall": 0.5, "f1": 0.5})
        self.assertEqual(result["accuracy"], 0.5)
        self.assertEqual(result["confusion"], {"tp": 1, "fp": 1, "fn": 1, "tn": 1})

    def test_macro_average_is_equal_weight_over_labels_zero_and_one(self):
        result = classification_metrics([1, 1, 0, 0], [1, 0, 1, 0])
        self.assertEqual(result["macro"], {"precision": 0.5, "recall": 0.5, "f1": 0.5})

    def test_zero_denominators_return_zero(self):
        result = classification_metrics([0, 0], [0, 0])
        self.assertEqual(result["binary"], {"precision": 0.0, "recall": 0.0, "f1": 0.0})
        self.assertEqual(result["macro"], {"precision": 0.5, "recall": 0.5, "f1": 0.5})
        self.assertEqual(result["zero_division"], 0.0)

    def test_rejects_mismatched_classification_lengths(self):
        with self.assertRaisesRegex(ValueError, "equal lengths"):
            classification_metrics([1, 0], [1])

    def test_rejects_empty_and_invalid_classification_labels(self):
        with self.assertRaisesRegex(ValueError, "non-empty sequence"):
            classification_metrics([], [])
        with self.assertRaisesRegex(ValueError, "integers 0 or 1"):
            classification_metrics([0, 2], [0, 1])
        with self.assertRaisesRegex(ValueError, "positive_label must be 0 or 1"):
            classification_metrics([0, 1], [0, 1], positive_label=True)

    def test_regression_mae_example(self):
        self.assertAlmostEqual(mean_absolute_error([1, 2, 3], [1, 3, 2]), 2 / 3)

    def test_rejects_mismatched_or_non_finite_regression_values(self):
        with self.assertRaisesRegex(ValueError, "equal lengths"):
            mean_absolute_error([1, 2], [1])
        with self.assertRaisesRegex(ValueError, "finite numbers"):
            mean_absolute_error([1, float("inf")], [1, 2])


if __name__ == "__main__":
    unittest.main()
