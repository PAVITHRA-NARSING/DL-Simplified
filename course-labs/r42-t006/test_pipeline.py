import copy
import json
import unittest
from pathlib import Path

from pipeline import LogisticSmokeModel, load_records, validate_records, validate_splits

HERE = Path(__file__).parent
MANIFEST = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))


class SmokePipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = load_records()
        cls.splits = MANIFEST["splits"]
        cls.by_id = {row["record_id"]: row for row in cls.records}
        cls.model = LogisticSmokeModel(seed=MANIFEST["seed"],
                                       learning_rate=MANIFEST["algorithm"]["learning_rate"])
        cls.model.fit(cls.records, cls.splits, epochs=MANIFEST["algorithm"]["epochs"])

    def test_fixture_is_six_literal_synthetic_images_with_unique_ids_and_groups(self):
        self.assertEqual(len(self.records), 6)
        self.assertEqual([row["label"] for row in self.records], [0, 0, 0, 1, 1, 1])
        self.assertEqual(len({r["record_id"] for r in self.records}), 6)
        self.assertEqual(len({r["group_id"] for r in self.records}), 6)
        self.assertTrue(all(all(pixel == 0 for row in r["pixels"] for pixel in row)
                            for r in self.records[:3]))
        diagonal = [[255, 0, 0, 0], [0, 255, 0, 0], [0, 0, 255, 0], [0, 0, 0, 255]]
        self.assertTrue(all(r["pixels"] == diagonal for r in self.records[3:]))

    def test_splits_cover_all_records_without_group_leakage(self):
        validate_splits(self.records, self.splits)
        self.assertEqual(set(self.splits), {"train", "validation", "test"})
        self.assertEqual(sum(map(len, self.splits.values())), 6)

    def test_one_epoch_is_bounded_and_produces_finite_loss_and_predictions(self):
        self.assertEqual(self.model.step_count, 4)
        self.assertLessEqual(self.model.step_count, 20)
        self.assertTrue(math_is_finite(self.model.loss))
        self.assertEqual(len(self.model.predict(self.records)), 6)
        self.assertTrue(all(math_is_finite(p) for p in self.model.predict_proba(self.records)))

    def test_held_out_examples_have_expected_smoke_predictions(self):
        validation = [self.by_id[record_id] for record_id in self.splits["validation"]]
        test = [self.by_id[record_id] for record_id in self.splits["test"]]
        self.assertEqual(self.model.predict(validation), [0])
        self.assertEqual(self.model.predict(test), [1])

    def test_invalid_shape_is_rejected(self):
        malformed = copy.deepcopy(self.records)
        malformed[0]["pixels"] = [[0, 0, 0]]
        with self.assertRaisesRegex(ValueError, "shape 4x4"):
            validate_records(malformed)

    def test_invalid_label_and_unknown_field_are_rejected(self):
        bad_label = copy.deepcopy(self.records)
        bad_label[0]["label"] = 2
        with self.assertRaisesRegex(ValueError, "label"):
            validate_records(bad_label)
        extra = copy.deepcopy(self.records)
        extra[0]["filename"] = "not-in-schema.png"
        with self.assertRaisesRegex(ValueError, "exactly"):
            validate_records(extra)

    def test_split_overlap_and_group_leakage_are_rejected(self):
        overlap = {key: list(value) for key, value in self.splits.items()}
        overlap["validation"].append(overlap["train"][0])
        with self.assertRaisesRegex(ValueError, "more than one split"):
            validate_splits(self.records, overlap)
        leaked_records = copy.deepcopy(self.records)
        leaked_records[5]["group_id"] = leaked_records[0]["group_id"]
        with self.assertRaisesRegex(ValueError, "group leakage"):
            validate_splits(leaked_records, self.splits)

    def test_more_than_one_epoch_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "one epoch"):
            LogisticSmokeModel().fit(self.records, self.splits, epochs=2)


def math_is_finite(value):
    return isinstance(value, (int, float)) and value == value and abs(value) != float("inf")


if __name__ == "__main__":
    unittest.main()
