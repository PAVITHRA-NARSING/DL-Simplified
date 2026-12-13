import unittest
from pipeline import SPLITS, align_by_id, load_fixture, predict_by_id, validate_records

class InputPerturbationTests(unittest.TestCase):
    def setUp(self):
        self.records = load_fixture()

    def test_fixture_contains_six_unique_synthetic_images(self):
        self.assertEqual(len(self.records), 6)
        self.assertEqual(len({row["record_id"] for row in self.records}), 6)
        self.assertEqual([row["label"] for row in self.records], [0, 0, 0, 1, 1, 1])

    def test_train_validation_test_ids_are_explicit_and_disjoint(self):
        self.assertEqual({key: len(ids) for key, ids in SPLITS.items()},
                         {"train": 4, "validation": 1, "test": 1})
        values = [record_id for ids in SPLITS.values() for record_id in ids]
        self.assertEqual(len(values), len(set(values)))

    def test_reordering_records_preserves_prediction_by_id(self):
        original = predict_by_id(self.records)
        reordered = predict_by_id(list(reversed(self.records)))
        self.assertEqual(original, reordered)
        ids = [row["record_id"] for row in self.records]
        self.assertEqual(align_by_id(reordered, ids), [original[key] for key in ids])

    def test_reordered_records_keep_each_expected_value_attached_to_id(self):
        original = {row["record_id"]: row["label"] for row in self.records}
        reversed_records = list(reversed(self.records))
        after = {row["record_id"]: row["label"] for row in reversed_records}
        self.assertEqual(original, after)

    def test_unsupported_shape_is_rejected(self):
        bad = [dict(row) for row in self.records]
        bad[0]["pixels"] = [[0, 0, 0]]
        with self.assertRaisesRegex(ValueError, "shape 4x4"):
            predict_by_id(bad)

    def test_missing_record_field_is_rejected(self):
        bad = [dict(row) for row in self.records]
        del bad[0]["group_id"]
        with self.assertRaisesRegex(ValueError, "must contain"):
            validate_records(bad)

    def test_duplicate_ids_are_rejected(self):
        bad = [dict(row) for row in self.records]
        bad[1]["record_id"] = bad[0]["record_id"]
        with self.assertRaisesRegex(ValueError, "unique"):
            validate_records(bad)

    def test_id_alignment_rejects_missing_or_extra_predictions(self):
        with self.assertRaisesRegex(ValueError, "exactly"):
            align_by_id({"extra": 0}, ["t009-01"])

if __name__ == "__main__":
    unittest.main()
