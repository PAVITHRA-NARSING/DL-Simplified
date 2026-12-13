import unittest
from pipeline import analyze_predictions, baseline_predict, load_fixture, validate_records

class ErrorAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.records = load_fixture()
        self.predictions = baseline_predict(self.records)

    def test_fixture_has_six_unique_synthetic_records(self):
        self.assertEqual(len(self.records), 6)
        self.assertEqual(len({row["record_id"] for row in self.records}), 6)
        self.assertEqual([row["label"] for row in self.records], [0, 0, 0, 1, 1, 1])

    def test_injected_error_has_stable_id_values_and_reason(self):
        self.predictions["t008-05"] = 0
        report = analyze_predictions(self.records, self.predictions)
        self.assertEqual(report["errors"], [{"record_id": "t008-05", "expected": 1,
                         "predicted": 0, "reason_category": "false_negative"}])

    def test_correct_predictions_are_not_reported(self):
        report = analyze_predictions(self.records, self.predictions)
        self.assertEqual(report["errors"], [])
        self.assertEqual(report["error_count"], 0)

    def test_aggregate_counts_match_detail_rows(self):
        self.predictions["t008-01"] = 1
        self.predictions["t008-04"] = 0
        report = analyze_predictions(self.records, self.predictions)
        self.assertEqual(report["error_count"], len(report["errors"]))
        self.assertEqual(sum(report["error_counts_by_reason"].values()), len(report["errors"]))
        self.assertEqual(report["error_counts_by_reason"], {"false_positive": 1, "false_negative": 1})
        self.assertEqual(report["correct_count"] + report["error_count"], report["total_records"])

    def test_prediction_ids_must_match_exactly(self):
        with self.assertRaisesRegex(ValueError, "exactly one value"):
            analyze_predictions(self.records, {"unknown": 0})

    def test_prediction_values_must_be_binary_integers(self):
        self.predictions["t008-01"] = 0.5
        with self.assertRaisesRegex(ValueError, "integer 0 or 1"):
            analyze_predictions(self.records, self.predictions)

    def test_malformed_image_shape_is_rejected(self):
        bad = [dict(row) for row in self.records]
        bad[0]["pixels"] = [[0, 0]]
        with self.assertRaisesRegex(ValueError, "shape 4x4"):
            validate_records(bad)

    def test_duplicate_record_ids_are_rejected(self):
        bad = [dict(row) for row in self.records]
        bad[1]["record_id"] = bad[0]["record_id"]
        with self.assertRaisesRegex(ValueError, "unique"):
            validate_records(bad)

if __name__ == "__main__":
    unittest.main()
