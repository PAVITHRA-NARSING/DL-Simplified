import copy
import json
import tempfile
import unittest
from pathlib import Path

from pipeline import (load_config, load_records, make_config, make_splits, predict,
                      save_config, split_records, validate_config, validate_records)

HERE = Path(__file__).parent


class ReproducibleConfigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = load_records()
        cls.config = make_config(cls.records, seed=42)

    def test_fixture_has_six_synthetic_images_and_unique_record_group_ids(self):
        self.assertEqual(len(self.records), 6)
        self.assertEqual([row["label"] for row in self.records], [0, 0, 0, 1, 1, 1])
        self.assertEqual(len({row["record_id"] for row in self.records}), 6)
        self.assertEqual(len({row["group_id"] for row in self.records}), 6)
        self.assertTrue(all(all(pixel == 0 for line in row["pixels"] for pixel in line)
                            for row in self.records[:3]))
        diagonal = [[255, 0, 0, 0], [0, 255, 0, 0], [0, 0, 255, 0], [0, 0, 0, 255]]
        self.assertTrue(all(row["pixels"] == diagonal for row in self.records[3:]))

    def test_config_contains_version_seed_order_splits_and_algorithm_settings(self):
        self.assertEqual(self.config["schema_version"], 1)
        self.assertEqual(self.config["seed"], 42)
        self.assertEqual(len(self.config["feature_order"]), 16)
        self.assertEqual(self.config["feature_order"][0], "pixel_r0_c0")
        self.assertEqual(self.config["feature_order"][-1], "pixel_r3_c3")
        self.assertEqual(self.config["algorithm"]["input_shape"], [4, 4])
        validate_config(self.config, self.records)

    def test_split_manifest_is_deterministic_and_group_isolated(self):
        self.assertEqual(self.config["splits"], make_splits(self.records, seed=42))
        assigned = {}
        for split, record_ids in self.config["splits"].items():
            for record_id in record_ids:
                self.assertNotIn(record_id, assigned)
                assigned[record_id] = split
        self.assertEqual(set(assigned), {row["record_id"] for row in self.records})
        groups = {row["group_id"]: assigned[row["record_id"]] for row in self.records}
        self.assertEqual(len(set(groups.values())), 3)

    def test_saved_and_reloaded_config_rebuilds_same_splits_and_predictions(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            save_config(path, self.config, self.records)
            loaded = load_config(path, self.records)
        self.assertEqual(loaded, self.config)
        before = {split: predict(rows, self.config)
                  for split, rows in split_records(self.records, self.config).items()}
        after = {split: predict(rows, loaded)
                 for split, rows in split_records(self.records, loaded).items()}
        self.assertEqual(before, after)
        self.assertEqual(before, {"train": [0, 0, 1, 1], "validation": [0], "test": [1]})

    def test_unknown_config_field_is_rejected(self):
        config = copy.deepcopy(self.config)
        config["dropout"] = 0.2
        with self.assertRaisesRegex(ValueError, "exactly the documented fields"):
            validate_config(config, self.records)

    def test_contradictory_algorithm_settings_are_rejected(self):
        config = copy.deepcopy(self.config)
        config["algorithm"]["comparison"] = "greater_or_equal"
        with self.assertRaisesRegex(ValueError, "contradict"):
            validate_config(config, self.records)

    def test_seed_and_split_id_contradiction_is_rejected(self):
        config = copy.deepcopy(self.config)
        config["seed"] = 43
        with self.assertRaisesRegex(ValueError, "contradict"):
            validate_config(config, self.records)

    def test_incompatible_image_shape_is_rejected(self):
        malformed = copy.deepcopy(self.records)
        malformed[0]["pixels"] = [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]]
        with self.assertRaisesRegex(ValueError, "shape 4x4"):
            validate_records(malformed)

    def test_invalid_label_is_rejected(self):
        malformed = copy.deepcopy(self.records)
        malformed[0]["label"] = 2
        with self.assertRaisesRegex(ValueError, "label"):
            validate_records(malformed)


if __name__ == "__main__":
    unittest.main()
