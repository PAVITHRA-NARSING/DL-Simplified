"""Serializable, reproducible configuration for a synthetic image fixture."""
from __future__ import annotations

import json
import random
from pathlib import Path

RECORD_KEYS = {"record_id", "group_id", "pixels", "label"}
CONFIG_KEYS = {"schema_version", "seed", "feature_order", "splits", "algorithm"}
SPLIT_NAMES = ("train", "validation", "test")
ALGORITHM = {
    "name": "nonzero-total-intensity-baseline",
    "threshold": 0,
    "comparison": "strictly_greater",
    "input_shape": [4, 4],
}


def feature_names() -> list[str]:
    return [f"pixel_r{row}_c{column}" for row in range(4) for column in range(4)]


def validate_records(records: list[dict]) -> None:
    if not isinstance(records, list) or not records:
        raise ValueError("records must be a non-empty list")
    ids: set[str] = set()
    for record in records:
        if not isinstance(record, dict) or set(record) != RECORD_KEYS:
            raise ValueError("each record must contain exactly record_id, group_id, pixels, label")
        if any(not isinstance(record[key], str) or not record[key].strip()
               for key in ("record_id", "group_id")):
            raise ValueError("record_id and group_id must be non-empty strings")
        if record["record_id"] in ids:
            raise ValueError("record_id values must be unique")
        ids.add(record["record_id"])
        pixels = record["pixels"]
        if (not isinstance(pixels, list) or len(pixels) != 4 or
                any(not isinstance(row, list) or len(row) != 4 for row in pixels)):
            raise ValueError("pixels must have shape 4x4")
        if any(type(value) is not int or not 0 <= value <= 255
               for row in pixels for value in row):
            raise ValueError("pixels must be integers in [0, 255]")
        if type(record["label"]) is not int or record["label"] not in (0, 1):
            raise ValueError("label must be integer 0 or 1")


def load_records(path: Path | None = None) -> list[dict]:
    source = path or Path(__file__).with_name("fixture.json")
    records = json.loads(source.read_text(encoding="utf-8"))
    validate_records(records)
    return records


def make_splits(records: list[dict], seed: int) -> dict[str, list[str]]:
    validate_records(records)
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    grouped: dict[str, set[int]] = {}
    for row in records:
        grouped.setdefault(row["group_id"], set()).add(row["label"])
    if any(len(labels) != 1 for labels in grouped.values()):
        raise ValueError("each group must contain one label only")
    ids_by_label: dict[int, list[str]] = {0: [], 1: []}
    for row in records:
        ids_by_label[row["label"]].append(row["group_id"])
    group_to_ids: dict[str, list[str]] = {}
    for row in records:
        group_to_ids.setdefault(row["group_id"], []).append(row["record_id"])
    groups_by_label = {label: sorted(set(groups)) for label, groups in ids_by_label.items()}
    if any(len(groups) < 3 for groups in groups_by_label.values()):
        raise ValueError("need at least three distinct groups per label")
    train_groups: list[str] = []
    validation_groups: list[str] = []
    test_groups: list[str] = []
    for label, groups in groups_by_label.items():
        random.Random(seed + label).shuffle(groups)
        train_groups.extend(groups[:2])
        if label == 0:
            validation_groups.extend(groups[2:])
        else:
            test_groups.extend(groups[2:])
    return {
        "train": sorted(record_id for group in train_groups for record_id in group_to_ids[group]),
        "validation": sorted(record_id for group in validation_groups for record_id in group_to_ids[group]),
        "test": sorted(record_id for group in test_groups for record_id in group_to_ids[group]),
    }


def make_config(records: list[dict], seed: int = 42) -> dict:
    return {
        "schema_version": 1,
        "seed": seed,
        "feature_order": feature_names(),
        "splits": make_splits(records, seed),
        "algorithm": dict(ALGORITHM),
    }


def validate_config(config: dict, records: list[dict] | None = None) -> None:
    if not isinstance(config, dict) or set(config) != CONFIG_KEYS:
        raise ValueError("configuration must contain exactly the documented fields")
    if config["schema_version"] != 1:
        raise ValueError("unsupported schema_version")
    if type(config["seed"]) is not int:
        raise ValueError("seed must be an integer")
    if config["feature_order"] != feature_names():
        raise ValueError("feature_order must be the canonical row-major 4x4 order")
    if config["algorithm"] != ALGORITHM:
        raise ValueError("algorithm settings contradict the supported baseline")
    splits = config["splits"]
    if not isinstance(splits, dict) or set(splits) != set(SPLIT_NAMES):
        raise ValueError("splits must define exactly train, validation, and test")
    seen: set[str] = set()
    for split in SPLIT_NAMES:
        ids = splits[split]
        if not isinstance(ids, list) or not ids:
            raise ValueError(f"{split} split must be a non-empty list")
        for record_id in ids:
            if not isinstance(record_id, str) or not record_id:
                raise ValueError("split IDs must be non-empty strings")
            if record_id in seen:
                raise ValueError("split IDs must not overlap")
            seen.add(record_id)
    if records is not None:
        validate_records(records)
        expected_ids = {row["record_id"] for row in records}
        if seen != expected_ids:
            raise ValueError("split IDs must cover the fixture exactly")
        expected = make_splits(records, config["seed"])
        if config["splits"] != expected:
            raise ValueError("split IDs contradict the configured seed and split rule")


def save_config(path: Path, config: dict, records: list[dict]) -> None:
    validate_config(config, records)
    path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_config(path: Path, records: list[dict]) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    validate_config(config, records)
    return config


def flatten_features(record: dict, order: list[str]) -> list[int]:
    validate_records([record])
    values = {f"pixel_r{row}_c{column}": record["pixels"][row][column]
              for row in range(4) for column in range(4)}
    return [values[name] for name in order]


def predict(records: list[dict], config: dict) -> list[int]:
    validate_records(records)
    validate_config(config)
    threshold = config["algorithm"]["threshold"]
    predictions = []
    for record in records:
        features = flatten_features(record, config["feature_order"])
        predictions.append(int(sum(features) > threshold))
    return predictions


def split_records(records: list[dict], config: dict) -> dict[str, list[dict]]:
    validate_config(config, records)
    by_id = {row["record_id"]: row for row in records}
    return {split: [by_id[record_id] for record_id in config["splits"][split]]
            for split in SPLIT_NAMES}
