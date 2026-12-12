"""Bounded logistic smoke baseline for the synthetic R42-T006 image fixture."""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

EXPECTED_KEYS = {"record_id", "group_id", "pixels", "label"}
SPLIT_NAMES = {"train", "validation", "test"}


def load_records(path: Path | None = None) -> list[dict]:
    source = path or Path(__file__).with_name("fixture.json")
    records = json.loads(source.read_text(encoding="utf-8"))
    validate_records(records)
    return records


def validate_records(records: list[dict]) -> None:
    if not isinstance(records, list) or not records:
        raise ValueError("records must be a non-empty list")
    seen: set[str] = set()
    for record in records:
        if not isinstance(record, dict) or set(record) != EXPECTED_KEYS:
            raise ValueError("each record must contain exactly record_id, group_id, pixels, label")
        for key in ("record_id", "group_id"):
            if not isinstance(record[key], str) or not record[key].strip():
                raise ValueError(f"{key} must be a non-empty string")
        if record["record_id"] in seen:
            raise ValueError("record_id values must be unique")
        seen.add(record["record_id"])
        pixels = record["pixels"]
        if not isinstance(pixels, list) or len(pixels) != 4 or any(
            not isinstance(row, list) or len(row) != 4 for row in pixels
        ):
            raise ValueError("pixels must have shape 4x4")
        for row in pixels:
            for pixel in row:
                if type(pixel) is not int or not 0 <= pixel <= 255:
                    raise ValueError("pixels must be integers in [0, 255]")
        if type(record["label"]) is not int or record["label"] not in (0, 1):
            raise ValueError("label must be integer 0 or 1")


def validate_splits(records: list[dict], splits: dict) -> None:
    validate_records(records)
    if not isinstance(splits, dict) or set(splits) != SPLIT_NAMES:
        raise ValueError("splits must define exactly train, validation, and test")
    id_to_group = {row["record_id"]: row["group_id"] for row in records}
    seen_ids: set[str] = set()
    seen_groups: dict[str, str] = {}
    for name in ("train", "validation", "test"):
        ids = splits[name]
        if not isinstance(ids, list) or not ids:
            raise ValueError(f"{name} split must be a non-empty list")
        for record_id in ids:
            if record_id not in id_to_group:
                raise ValueError(f"unknown record_id in {name}: {record_id}")
            if record_id in seen_ids:
                raise ValueError(f"record_id appears in more than one split: {record_id}")
            seen_ids.add(record_id)
            group = id_to_group[record_id]
            previous = seen_groups.setdefault(group, name)
            if previous != name:
                raise ValueError(f"group leakage across {previous} and {name}: {group}")
    if seen_ids != set(id_to_group):
        raise ValueError("every record must appear in exactly one split")


def _feature(record: dict) -> float:
    return sum(pixel for row in record["pixels"] for pixel in row) / 1020.0


def _sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exp_value = math.exp(value)
    return exp_value / (1.0 + exp_value)


class LogisticSmokeModel:
    """Tiny seeded logistic baseline with a strict one-epoch update bound."""

    def __init__(self, seed: int = 42, learning_rate: float = 1.0):
        if type(seed) is not int or not math.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("seed and learning_rate must be valid")
        rng = random.Random(seed)
        self.weight = rng.uniform(-0.01, 0.01)
        self.bias = rng.uniform(-0.01, 0.01)
        self.learning_rate = learning_rate
        self.trained_ids: tuple[str, ...] = ()
        self.step_count = 0
        self.loss = math.nan

    def fit(self, records: list[dict], splits: dict, *, epochs: int = 1) -> "LogisticSmokeModel":
        validate_splits(records, splits)
        if epochs != 1:
            raise ValueError("smoke run is limited to one epoch")
        by_id = {row["record_id"]: row for row in records}
        train_ids = splits["train"]
        if len(train_ids) > 20:
            raise ValueError("smoke run is limited to 20 update steps")
        self.trained_ids = tuple(train_ids)
        losses = []
        self.step_count = 0
        for record_id in train_ids:
            row = by_id[record_id]
            feature = _feature(row)
            probability = _sigmoid(self.weight * feature + self.bias)
            epsilon = 1e-12
            losses.append(-(row["label"] * math.log(max(probability, epsilon)) +
                            (1 - row["label"]) * math.log(max(1.0 - probability, epsilon))))
            error = probability - row["label"]
            self.weight -= self.learning_rate * error * feature
            self.bias -= self.learning_rate * error
            self.step_count += 1
        self.loss = sum(losses) / len(losses)
        if not math.isfinite(self.loss) or not math.isfinite(self.weight) or not math.isfinite(self.bias):
            raise ValueError("training produced a non-finite value")
        return self

    def predict_proba(self, records: list[dict]) -> list[float]:
        validate_records(records)
        probabilities = [_sigmoid(self.weight * _feature(row) + self.bias) for row in records]
        if not all(math.isfinite(value) for value in probabilities):
            raise ValueError("prediction produced a non-finite value")
        return probabilities

    def predict(self, records: list[dict]) -> list[int]:
        return [int(probability >= 0.5) for probability in self.predict_proba(records)]
