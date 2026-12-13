"""ID-stable image fixture prediction used to test input row-order changes."""
from __future__ import annotations
import json
from pathlib import Path

RECORD_KEYS = {"record_id", "group_id", "pixels", "label"}
SPLITS = {
    "train": ["t009-01", "t009-02", "t009-04", "t009-05"],
    "validation": ["t009-03"],
    "test": ["t009-06"],
}


def validate_records(records: list[dict]) -> None:
    if not isinstance(records, list) or not records:
        raise ValueError("records must be a non-empty list")
    seen: set[str] = set()
    for record in records:
        if not isinstance(record, dict) or set(record) != RECORD_KEYS:
            raise ValueError("each record must contain record_id, group_id, pixels, and label")
        for key in ("record_id", "group_id"):
            if not isinstance(record[key], str) or not record[key].strip():
                raise ValueError(f"{key} must be a non-empty string")
        if record["record_id"] in seen:
            raise ValueError("record_id values must be unique")
        seen.add(record["record_id"])
        pixels = record["pixels"]
        if (not isinstance(pixels, list) or len(pixels) != 4 or
                any(not isinstance(row, list) or len(row) != 4 for row in pixels)):
            raise ValueError("pixels must have shape 4x4")
        if any(type(value) is not int or not 0 <= value <= 255
               for row in pixels for value in row):
            raise ValueError("pixels must be integers in [0, 255]")
        if type(record["label"]) is not int or record["label"] not in (0, 1):
            raise ValueError("label must be integer 0 or 1")
    if seen != {record_id for split in SPLITS.values() for record_id in split}:
        raise ValueError("fixture IDs must match the explicit train/validation/test splits")
    if any(set(SPLITS[left]) & set(SPLITS[right]) for left, right in
           (("train", "validation"), ("train", "test"), ("validation", "test"))):
        raise ValueError("split IDs must be disjoint")


def load_fixture(path: Path | None = None) -> list[dict]:
    source = path or Path(__file__).with_name("fixture.json")
    records = json.loads(source.read_text(encoding="utf-8"))
    validate_records(records)
    return records


def predict_by_id(records: list[dict]) -> dict[str, int]:
    """A fixed threshold baseline; output keys preserve record identity."""
    validate_records(records)
    return {record["record_id"]: int(any(pixel for row in record["pixels"] for pixel in row))
            for record in records}


def align_by_id(predictions: dict[str, int], record_ids: list[str]) -> list[int]:
    if not isinstance(predictions, dict) or set(predictions) != set(record_ids):
        raise ValueError("prediction IDs must match the requested record IDs exactly")
    return [predictions[record_id] for record_id in record_ids]
