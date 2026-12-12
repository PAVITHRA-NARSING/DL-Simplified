"""Small, deterministic majority-class baseline for a synthetic image fixture."""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from typing import Mapping, Sequence


SPLITS = ("train", "validation", "test")
DEFAULT_SEED = 0


def validate_records(records: Sequence[Mapping[str, object]]) -> None:
    """Raise ValueError if records do not match the 4x4 grayscale contract."""
    if not isinstance(records, Sequence) or isinstance(records, (str, bytes)) or not records:
        raise ValueError("records must be a non-empty sequence")

    seen_ids = set()
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise ValueError(f"record at index {index} must be an object")

        record_id = record.get("record_id")
        if not isinstance(record_id, str) or not record_id.strip():
            raise ValueError(f"record at index {index} needs a non-empty record_id")
        if record_id in seen_ids:
            raise ValueError(f"duplicate record_id: {record_id}")
        seen_ids.add(record_id)

        group_id = record.get("group_id")
        if not isinstance(group_id, str) or not group_id.strip():
            raise ValueError(f"record {record_id} needs a non-empty group_id")

        pixels = record.get("pixels")
        if not isinstance(pixels, Sequence) or isinstance(pixels, (str, bytes)) or len(pixels) != 4:
            raise ValueError(f"record {record_id} pixels must contain exactly 4 rows")
        for row_index, row in enumerate(pixels):
            if not isinstance(row, Sequence) or isinstance(row, (str, bytes)) or len(row) != 4:
                raise ValueError(f"record {record_id} pixels row {row_index} must contain 4 values")
            for column_index, value in enumerate(row):
                if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 255:
                    raise ValueError(
                        f"record {record_id} pixels[{row_index}][{column_index}] "
                        "must be an integer from 0 to 255"
                    )

        label = record.get("label")
        if isinstance(label, bool) or not isinstance(label, int) or label not in (0, 1):
            raise ValueError(f"record {record_id} label must be integer 0 or 1")


def build_split_manifest(
    records: Sequence[Mapping[str, object]], seed: int = DEFAULT_SEED
) -> dict[str, list[str]]:
    """Assign whole groups to train/validation/test with a reproducible seed."""
    validate_records(records)
    groups = defaultdict(list)
    for record in records:
        groups[record["group_id"]].append(record["record_id"])
    group_ids = sorted(groups)
    if len(group_ids) < len(SPLITS):
        raise ValueError("at least three distinct groups are needed for non-empty splits")

    random.Random(seed).shuffle(group_ids)
    assigned = {name: set() for name in SPLITS}
    for index, group_id in enumerate(group_ids):
        assigned[SPLITS[index % len(SPLITS)]].add(group_id)

    return {
        split: [record["record_id"] for record in records if record["group_id"] in assigned[split]]
        for split in SPLITS
    }


def validate_split_manifest(
    records: Sequence[Mapping[str, object]], manifest: Mapping[str, Sequence[str]]
) -> None:
    """Raise ValueError unless IDs are covered once and groups stay isolated."""
    validate_records(records)
    if not isinstance(manifest, Mapping) or set(manifest) != set(SPLITS):
        raise ValueError("manifest must contain exactly train, validation, and test")

    known_ids = {record["record_id"] for record in records}
    assignment = {}
    for split in SPLITS:
        record_ids = manifest[split]
        if not isinstance(record_ids, Sequence) or isinstance(record_ids, (str, bytes)) or not record_ids:
            raise ValueError(f"{split} must contain at least one record ID")
        for record_id in record_ids:
            if record_id not in known_ids:
                raise ValueError(f"unknown record_id in {split}: {record_id}")
            if record_id in assignment:
                raise ValueError(f"record_id appears more than once: {record_id}")
            assignment[record_id] = split
    if set(assignment) != known_ids:
        raise ValueError("manifest must assign every record exactly once")

    group_splits = defaultdict(set)
    for record in records:
        group_splits[record["group_id"]].add(assignment[record["record_id"]])
    for group_id, splits in group_splits.items():
        if len(splits) > 1:
            raise ValueError(f"group_id crosses splits: {group_id}")


def fit_majority_class(
    records: Sequence[Mapping[str, object]], train_ids: Sequence[str]
) -> dict[str, object]:
    """Estimate the most frequent label using only the supplied training IDs."""
    validate_records(records)
    if not train_ids:
        raise ValueError("training IDs must not be empty")
    if len(set(train_ids)) != len(train_ids):
        raise ValueError("training IDs must be unique")
    by_id = {record["record_id"]: record for record in records}
    unknown = set(train_ids) - set(by_id)
    if unknown:
        raise ValueError(f"unknown training record IDs: {sorted(unknown)}")

    counts = Counter(by_id[record_id]["label"] for record_id in train_ids)
    # Deterministic tie rule: choose the smaller class label.
    prediction = min(counts, key=lambda label: (-counts[label], label))
    return {"class_counts": {label: counts.get(label, 0) for label in (0, 1)}, "prediction": prediction}


def evaluate_majority_baseline(
    records: Sequence[Mapping[str, object]], manifest: Mapping[str, Sequence[str]]
) -> dict[str, object]:
    """Fit from train IDs and report accuracy/confusion counts on test IDs only."""
    validate_split_manifest(records, manifest)
    model = fit_majority_class(records, manifest["train"])
    by_id = {record["record_id"]: record for record in records}
    test_ids = list(manifest["test"])
    prediction = model["prediction"]
    rows = [
        {"record_id": record_id, "actual": by_id[record_id]["label"], "predicted": prediction}
        for record_id in test_ids
    ]
    correct = sum(row["actual"] == row["predicted"] for row in rows)
    confusion = {
        "true_negative": sum(row["actual"] == 0 and row["predicted"] == 0 for row in rows),
        "false_positive": sum(row["actual"] == 0 and row["predicted"] == 1 for row in rows),
        "false_negative": sum(row["actual"] == 1 and row["predicted"] == 0 for row in rows),
        "true_positive": sum(row["actual"] == 1 and row["predicted"] == 1 for row in rows),
    }
    return {
        "training_ids": list(manifest["train"]),
        "training_label_counts": model["class_counts"],
        "predicted_class": prediction,
        "test_ids": test_ids,
        "predictions": rows,
        "accuracy": correct / len(rows),
        "confusion": confusion,
    }
