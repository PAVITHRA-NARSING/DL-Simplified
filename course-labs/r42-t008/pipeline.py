"""Small, ID-aligned error analysis for a synthetic image fixture."""
from __future__ import annotations
import json
from pathlib import Path

RECORD_KEYS = {"record_id", "group_id", "pixels", "label"}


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


def load_fixture(path: Path | None = None) -> list[dict]:
    source = path or Path(__file__).with_name("fixture.json")
    records = json.loads(source.read_text(encoding="utf-8"))
    validate_records(records)
    return records


def baseline_predict(records: list[dict]) -> dict[str, int]:
    """Predict 1 when any pixel is nonzero; fixture baseline only."""
    validate_records(records)
    return {row["record_id"]: int(any(value for pixels_row in row["pixels"] for value in pixels_row))
            for row in records}


def analyze_predictions(records: list[dict], predictions: dict[str, int]) -> dict:
    """Return mismatches by stable ID and aggregate counts from those rows."""
    validate_records(records)
    expected_ids = {row["record_id"] for row in records}
    if not isinstance(predictions, dict) or set(predictions) != expected_ids:
        raise ValueError("predictions must contain exactly one value for each record_id")
    if any(type(value) is not int or value not in (0, 1) for value in predictions.values()):
        raise ValueError("predictions must be integer 0 or 1")
    errors = []
    for record in records:
        expected, predicted = record["label"], predictions[record["record_id"]]
        if predicted != expected:
            errors.append({"record_id": record["record_id"], "expected": expected,
                           "predicted": predicted,
                           "reason_category": "false_positive" if predicted else "false_negative"})
    counts = {"false_positive": 0, "false_negative": 0}
    for error in errors:
        counts[error["reason_category"]] += 1
    return {"schema_version": 1,
            "scope": "synthetic pipeline verification only; not EuroSAT or real-world performance",
            "total_records": len(records), "correct_count": len(records) - len(errors),
            "error_count": len(errors), "error_counts_by_reason": counts, "errors": errors}


def write_report(report: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
