"""Intentionally assert the wrong expected error count; exit must be nonzero."""
from pipeline import analyze_predictions, baseline_predict, load_fixture
records = load_fixture()
predictions = baseline_predict(records)
predictions["t008-05"] = 0
report = analyze_predictions(records, predictions)
expected_error_count = 0  # Deliberately wrong: the injected error must be counted.
actual_error_count = report["error_count"]
print(f"expected_error_count={expected_error_count}")
print(f"actual_error_count={actual_error_count}")
print(f"errors={report['errors']}")
if actual_error_count != expected_error_count:
    raise SystemExit(1)
