"""Wrong expected prediction for t009-06; the assertion must fail."""
from pipeline import load_fixture, predict_by_id
records = load_fixture()
predictions = predict_by_id(records)
expected = 0  # Deliberately wrong: the diagonal fixture baseline predicts 1.
actual = predictions["t009-06"]
print(f"record_id=t009-06 expected={expected} actual={actual}")
if actual != expected:
    raise SystemExit(1)
