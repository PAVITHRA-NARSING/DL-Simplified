"""A deliberately incorrect expected label must fail with a non-zero exit."""
from pipeline import LogisticSmokeModel, load_records
import json
from pathlib import Path

records = load_records()
manifest = json.loads(Path(__file__).with_name("manifest.json").read_text(encoding="utf-8"))
by_id = {row["record_id"]: row for row in records}
model = LogisticSmokeModel(seed=manifest["seed"],
                           learning_rate=manifest["algorithm"]["learning_rate"])
model.fit(records, manifest["splits"], epochs=manifest["algorithm"]["epochs"])
actual = model.predict([by_id["t006-06"]])
wrong_expected = [0]
assert actual == wrong_expected, f"intentional negative control: expected {wrong_expected}, got {actual}"
