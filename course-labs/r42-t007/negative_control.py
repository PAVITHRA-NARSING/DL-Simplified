"""An intentionally incorrect expected held-out label must fail."""
from pipeline import load_config, load_records, predict, split_records
import json
from pathlib import Path

records = load_records()
config_path = Path(__file__).with_name("config.json")
config = load_config(config_path, records)
test_rows = split_records(records, config)["test"]
actual = predict(test_rows, config)
wrong_expected = [0]
assert actual == wrong_expected, f"intentional negative control: expected {wrong_expected}, got {actual}"
