# R42-T008: Synthetic image error analysis

This bounded example reports classification errors by stable `record_id`, expected label, predicted label, and reason category. It classifies mismatches as `false_positive` or `false_negative`; correct records are omitted. Aggregate counts are derived from the detailed error rows.

`fixture.json` contains six synthetic 4×4 grayscale records (three all-zero images labelled 0 and three white-diagonal images labelled 1). Each has a unique record ID and group ID. The tiny baseline predicts label 1 when any pixel is nonzero. The saved evidence deliberately changes one prediction to demonstrate the false-negative path.

Run offline with the Python standard library:

```sh
python3 -m unittest discover -s course-labs/r42-t008 -p "test_*.py"
python3 course-labs/r42-t008/negative_control.py
```

This fixture is only pipeline verification data. It is not the EuroSAT dataset and provides no evidence of real-world performance. No training data, credentials, network access, or external packages are used.
