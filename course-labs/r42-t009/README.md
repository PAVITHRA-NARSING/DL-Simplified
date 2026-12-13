# R42-T009: Image row-order perturbation

This offline smoke check tests one valid image-interface transformation: reverse the order of records while keeping stable IDs. The baseline returns predictions keyed by `record_id`; comparing these maps (or aligning both to the same ID list) proves that a row's result does not move to another record when input order changes.

The six-record fixture contains three synthetic all-zero 4×4 images labelled 0 and three synthetic white-diagonal 4×4 images labelled 1. Each has a unique record ID and group ID. The explicit split is four train IDs, one validation ID, and one test ID, with no overlap. No model is trained; the baseline is a deterministic fixture check.

The chosen unsupported input is a 3-column image. The validator rejects it because the declared contract requires 4×4 pixels. This test does not claim broad adversarial robustness.

Run offline with the Python standard library:

```sh
python3 -m unittest discover -s course-labs/r42-t009 -p "test_*.py"
python3 course-labs/r42-t009/negative_control.py
```

The fixture is pipeline verification only. It is not FER-2013 data and is not evidence of real-world or clinical performance. No training data, credentials, network, or external package is required.
