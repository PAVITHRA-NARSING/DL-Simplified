# R42-T003: Majority-class baseline for a synthetic image fixture

This offline CPU smoke example uses six **synthetic 4×4 grayscale images**:
three all-zero images labelled `0` and three white-diagonal images (white is
`255`) labelled `1`. Each record has a unique `record_id` and a `group_id`.
It is pipeline verification data, not the Grad-CAM project dataset or evidence
of real-world performance.

The baseline predicts the most frequent label in the training split. When
training counts tie, it picks the smaller label, so this fixture predicts `0`.
The split manifest keeps each two-record group intact: one group each for
training, validation and testing. Seed `0` makes group assignment reproducible.
The baseline has no tuned settings, so validation is held out and not used.
Only training labels set the prediction; accuracy and the confusion counts are
calculated from the fixed test records. The expected test accuracy is `0.5`.

No CNN is trained in this bounded task, so there are no activations or learned
weights to explain with Grad-CAM. The component therefore reports a simple
classification baseline and does not claim to generate Grad-CAM maps.

Tested with Python 3.9.6; the code uses only the Python standard library.

From the repository root, run:

```sh
python3 -m unittest discover -s course-labs/r42-t003 -p "test_*.py"
```
