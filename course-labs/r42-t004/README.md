# R42-T004: Explicit metric checks for synthetic image labels

This small offline CPU check defines binary classification and regression
metrics on synthetic examples. The image fixture contains six **synthetic**
4×4 grayscale records: three all-zero images labelled 0 and three white
diagonals (255) labelled 1. Each has a unique `record_id` and a `group_id`.
This is pipeline verification only, not the Horses vs Humans dataset and not
evidence of real-world performance.

For classification, label 1 is the positive class. Binary precision, recall
and F1 are calculated for label 1. Macro precision, recall and F1 are the
unweighted arithmetic mean of the per-class values for labels 0 and 1.
Accuracy is correct predictions divided by all predictions. Every
zero-denominator precision, recall or F1 term is defined as 0.0. For
`truth=[1,1,0,0]` and `prediction=[1,0,1,0]`, the binary precision and
recall are both 0.5, macro precision/recall/F1 are all 0.5, and accuracy is
0.5.

For regression, mean absolute error is the arithmetic mean of the absolute
residuals. For `truth=[1,2,3]` and `prediction=[1,3,2]`, MAE is 2/3.

The fixture uses an explicit group-isolated split: group-a is train, group-c
is validation and group-b is test. These records verify input and metric
behavior only; no model is trained and no real dataset is used.

Tested with Python 3.13.18; the implementation uses only the Python standard
library.

From the repository root, run:

```sh
python3 -m unittest discover -s course-labs/r42-t004 -p "test_*.py"
```
