# R42-T006: Bounded CPU smoke run on synthetic images

This offline example implements a tiny two-parameter logistic baseline using only the Python standard library. It is initialized with seed 42 and makes exactly four training updates in one epoch (four train records), below the assignment limit of 20 updates. It records finite training loss and produces one binary prediction per image.

The fixture has six **synthetic** 4×4 grayscale images: three all-zero images with label 0, and three white-diagonal images (pixel value 255) with label 1. Each record has a unique ID and group ID. The split manifest assigns four records to training, one to validation and one to testing, with no groups shared across splits.

The baseline is deliberately a simple smoke model. Its outputs only verify the pipeline interface and deterministic execution. They are not useful accuracy estimates, not a crack detector, and not results on the Concrete Crack Images dataset. No real images, network access, GPU, or credentials are used.

Run from the repository root:

```sh
python3 -m unittest discover -s course-labs/r42-t006 -p "test_*.py"
```

The tests cover fixture contents, split coverage and isolation, finite loss and predictions, held-out output shape and expected labels, malformed shape/schema/label failures, split leakage, and the one-epoch limit. `negative_control.py` intentionally uses an incorrect expected test label and must fail with a non-zero exit status.
