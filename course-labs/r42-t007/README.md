# R42-T007: Reproducible configuration for synthetic images

This offline, standard-library-only example defines a JSON configuration for the six-record, synthetic 4×4 grayscale fixture. The config records schema version 1, seed 42, canonical row-major feature names, explicit train/validation/test IDs, and the fixed settings for a deterministic nonzero-intensity baseline.

The seeded split builder works at group level and keeps each record group in one split. Loading the saved JSON checks its schema, rejects unknown fields and incompatible algorithm settings, and verifies that its split IDs agree with the seed. The baseline returns one class label for each 4×4 record. It is included only to demonstrate reproducibility; the values are not a trained medical model.

The fixture contains three all-zero images labelled 0 and three white-diagonal images (pixel value 255) labelled 1. It is synthetic pipeline-verification data, not a Lung CT (COVID) dataset, and does not support medical or real-world performance claims.

Run from the repository root:

```sh
python3 -m unittest discover -s course-labs/r42-t007 -p "test_*.py"
```

The tests check config serialization and reload, repeatable splits and predictions, feature order, group separation, unknown/contradictory settings, invalid labels, and incompatible shape. `negative_control.py` uses a deliberately incorrect expected test label and must exit non-zero.
