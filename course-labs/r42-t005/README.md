# R42-T005: Explicit fixed-rate audio preprocessing

This offline CPU component uses six **synthetic one-channel waveforms** of
eight samples each: three all-zero arrays labelled `0` and three
`[-1, 1, -1, 1, -1, 1, -1, 1]` arrays labelled `1`. Each record has a
unique ID, a group ID and an explicit sample rate of 8000 Hz. Samples use
channels-first `[channel][time]` layout, shape `[1, 8]`; transforms preserve
both axes and return Python floats.

The max-absolute scale is fit using exactly the manifest's training IDs.
`transform(record)` has no fit or split argument and never changes fitted
state. The component rejects a sample-rate mismatch, a wrong or ragged shape,
non-finite samples, incomplete training data and deliberate train/test
contamination. The manifest keeps each group in one split.

This is pipeline verification only. The fixture is not UrbanSound8K audio and
does not support real-world performance claims. No real audio is used; only
the Python standard library is required.

Run from the repository root:

```sh
python3 -m unittest discover -s course-labs/r42-t005 -p "test_*.py"
```
