"""Fixed-rate, fixed-shape audio preprocessing for a synthetic fixture."""
import math

SAMPLE_RATE = 8000
EXPECTED_SHAPE = (1, 8)  # channels-first [channel, time]


def validate(record, sample_rate, expected_shape):
    if record.get("sample_rate") != sample_rate:
        raise ValueError(f"sample_rate must be {sample_rate} Hz")
    samples = record.get("samples")
    if not isinstance(samples, list) or not samples or any(not isinstance(c, list) or not c for c in samples):
        raise ValueError("samples must be a non-empty channels-first matrix")
    shape = (len(samples), len(samples[0]))
    if any(len(channel) != shape[1] for channel in samples):
        raise ValueError("all channels must have the same time length")
    if shape != expected_shape:
        raise ValueError(f"samples shape must be {expected_shape}, got {shape}")
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x)
           for channel in samples for x in channel):
        raise ValueError("samples must contain finite numeric values")
    return samples


class TrainOnlyMaxAbsNormalizer:
    """Fit scaling from declared training IDs; transform never changes fitted state."""
    def __init__(self, training_record_ids, sample_rate=SAMPLE_RATE, expected_shape=EXPECTED_SHAPE):
        self.training_record_ids = frozenset(training_record_ids)
        self.sample_rate, self.expected_shape = sample_rate, expected_shape
        if not self.training_record_ids:
            raise ValueError("training_record_ids must not be empty")
        self.scale = None

    def fit(self, records):
        records = list(records)
        ids = [r.get("record_id") for r in records]
        if len(ids) != len(set(ids)):
            raise ValueError("fit records must have distinct record_id values")
        if set(ids) != self.training_record_ids:
            raise ValueError("fit records must exactly match the declared training IDs")
        values = []
        for record in records:
            values.extend(abs(x) for channel in validate(record, self.sample_rate, self.expected_shape) for x in channel)
        scale = max(values)
        self.scale = scale if scale > 0 else 1.0
        return self

    def transform(self, record):
        if self.scale is None:
            raise RuntimeError("fit must be called with the declared training records first")
        return [[float(x) / self.scale for x in channel]
                for channel in validate(record, self.sample_rate, self.expected_shape)]
