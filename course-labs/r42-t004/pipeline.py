"""Explicit image-classification and regression metrics for a tiny smoke fixture."""

import math
from collections.abc import Sequence


LABELS = (0, 1)
ZERO_DIVISION = 0.0


def _validated_pair(y_true, y_pred, name):
    for values, side in ((y_true, "truth"), (y_pred, "prediction")):
        if not isinstance(values, Sequence) or isinstance(values, (str, bytes)) or not values:
            raise ValueError(f"{name} {side} must be a non-empty sequence")
    if len(y_true) != len(y_pred):
        raise ValueError(f"{name} truth and prediction must have equal lengths")
    return y_true, y_pred


def _ratio(numerator, denominator):
    """Return zero when a metric's denominator is zero."""
    return numerator / denominator if denominator else ZERO_DIVISION


def _class_metrics(y_true, y_pred, label):
    tp = sum(actual == label and predicted == label for actual, predicted in zip(y_true, y_pred))
    fp = sum(actual != label and predicted == label for actual, predicted in zip(y_true, y_pred))
    fn = sum(actual == label and predicted != label for actual, predicted in zip(y_true, y_pred))
    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, tp + fn)
    f1 = _ratio(2 * precision * recall, precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1}


def classification_metrics(y_true, y_pred, positive_label=1):
    """Return positive-class (binary) and fixed-label macro metrics.

    Macro metrics average the per-class values for labels 0 and 1 equally.
    Any zero denominator yields 0.0. Accuracy is total correct / sample count.
    """
    _validated_pair(y_true, y_pred, "classification")
    if isinstance(positive_label, bool) or not isinstance(positive_label, int) or positive_label not in LABELS:
        raise ValueError("positive_label must be 0 or 1")
    for side, values in (("truth", y_true), ("prediction", y_pred)):
        if any(isinstance(value, bool) or not isinstance(value, int) or value not in LABELS for value in values):
            raise ValueError(f"classification {side} labels must be integers 0 or 1")

    binary = _class_metrics(y_true, y_pred, positive_label)
    per_class = [_class_metrics(y_true, y_pred, label) for label in LABELS]
    macro = {
        metric: sum(row[metric] for row in per_class) / len(LABELS)
        for metric in ("precision", "recall", "f1")
    }
    tp = sum(actual == positive_label and predicted == positive_label for actual, predicted in zip(y_true, y_pred))
    fp = sum(actual != positive_label and predicted == positive_label for actual, predicted in zip(y_true, y_pred))
    fn = sum(actual == positive_label and predicted != positive_label for actual, predicted in zip(y_true, y_pred))
    tn = len(y_true) - tp - fp - fn
    return {
        "positive_label": positive_label,
        "binary": binary,
        "macro": macro,
        "accuracy": sum(actual == predicted for actual, predicted in zip(y_true, y_pred)) / len(y_true),
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "zero_division": ZERO_DIVISION,
    }


def mean_absolute_error(y_true, y_pred):
    """Return the arithmetic mean of absolute errors; reject invalid vectors."""
    _validated_pair(y_true, y_pred, "regression")
    for side, values in (("truth", y_true), ("prediction", y_pred)):
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) for value in values):
            raise ValueError(f"regression {side} values must be finite numbers")
    return sum(abs(actual - predicted) for actual, predicted in zip(y_true, y_pred)) / len(y_true)
