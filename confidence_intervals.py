import math
from typing import Sequence, Tuple


def _percentile(data: Sequence[float], percent: float) -> float:
    if not data:
        raise ValueError("data must not be empty")
    data_sorted = sorted(data)
    k = (len(data_sorted) - 1) * percent / 100
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return data_sorted[int(k)]
    d0 = data_sorted[f] * (c - k)
    d1 = data_sorted[c] * (k - f)
    return d0 + d1


def compute_confidence_intervals(y_true: Sequence[float],
                                 y_pred: Sequence[float],
                                 alpha: float = 0.05) -> Tuple[float, float]:
    """Compute confidence interval bounds for prediction errors."""
    errors = [pred - true for true, pred in zip(y_true, y_pred)]
    lower_bound = _percentile(errors, 100 * alpha / 2)
    upper_bound = _percentile(errors, 100 * (1 - alpha / 2))
    return lower_bound, upper_bound
