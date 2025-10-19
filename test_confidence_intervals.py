import sys
from pathlib import Path

import pytest

# Ensure the project root is on the PYTHONPATH so we can import the module
sys.path.append(str(Path(__file__).resolve().parent.parent))

from confidence_intervals import compute_confidence_intervals


def test_compute_confidence_intervals():
    y_true = [1, 2, 3, 4, 5]
    y_pred = [0, 2, 4, 6, 8]

    lower, upper = compute_confidence_intervals(y_true, y_pred)

    assert lower == pytest.approx(-0.9)
    assert upper == pytest.approx(2.9)
