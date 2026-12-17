"""Training diagnostics (monograph): hand-computed confusion matrix and the E5 loss check."""

from __future__ import annotations

import numpy as np
import pytest

from tcc_rca.evaluation.lstm_diagnostics import check_against_e5, confusion


def test_confusion_hand_computed() -> None:
    y = np.array([1, 1, 0, 0, 0, 0, 1, 0], dtype=np.int64)
    a = np.array([1, 0, 1, 0, 0, 0, 0, 0], dtype=bool)
    c = confusion(y, a)
    assert (c["tp"], c["fn"], c["fp"], c["tn"]) == (1, 2, 1, 4)
    assert c["accuracy"] == pytest.approx(5 / 8)
    assert c["precision"] == pytest.approx(1 / 2)
    assert c["recall"] == pytest.approx(1 / 3)
    assert c["specificity"] == pytest.approx(4 / 5)
    assert c["accuracy_always_normal"] == pytest.approx(5 / 8)


def _curve(losses: list[float], best: int) -> dict[str, object]:
    return {
        "fold": 0,
        "seed": 0,
        "model": "lstm_forecast",
        "best_epoch": best,
        "epochs": [{"train_loss": x, "val_loss": x + 1} for x in losses],
    }


def test_retrained_curves_must_equal_the_e5_histories() -> None:
    e5 = [{"fold": 0, "seed": 0, "model": "lstm_forecast", "best_epoch": 1,
           "train_loss": [3.0, 2.0], "val_loss": [4.0, 3.0]}]  # fmt: skip
    assert check_against_e5([_curve([3.0, 2.0], 1)], e5) == 0.0
    with pytest.raises(ValueError, match="differs from E5"):
        check_against_e5([_curve([3.0, 2.1], 1)], e5)
    with pytest.raises(ValueError, match="epochs differ"):
        check_against_e5([_curve([3.0, 2.0, 1.0], 2)], e5)
