"""Tests for calibrado/model.py: probabilities are valid and ordered A, D, H."""

import numpy as np
import pandas as pd
import pytest

from calibrado import model


def _synthetic_table(n=300, seed=0):
    """Random inputs with a labelled outcome that depends on elo_diff, so the model has something to learn."""
    rng = np.random.default_rng(seed)
    elo_diff = rng.normal(0, 100, n)
    table = pd.DataFrame(
        {
            "elo_diff": elo_diff,
            "form_diff": rng.normal(0, 1, n),
            "gd_diff": rng.normal(0, 1, n),
            "rest_diff": rng.normal(0, 3, n),
        }
    )
    score = elo_diff + rng.normal(0, 80, n)
    table["result"] = np.where(score > 30, "H", np.where(score < -30, "A", "D"))
    return table


def test_probabilities_sum_to_one_and_follow_the_outcome_order():
    table = _synthetic_table()
    fitted = model.fit(table)
    proba = model.predict_proba(fitted, table)

    assert list(proba.columns) == ["p_A", "p_D", "p_H"]
    assert list(fitted.classes_) == model.OUTCOMES
    np.testing.assert_allclose(proba.sum(axis=1).to_numpy(), 1.0, atol=1e-9)


def test_probabilities_are_between_zero_and_one():
    table = _synthetic_table()
    proba = model.predict_proba(model.fit(table), table)
    assert ((proba >= 0) & (proba <= 1)).all().all()
