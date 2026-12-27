import numpy as np
import pandas as pd
import pytest

from calibrado import benchmark


def test_market_probabilities_remove_the_margin():
    proba = benchmark.market_probabilities(np.array([[4.0, 4.0, 1.6]]))  # 1/odds sums to 1.125
    assert proba.sum() == pytest.approx(1.0)
    assert proba[0] == pytest.approx([0.25 / 1.125, 0.25 / 1.125, 0.625 / 1.125])


def test_summary_scores_each_method_on_the_same_matches():
    rows = pd.DataFrame({"league": ["E0", "SP1"], "result": ["H", "A"]})
    for name in ("model", "market", "rates"):
        rows[f"{name}_A"], rows[f"{name}_D"], rows[f"{name}_H"] = 0.2, 0.3, 0.5
    out = benchmark.summarize(rows).set_index(["league", "method"])
    assert out.loc[("both", "model"), "matches"] == 2
    assert out.loc[("both", "model"), "log_loss"] == pytest.approx(-(np.log(0.5) + np.log(0.2)) / 2)
    assert out.loc[("both", "always_home"), "accuracy"] == pytest.approx(0.5)
