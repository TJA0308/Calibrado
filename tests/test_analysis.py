import numpy as np
import pandas as pd
import pytest

from calibrado import analysis, elo, record


def test_bootstrap_interval_is_zero_when_model_equals_market():
    rows = pd.DataFrame({"result": ["H", "D", "A"]})
    for name in ("model", "market"):
        rows[f"{name}_A"], rows[f"{name}_D"], rows[f"{name}_H"] = 0.2, 0.3, 0.5
    assert analysis.bootstrap_gap(rows, samples=200) == (0.0, 0.0, 0.0)


def test_initial_ratings_apply_and_missing_result_changes_nothing():
    df = pd.DataFrame(
        {"home_team": ["Alpha", "Alpha"], "away_team": ["Beta", "Beta"], "result": [None, "H"]}
    )
    out = elo.add_elo(df, initial={"Beta": 1400})
    assert out["away_elo_pre"].tolist() == [1400, 1400]
    assert out["home_elo_pre"].tolist() == [1500, 1500]


def test_record_scores_only_played_matches():
    predictions = pd.DataFrame(
        {"date": ["2027-01-02", "2027-01-09"], "league": ["E0", "E0"], "home_team": ["Alpha", "Alpha"],
         "away_team": ["Beta", "Beta"], "p_home": [0.5, 0.5], "p_draw": [0.3, 0.3], "p_away": [0.2, 0.2]}
    )
    matches = pd.DataFrame(
        {"date": [pd.Timestamp("2027-01-02")], "league": ["E0"], "home_team": ["Alpha"], "away_team": ["Beta"],
         "result": ["D"], "close_away": [4.0], "close_draw": [4.0], "close_home": [2.0]}
    )
    out = record.score_record(predictions, matches)
    assert out.loc[0, "model_loss"] == pytest.approx(-np.log(0.3))
    assert out.loc[0, "market_loss"] == pytest.approx(-np.log(0.25))
    assert np.isnan(out.loc[1, "model_loss"])
