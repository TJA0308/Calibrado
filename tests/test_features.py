"""Tests for calibrado/features.py. The leakage test is the one PLAN.md section 4 requires."""

import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest

from calibrado import features


def _matches(match1=("D", 1.0, 1.0)):
    """Four matches in date order. Match 3 is unplayed. match1 sets match 1's result and goals."""
    return pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-08-01", "2020-08-08", "2020-08-15", "2020-08-22"]),
            "home_team": ["Alpha", "Beta", "Alpha", "Beta"],
            "away_team": ["Beta", "Gamma", "Gamma", "Alpha"],
            "result": [ "H", match1[0], "A", None],
            "home_goals": [2.0, match1[1], 0.0, np.nan],
            "away_goals": [0.0, match1[2], 1.0, np.nan],
        }
    )


def test_changing_a_score_leaves_that_matches_features_unchanged():
    before = features.add_features(_matches(match1=("D", 1.0, 1.0)))
    after = features.add_features(_matches(match1=("A", 0.0, 2.0)))  # match 1's result and score change

    # Match 1's own features must not depend on its own result.
    pdt.assert_series_equal(after.loc[1, features.FEATURE_COLUMNS], before.loc[1, features.FEATURE_COLUMNS])

    # Sanity check, so the test cannot pass by accident: the change must reach later matches.
    # Gamma's form in match 2 comes from match 1, so it must move.
    assert after.loc[2, "away_form"] != before.loc[2, "away_form"]


def test_unplayed_match_has_missing_points_and_goal_difference():
    history = features.team_history(_matches())
    unplayed = history[history["match_id"] == 3]
    assert unplayed["points"].isna().all()
    assert unplayed["goal_diff"].isna().all()


def test_form_goal_difference_and_rest_use_only_earlier_matches():
    out = features.add_features(_matches())
    # Beta before match 3: lost 0-2 (0 points, -2 goal difference), drew 1-1 (1 point, 0).
    assert out.loc[3, "home_form"] == pytest.approx(0.5)
    assert out.loc[3, "home_gd5"] == pytest.approx(-1.0)
    assert out.loc[3, "home_rest"] == pytest.approx(14)  # 8 Aug to 22 Aug
    # Alpha before match 3: won 2-0 (3 points, +2), lost 0-1 (0 points, -1).
    assert out.loc[3, "away_form"] == pytest.approx(1.5)
    assert out.loc[3, "away_gd5"] == pytest.approx(0.5)
    assert out.loc[3, "away_rest"] == pytest.approx(7)  # 15 Aug to 22 Aug
