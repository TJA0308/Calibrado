"""Tests for calibrado/elo.py: the four checks from PLAN.md section 3.

They fail with NotImplementedError until the Elo functions are written.
"""

import pandas as pd
import pytest

from calibrado import elo

K = 20
HOME_ADV = 60


def test_expected_score_for_1500_vs_1600():
    # Home 1500, away 1600, home advantage 60: the expected home score is about 0.443.
    assert elo.expected_home_score(1500, 1600, HOME_ADV) == pytest.approx(0.443, abs=0.001)


def test_home_win_moves_ratings_to_about_1511_and_1589():
    home, away = elo.updated_ratings(1500, 1600, home_score=1, k=K, home_adv=HOME_ADV)
    assert home == pytest.approx(1511.1, abs=0.1)
    assert away == pytest.approx(1588.9, abs=0.1)


@pytest.mark.parametrize("home_score", [1, 0.5, 0])
def test_total_rating_points_stay_the_same(home_score):
    home, away = elo.updated_ratings(1500, 1600, home_score=home_score, k=K, home_adv=HOME_ADV)
    assert home + away == pytest.approx(1500 + 1600)


def _matches(results):
    """Three matches in date order. Only the result column changes between the two runs below."""
    return pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-08-01", "2020-08-08", "2020-08-15"]),
            "home_team": ["Alpha", "Beta", "Alpha"],
            "away_team": ["Beta", "Gamma", "Gamma"],
            "result": results,
        }
    )


def test_a_match_result_does_not_change_its_own_recorded_difference():
    before = elo.add_elo(_matches(["H", "D", "A"]))
    after = elo.add_elo(_matches(["H", "A", "A"]))  # only match 2's result changes

    # Match 2's own recorded difference must not depend on its own result.
    assert after.loc[1, "elo_diff"] == before.loc[1, "elo_diff"]
    assert after.loc[1, "home_elo_pre"] == before.loc[1, "home_elo_pre"]
    assert after.loc[1, "away_elo_pre"] == before.loc[1, "away_elo_pre"]

    # Sanity check, so the test cannot pass by accident: the change must reach later matches.
    assert after.loc[2, "elo_diff"] != before.loc[2, "elo_diff"]
