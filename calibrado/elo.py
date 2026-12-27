"""Elo ratings.

Each team starts at `start`. A rating changes after every match, so the rating recorded for a
match must be the one from before kickoff. Recording it after the update is leakage.
"""

from __future__ import annotations

import pandas as pd

SCORE_FOR_RESULT = {"H": 1.0, "D": 0.5, "A": 0.0}


def expected_home_score(home_rating: float, away_rating: float, home_adv: float) -> float:
    """Expected score for the home side, between 0 and 1. Home advantage is added to the home side."""
    return 1 / (1 + 10 ** ((away_rating - home_rating - home_adv) / 400))


def updated_ratings(
    home_rating: float, away_rating: float, home_score: float, k: float, home_adv: float
) -> tuple[float, float]:
    """Both ratings after one match. home_score is 1 for a home win, 0.5 for a draw, 0 for a loss."""
    expected = expected_home_score(home_rating, away_rating, home_adv)
    change = k * (home_score - expected)
    return home_rating + change, away_rating - change


def add_elo(
    df: pd.DataFrame,
    k: float = 20,
    home_adv: float = 60,
    start: float = 1500,
    initial: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Return a copy of df with the pre-match Elo ratings for each match.

    df must be in date order, with columns home_team, away_team and result ("H", "D", "A", or missing).
    New columns: home_elo_pre and away_elo_pre (ratings before kickoff), and elo_diff, which is
    home minus away with no home advantage in it. `initial` gives named teams their own starting
    rating in place of `start`.
    """
    ratings: dict[str, float] = dict(initial or {})
    home_pre: list[float] = []
    away_pre: list[float] = []

    for row in df.itertuples(index=False):
        home = ratings.get(row.home_team, start)
        away = ratings.get(row.away_team, start)
        home_pre.append(home)  # recorded before any update for this match
        away_pre.append(away)

        if pd.isna(row.result):
            continue  # no result yet: keep the ratings as they are

        score = SCORE_FOR_RESULT[row.result]
        ratings[row.home_team], ratings[row.away_team] = updated_ratings(home, away, score, k, home_adv)

    out = df.copy()
    out["home_elo_pre"] = home_pre
    out["away_elo_pre"] = away_pre
    out["elo_diff"] = out["home_elo_pre"] - out["away_elo_pre"]
    return out
