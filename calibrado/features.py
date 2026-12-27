"""Features known before kickoff: form, goal difference and rest days.

Each feature for a match uses only that team's played matches from before it. The match's own
result is never used, and an unplayed match counts as missing, never as a zero.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

WINDOW = 5  # how many earlier played matches form and goal difference average over
FEATURE_COLUMNS = ["home_form", "away_form", "home_gd5", "away_gd5", "home_rest", "away_rest"]


def team_history(matches: pd.DataFrame) -> pd.DataFrame:
    """One row per team per match, in date order: that team's points and goal difference.

    Unplayed matches get missing points and goal difference, not zero.
    """
    matches = matches.reset_index(drop=True)
    played = matches["result"].notna().to_numpy()
    result = matches["result"].fillna("").to_numpy(dtype=str)

    home_points = np.where(result == "H", 3.0, np.where(result == "D", 1.0, np.where(result == "A", 0.0, np.nan)))
    away_points = np.where(result == "A", 3.0, np.where(result == "D", 1.0, np.where(result == "H", 0.0, np.nan)))
    goal_diff = (matches["home_goals"] - matches["away_goals"]).to_numpy(dtype=float)
    played_diff = np.where(played, goal_diff, np.nan)

    base = pd.DataFrame({"match_id": matches.index, "date": matches["date"].to_numpy()})
    home = base.assign(
        team=matches["home_team"].to_numpy(), side="home", points=home_points, goal_diff=played_diff
    )
    away = base.assign(
        team=matches["away_team"].to_numpy(), side="away", points=away_points, goal_diff=-played_diff
    )
    history = pd.concat([home, away], ignore_index=True)
    return history.sort_values(["team", "date", "match_id"], kind="stable").reset_index(drop=True)


def _window_features(team_rows: pd.DataFrame) -> pd.DataFrame:
    """Form, goal difference and rest for each row of one team, from earlier played rows only."""
    points = team_rows["points"].to_numpy(dtype=float)
    goal_diff = team_rows["goal_diff"].to_numpy(dtype=float)
    dates = team_rows["date"].to_numpy()
    played = ~np.isnan(points)

    form = np.full(len(team_rows), np.nan)
    gd = np.full(len(team_rows), np.nan)
    rest = np.full(len(team_rows), np.nan)
    for i in range(len(team_rows)):
        earlier = np.flatnonzero(played[:i])  # positions before row i that were played
        if earlier.size == 0:
            continue  # first match in the data: no history, so missing
        recent = earlier[-WINDOW:]
        form[i] = points[recent].mean()
        gd[i] = goal_diff[recent].mean()
        rest[i] = (dates[i] - dates[earlier[-1]]) / np.timedelta64(1, "D")

    return pd.DataFrame({"form": form, "gd5": gd, "rest": rest}, index=team_rows.index)


def add_features(matches: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of matches with form, goal difference and rest days for each side."""
    matches = matches.reset_index(drop=True)
    history = team_history(matches)
    per_row = pd.concat([_window_features(rows) for _, rows in history.groupby("team")])
    history = history.join(per_row)

    out = matches.copy()
    for side in ("home", "away"):
        side_rows = history.loc[history["side"] == side].set_index("match_id")
        out[f"{side}_form"] = side_rows["form"].reindex(out.index).to_numpy()
        out[f"{side}_gd5"] = side_rows["gd5"].reindex(out.index).to_numpy()
        out[f"{side}_rest"] = side_rows["rest"].reindex(out.index).to_numpy()
    return out
