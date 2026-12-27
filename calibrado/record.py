"""Data behind the app: current ratings, and saved predictions against what happened."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from calibrado import benchmark, data, elo, model

KEYS = ["date", "league", "home_team", "away_team"]


def current_ratings(matches: pd.DataFrame, season: str) -> pd.DataFrame:
    """Each team's Elo after its latest completed match, for the teams playing in `season`."""
    played = matches[matches["result"].notna()]
    rated = elo.add_elo(played, k=model.ELO_K, home_adv=model.ELO_HOME_ADV)
    latest: dict[str, float] = {}
    for row in rated.itertuples(index=False):
        latest[row.home_team], latest[row.away_team] = elo.updated_ratings(
            row.home_elo_pre, row.away_elo_pre, elo.SCORE_FOR_RESULT[row.result],
            model.ELO_K, model.ELO_HOME_ADV,
        )
    this_season = played[played["season"] == data.season_label(season)]
    teams = pd.concat(
        [this_season[["league", side]].rename(columns={side: "team"}) for side in ("home_team", "away_team")]
    ).drop_duplicates()
    teams["rating"] = teams["team"].map(latest)
    return teams.sort_values(["league", "rating"], ascending=[True, False], ignore_index=True)


def load_predictions(directory: Path = model.PREDICTIONS_DIR) -> pd.DataFrame:
    """All committed round files. Read only: nothing here writes to predictions/."""
    files = sorted(directory.glob("*.csv"))
    if not files:
        return pd.DataFrame(columns=KEYS + ["p_home", "p_draw", "p_away", "model_version", "written_at_utc"])
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def score_record(predictions: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    """Add the result and log losses to each prediction. Matches not yet played stay empty."""
    known = matches.assign(date=matches["date"].dt.strftime("%Y-%m-%d"))
    known = known[KEYS + ["result"] + benchmark.CLOSING].astype({k: "object" for k in KEYS[1:]})
    out = predictions.merge(known, on=KEYS, how="left")

    out["model_loss"] = np.nan
    out["market_loss"] = np.nan
    column = {"H": "p_home", "D": "p_draw", "A": "p_away"}
    for i, row in out.iterrows():
        if pd.isna(row["result"]):
            continue
        out.loc[i, "model_loss"] = -np.log(row[column[row["result"]]])
        odds = row[benchmark.CLOSING].to_numpy(dtype=float)
        if not np.isnan(odds).any():
            proba = benchmark.market_probabilities(odds[None, :])[0]
            out.loc[i, "market_loss"] = -np.log(proba[model.OUTCOMES.index(row["result"])])
    return out.drop(columns=benchmark.CLOSING)
