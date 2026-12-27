"""Train, predict and evaluate the match model.

Model: multinomial logistic regression with scaling, one model for both leagues.
Inputs are known before kickoff: Elo difference, form difference, goal-difference difference and
rest difference. Betting odds are never inputs (rule 9); they are only the benchmark in Phase 5.

Output: probabilities for away win, draw and home win, in the order of model.classes_ (A, D, H).

Two commands:
  python -m calibrado.model                           validation grid on 2024/25 (chooses Elo settings)
  python -m calibrado.model --fixtures fixtures.csv   live: refit on completed matches, write predictions/

Settings (Elo K and home advantage) were chosen on the 2024/25 validation season only.
Live predictions refit on every completed match, including 2025/26, as agreed in the plan.
"""

from __future__ import annotations

import argparse
import warnings
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from calibrado import data, elo, features

REST_CAP = 14  # days. Longer gaps are the calendar (summer break, return after absence), not fatigue.
MODEL_INPUTS = ["elo_diff", "form_diff", "gd_diff", "rest_diff"]
OUTCOMES = ["A", "D", "H"]  # the order of model.classes_

TRAIN_SEASONS = [data.season_label(s) for s in data.SEASONS[:8]]  # 2016/17 to 2023/24
VALID_SEASONS = [data.season_label(s) for s in data.SEASONS[8:9]]  # 2024/25

K_GRID = [10, 15, 20, 25, 30, 40, 50, 60, 80]  # widened: the first grid's best (40) was at its edge
HOME_ADV_GRID = [0, 30, 60, 90]

# Frozen from the 2024/25 validation grid (run `python -m calibrado.model`): lowest log loss.
ELO_K = 40
ELO_HOME_ADV = 0

MODEL_VERSION = "v1"
ROOT = Path(__file__).resolve().parent.parent
PREDICTIONS_DIR = ROOT / "predictions"
FIXTURE_COLUMNS = ["date", "league", "home_team", "away_team"]


def build_inputs(matches: pd.DataFrame, k: float, home_adv: float) -> pd.DataFrame:
    """One row per match with the model inputs. matches must already have features (features.add_features)."""
    rated = elo.add_elo(matches, k=k, home_adv=home_adv)
    return pd.DataFrame(
        {
            "season": rated["season"],
            "result": rated["result"].astype("object"),
            "elo_diff": rated["elo_diff"],
            "form_diff": rated["home_form"] - rated["away_form"],
            "gd_diff": rated["home_gd5"] - rated["away_gd5"],
            "rest_diff": rated["home_rest"].clip(upper=REST_CAP) - rated["away_rest"].clip(upper=REST_CAP),
        },
        index=rated.index,
    )


def make_model() -> Pipeline:
    """Scale the inputs, then fit multinomial logistic regression. The scaler learns only from the data it is fitted on."""
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


def fit(train: pd.DataFrame) -> Pipeline:
    model = make_model()
    model.fit(train[MODEL_INPUTS], train["result"])
    return model


def predict_proba(model: Pipeline, table: pd.DataFrame) -> pd.DataFrame:
    """Probabilities with columns p_A, p_D, p_H, in the order of model.classes_."""
    proba = model.predict_proba(table[MODEL_INPUTS])
    return pd.DataFrame(proba, columns=[f"p_{c}" for c in model.classes_], index=table.index)


def baseline_proba(train: pd.DataFrame, rows: pd.DataFrame) -> np.ndarray:
    """Predict the training A, D, H rates for every match. The simplest benchmark."""
    shares = train["result"].value_counts(normalize=True).reindex(OUTCOMES).to_numpy()
    return np.tile(shares, (len(rows), 1))


def evaluate(matches: pd.DataFrame, k: float, home_adv: float) -> dict:
    """Train on TRAIN_SEASONS, score on VALID_SEASONS. Returns log loss and accuracy for model and baseline."""
    table = build_inputs(matches, k, home_adv)
    played = table.dropna(subset=["result"] + MODEL_INPUTS)
    train = played[played["season"].isin(TRAIN_SEASONS)]
    valid = played[played["season"].isin(VALID_SEASONS)]

    model = fit(train)
    proba = predict_proba(model, valid).to_numpy()
    actual = valid["result"].to_numpy()
    return {
        "k": k,
        "home_adv": home_adv,
        "log_loss": log_loss(actual, proba, labels=OUTCOMES),
        "accuracy": accuracy_score(actual, model.predict(valid[MODEL_INPUTS])),
        "baseline_log_loss": log_loss(actual, baseline_proba(train, valid), labels=OUTCOMES),
        "train_rows": len(train),
        "valid_rows": len(valid),
        "dropped_rows": len(table) - len(played),
    }


# ---- Live predictions (Phase 4b) ----------------------------------------------------------------

def read_fixtures(path: Path) -> pd.DataFrame:
    """Read fixtures.csv. Dates must be ISO (2026-12-28), so day and month cannot be swapped."""
    raw = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    missing = [c for c in FIXTURE_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"{path.name} is missing columns: {missing}")
    raw = raw[FIXTURE_COLUMNS].apply(lambda s: s.str.strip())

    blank = (raw == "").any(axis=1)
    if blank.any():
        raise ValueError(f"Fixtures with blank cells:\n{raw[blank].to_string()}")
    dates = pd.to_datetime(raw["date"], format="%Y-%m-%d", errors="coerce")
    if dates.isna().any():
        raise ValueError(f"Dates must look like 2026-12-28. Bad rows:\n{raw[dates.isna()].to_string()}")
    unknown = sorted(set(raw["league"]) - set(data.LEAGUES))
    if unknown:
        raise ValueError(f"Unknown league codes {unknown}; use E0 or SP1")

    return pd.DataFrame(
        {
            "date": dates,
            "league": raw["league"],
            "home_team": raw["home_team"],
            "away_team": raw["away_team"],
            "is_fixture": True,
        }
    )


def predict_fixtures(fixtures: pd.DataFrame) -> pd.DataFrame:
    """Refit on every completed match, then predict each fixture from matches played before it."""
    completed = data.load_matches(seasons=data.SEASONS)  # every completed match, including 2025/26
    latest = completed.loc[completed["result"].notna(), "date"].max()

    too_early = fixtures[fixtures["date"] < latest]
    if len(too_early):
        raise ValueError(
            f"Fixtures dated before the latest completed match ({latest.date()}) are not upcoming:\n"
            f"{too_early[FIXTURE_COLUMNS].to_string()}"
        )
    already = completed.merge(fixtures, on=FIXTURE_COLUMNS)
    if len(already):
        raise ValueError(f"These fixtures are already in the completed data:\n{already[FIXTURE_COLUMNS].to_string()}")

    combined = pd.concat(
        [completed.assign(is_fixture=False), fixtures.assign(is_fixture=True)],
        ignore_index=True,
    ).sort_values("date", kind="mergesort", ignore_index=True)
    table = features.add_features(combined)  # features use played matches only
    inputs = build_inputs(table, ELO_K, ELO_HOME_ADV)
    is_fixture = table["is_fixture"].to_numpy(dtype=bool)

    history = inputs.loc[~is_fixture].dropna(subset=["result"] + MODEL_INPUTS)
    model = fit(history)

    upcoming = table.loc[is_fixture]
    missing = inputs.loc[is_fixture, MODEL_INPUTS].isna().any(axis=1)
    if missing.any():
        teams = set()
        for _, row in upcoming.loc[missing].iterrows():
            if pd.isna(row["home_form"]) or pd.isna(row["home_rest"]):
                teams.add(row["home_team"])
            if pd.isna(row["away_form"]) or pd.isna(row["away_rest"]):
                teams.add(row["away_team"])
        raise ValueError(
            "No earlier matches in the data for: " + ", ".join(sorted(teams))
            + ". Check the spelling against the data, or decide how to handle a new team."
        )

    probs = predict_proba(model, inputs.loc[is_fixture])
    return pd.DataFrame(
        {
            "date": upcoming["date"].dt.strftime("%Y-%m-%d").to_numpy(),
            "league": upcoming["league"].astype(str).to_numpy(),
            "home_team": upcoming["home_team"].astype(str).to_numpy(),
            "away_team": upcoming["away_team"].astype(str).to_numpy(),
            "p_home": probs["p_H"].to_numpy(),
            "p_draw": probs["p_D"].to_numpy(),
            "p_away": probs["p_A"].to_numpy(),
        }
    )


def write_round(predictions: pd.DataFrame, directory: Path = PREDICTIONS_DIR, written_at: datetime | None = None) -> Path:
    """Write one round to predictions/. Append only: an existing round file is never overwritten."""
    sums = predictions[["p_home", "p_draw", "p_away"]].sum(axis=1)
    if not np.allclose(sums, 1.0, atol=1e-6):
        raise ValueError("Each row's probabilities must add to 1")

    path = directory / f"{predictions['date'].min()}.csv"
    if path.exists():
        raise FileExistsError(f"{path.name} already exists. Predictions are append only; start a new round file.")
    stamp = (written_at or datetime.now(timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ")
    directory.mkdir(parents=True, exist_ok=True)
    predictions.assign(model_version=MODEL_VERSION, written_at_utc=stamp).to_csv(
        path, index=False, float_format="%.6f"
    )
    return path


def live(path: Path) -> None:
    fixtures = read_fixtures(path)
    today = pd.Timestamp(date.today())
    past = fixtures[fixtures["date"] < today]
    if len(past):
        raise ValueError(
            f"These fixtures are before today ({today.date()}). A prediction written now would be a backfill:\n"
            f"{past[FIXTURE_COLUMNS].to_string()}"
        )
    predictions = predict_fixtures(fixtures)
    written = write_round(predictions)
    print(predictions.round(4).to_string(index=False))
    print(f"\nWrote {len(predictions)} rows to {written}")


# ---- Validation (Phase 4) ------------------------------------------------------------------------

def validate() -> None:
    # scipy reports an unknown solver option from sklearn's lbfgs. The fit is unaffected.
    warnings.filterwarnings("ignore", message="Unknown solver options")
    matches = features.add_features(data.load_matches(seasons=data.SEASONS[:9]))  # through 2024/25 only
    results = pd.DataFrame([evaluate(matches, k, h) for k in K_GRID for h in HOME_ADV_GRID])
    results = results.sort_values("log_loss").reset_index(drop=True)

    pd.set_option("display.width", 200)
    print("Validation (2024/25), sorted by log loss. Lower is better.")
    print(results.round(4).to_string(index=False))
    best = results.iloc[0]
    print(f"\nBest: K={best.k:g}, home advantage={best.home_adv:g}, log loss {best.log_loss:.4f}")
    print(f"Baseline (training A/D/H rates) log loss: {best.baseline_log_loss:.4f}")
    print(f"Rows used: {int(best.train_rows)} train, {int(best.valid_rows)} validation")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Calibrado model: validation, or live predictions.")
    parser.add_argument(
        "--fixtures",
        type=Path,
        help="Predict these fixtures and write one round to predictions/. Omit to run the validation grid.",
    )
    args = parser.parse_args(argv)
    if args.fixtures is not None:
        live(args.fixtures)
    else:
        validate()


if __name__ == "__main__":
    main()
