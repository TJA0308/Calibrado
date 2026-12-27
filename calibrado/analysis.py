"""Phase 6: what each input adds, where the model falls short, and how certain the market gap is.

  python -m calibrado.analysis

Everything on 2025/26 here was done after the one-time test score. It describes the result; nothing
in model v1 was changed because of it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from calibrado import benchmark, data, elo, features, model

ABLATION_STEPS = [
    ("Elo only", ["elo_diff"]),
    ("Elo + form + goal difference", ["elo_diff", "form_diff", "gd_diff"]),
    ("Elo + form + goal difference + rest (v1)", model.MODEL_INPUTS),
]
PROMOTED_STARTS = [1500, 1450, 1400, 1350]
BIG_TWO = {"Barcelona", "Real Madrid"}


def match_losses(rows: pd.DataFrame, name: str) -> np.ndarray:
    """Log loss of each match: minus the log of the probability given to what happened."""
    proba = benchmark.proba_of(rows, name)
    column = np.array([model.OUTCOMES.index(r) for r in rows["result"].astype(str)])
    return -np.log(proba[np.arange(len(rows)), column])


def bootstrap_gap(rows: pd.DataFrame, samples: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    """Model minus market log loss, with a 95% interval from resampling matches with replacement."""
    diff = match_losses(rows, "model") - match_losses(rows, "market")
    picks = np.random.default_rng(seed).integers(0, len(diff), size=(samples, len(diff)))
    low, high = np.percentile(diff[picks].mean(axis=1), [2.5, 97.5])
    return float(diff.mean()), float(low), float(high)


def promoted_teams(matches: pd.DataFrame, season: str) -> set[str]:
    """Teams in a league this season that were not in it the season before."""
    index = data.SEASONS.index(season)

    def teams(code: str) -> set[tuple[str, str]]:
        part = matches[matches["season"] == data.season_label(code)]
        return set(zip(part["league"], part["home_team"]))

    return {team for _, team in teams(season) - teams(data.SEASONS[index - 1])}


def fit_and_score(table: pd.DataFrame, train, score, columns: list[str] | None) -> float:
    """Log loss on `score` rows for a model using `columns`; None means training-season rates only."""
    actual = table.loc[score, "result"].to_numpy().astype(str)
    if columns is None:
        return log_loss(actual, model.baseline_proba(table[train], table[score]), labels=model.OUTCOMES)
    fitted = model.make_model()
    fitted.fit(table.loc[train, columns], table.loc[train, "result"].astype(str))
    return log_loss(actual, fitted.predict_proba(table.loc[score, columns]), labels=model.OUTCOMES)


def masks(table: pd.DataFrame, matches: pd.DataFrame, code: str):
    """Training rows (all earlier seasons) and scored rows (the same matches benchmark.py uses)."""
    complete = table[["result"] + model.MODEL_INPUTS].notna().all(axis=1)
    earlier = [data.season_label(s) for s in data.SEASONS[: data.SEASONS.index(code)]]
    train = complete & table["season"].isin(earlier)
    score = complete & (table["season"] == data.season_label(code)) & matches[benchmark.CLOSING].notna().all(axis=1)
    return train, score


def load_through(code: str) -> pd.DataFrame:
    return features.add_features(data.load_matches(seasons=data.SEASONS[: data.SEASONS.index(code) + 1]))


def ablation() -> pd.DataFrame:
    """Add one group of inputs at a time, on validation and (after the fact) on the test season."""
    out: dict[str, dict] = {}
    for label, code in (("2024/25 validation", "2425"), ("2025/26 test", "2526")):
        matches = load_through(code)
        table = model.build_inputs(matches, model.ELO_K, model.ELO_HOME_ADV)
        train, score = masks(table, matches, code)
        for name, columns in [("Training rates only", None)] + ABLATION_STEPS:
            out.setdefault(name, {"inputs": name})[label] = fit_and_score(table, train, score, columns)
    return pd.DataFrame(out.values())


def promoted_start() -> pd.DataFrame:
    """Start teams that enter the data later at a lower rating. Judged on 2024/25 only."""
    matches = load_through("2425")
    first = matches[matches["season"] == data.season_label(data.SEASONS[0])]
    original = set(first["home_team"])
    later = set(matches["home_team"]) - original
    promoted = promoted_teams(matches, "2425")
    involves = matches["home_team"].isin(promoted) | matches["away_team"].isin(promoted)

    out = []
    for start in PROMOTED_STARTS:
        initial = {team: float(start) for team in later}
        rated = elo.add_elo(matches, k=model.ELO_K, home_adv=model.ELO_HOME_ADV, initial=initial)
        table = model.build_inputs(matches, model.ELO_K, model.ELO_HOME_ADV).assign(elo_diff=rated["elo_diff"])
        train, score = masks(table, matches, "2425")
        out.append(
            {
                "new_team_start": start,
                "all_matches": fit_and_score(table, train, score, model.MODEL_INPUTS),
                "promoted_team_matches": fit_and_score(table, train, score & involves, model.MODEL_INPUTS),
                "promoted_n": int((score & involves).sum()),
            }
        )
    return pd.DataFrame(out)


def error_slices(rows: pd.DataFrame, promoted: set[str]) -> pd.DataFrame:
    """Model and market log loss on parts of the scored season."""
    either = lambda teams: rows["home_team"].isin(teams) | rows["away_team"].isin(teams)
    month = pd.to_datetime(rows["date"]).dt.month
    slices = [
        ("All matches", np.ones(len(rows), dtype=bool)),
        ("Premier League", rows["league"] == "E0"),
        ("La Liga", rows["league"] == "SP1"),
        ("Ended in a draw", rows["result"] == "D"),
        ("Did not end in a draw", rows["result"] != "D"),
        ("August and September", month.isin([8, 9])),
        ("October to May", ~month.isin([8, 9])),
        ("A promoted team playing", either(promoted)),
        ("Barcelona or Real Madrid playing", either(BIG_TWO)),
    ]
    ours, market = match_losses(rows, "model"), match_losses(rows, "market")
    out = []
    for name, mask in slices:
        mask = np.asarray(mask, dtype=bool)
        out.append(
            {"slice": name, "matches": int(mask.sum()), "model": ours[mask].mean(),
             "market": market[mask].mean(), "gap": (ours[mask] - market[mask]).mean()}
        )
    return pd.DataFrame(out)


def main() -> None:
    pd.set_option("display.width", 200)
    rows = pd.read_csv(benchmark.RESULTS_DIR / f"matches_{benchmark.TEST_SEASON}.csv")

    tables = {"ablation": ablation()}
    gaps = []
    for name, part in [("Premier League", rows[rows["league"] == "E0"]),
                       ("La Liga", rows[rows["league"] == "SP1"]), ("Both", rows)]:
        mean, low, high = bootstrap_gap(part)
        gaps.append({"league": name, "matches": len(part), "gap": mean, "low_95": low, "high_95": high})
    tables["bootstrap"] = pd.DataFrame(gaps)
    matches = load_through(benchmark.TEST_SEASON)
    tables["errors"] = error_slices(rows, promoted_teams(matches, benchmark.TEST_SEASON))
    tables["promoted_start"] = promoted_start()

    for name, table in tables.items():
        table.to_csv(benchmark.RESULTS_DIR / f"analysis_{name}.csv", index=False, float_format="%.6f")
        print(f"\n== {name} ==")
        print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
