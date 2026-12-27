"""Phase 5: score one season against simple baselines and the betting market.

  python -m calibrado.benchmark          rehearsal on 2024/25 (validation)
  python -m calibrado.benchmark --test   the one-time score of 2025/26

The model is fitted only on seasons before the scored one, with the Elo settings frozen in model.py.
The market benchmark is the closing average odds with the bookmaker margin removed. Every method is
scored on the same matches.
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from calibrado import data, features, model

TEST_SEASON = "2526"
REHEARSAL_SEASON = "2425"
CLOSING = ["close_away", "close_draw", "close_home"]  # same order as model.OUTCOMES: A, D, H
RESULTS_DIR = model.ROOT / "results"
FIGURES_DIR = model.ROOT / "figures"


def market_probabilities(odds: np.ndarray) -> np.ndarray:
    """Turn decimal odds into probabilities: (1/odds) / sum(1/odds) removes the margin."""
    inverse = 1.0 / np.asarray(odds, dtype=float)
    return inverse / inverse.sum(axis=1, keepdims=True)


def accuracy(actual: np.ndarray, proba: np.ndarray) -> float:
    return float(np.mean(np.array(model.OUTCOMES)[proba.argmax(axis=1)] == actual))


def predict_season(code: str) -> tuple[pd.DataFrame, dict]:
    """Per-match probabilities for one season, from data up to and including that season only."""
    seasons = data.SEASONS[: data.SEASONS.index(code) + 1]
    matches = features.add_features(data.load_matches(seasons=seasons))
    table = model.build_inputs(matches, model.ELO_K, model.ELO_HOME_ADV)
    scored_season = data.season_label(code)
    earlier = [data.season_label(s) for s in seasons[:-1]]

    train = table[table["season"].isin(earlier)].dropna(subset=["result"] + model.MODEL_INPUTS)
    season = table["season"] == scored_season
    usable = season & table[["result"] + model.MODEL_INPUTS].notna().all(axis=1)
    usable &= matches[CLOSING].notna().all(axis=1)

    fitted = model.fit(train)
    ours = model.predict_proba(fitted, table[usable]).to_numpy()
    market = market_probabilities(matches.loc[usable, CLOSING].to_numpy())
    rates = model.baseline_proba(train, table[usable])

    rows = matches.loc[usable, ["date", "league", "home_team", "away_team", "result"]].reset_index(drop=True)
    for name, proba in (("model", ours), ("market", market), ("rates", rates)):
        for i, outcome in enumerate(model.OUTCOMES):
            rows[f"{name}_{outcome}"] = proba[:, i]
    info = {"season": scored_season, "train_rows": len(train), "dropped": int(season.sum() - usable.sum())}
    return rows, info


def proba_of(rows: pd.DataFrame, name: str) -> np.ndarray:
    return rows[[f"{name}_{o}" for o in model.OUTCOMES]].to_numpy()


def summarize(rows: pd.DataFrame) -> pd.DataFrame:
    """Log loss and accuracy per league and overall, one line per method."""
    groups = [(league, g) for league, g in rows.groupby("league")] + [("both", rows)]
    out = []
    for league, g in groups:
        actual = g["result"].to_numpy(dtype=object).astype(str)
        for name in ("model", "market", "rates"):
            proba = proba_of(g, name)
            out.append(
                {
                    "league": league,
                    "method": name,
                    "matches": len(g),
                    "log_loss": log_loss(actual, proba, labels=model.OUTCOMES),
                    "accuracy": accuracy(actual, proba),
                }
            )
        # Always predicting a home win has no probabilities, so it has accuracy only.
        out.append(
            {"league": league, "method": "always_home", "matches": len(g), "log_loss": np.nan,
             "accuracy": float(np.mean(actual == "H"))}
        )
    return pd.DataFrame(out)


def plot_calibration(rows: pd.DataFrame, season: str, path, min_matches: int = 20) -> None:
    """When a method says 30%, does it happen about 30% of the time? One panel per outcome."""
    edges = np.linspace(0, 1, 11)
    fig, axes = plt.subplots(1, 3, figsize=(12, 5), sharex=True, sharey=True)
    for ax, (outcome, title) in zip(axes, [("H", "Home win"), ("D", "Draw"), ("A", "Away win")]):
        ax.plot([0, 1], [0, 1], color="#999999", linewidth=1, linestyle="--", label="Perfect")
        happened = (rows["result"].astype(str) == outcome).to_numpy()
        for name, label, color, marker in (("model", "Model", "#257de0", "o"), ("market", "Market", "#f47230", "s")):
            p = rows[f"{name}_{outcome}"].to_numpy()
            bins = np.clip(np.digitize(p, edges) - 1, 0, len(edges) - 2)
            points = [(p[bins == b].mean(), happened[bins == b].mean())
                      for b in range(len(edges) - 1) if (bins == b).sum() >= min_matches]
            ax.plot(*zip(*points), color=color, marker=marker, markersize=8, linewidth=2, label=label)
        ax.set_title(title)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.grid(color="#eeeeee")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel("Predicted probability")
    axes[0].set_ylabel("Share of matches where it happened")
    axes[0].legend(frameon=False)
    fig.suptitle(f"Calibration, {season}, both leagues ({len(rows)} matches; bins under {min_matches} hidden)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Score a season against baselines and the market.")
    parser.add_argument("--test", action="store_true", help="Score 2025/26. Allowed once.")
    args = parser.parse_args(argv)

    code = TEST_SEASON if args.test else REHEARSAL_SEASON
    summary_path = RESULTS_DIR / f"summary_{code}.csv"
    if args.test and summary_path.exists():
        raise SystemExit(f"2025/26 was already scored: {summary_path}. It is scored once.")

    rows, info = predict_season(code)
    summary = summarize(rows)
    print(f"Scored {info['season']}: {len(rows)} matches, {info['dropped']} dropped, "
          f"model fitted on {info['train_rows']} earlier matches.")
    print(summary.round(4).to_string(index=False))

    if args.test:
        RESULTS_DIR.mkdir(exist_ok=True)
        summary.to_csv(summary_path, index=False, float_format="%.6f")
        rows.to_csv(RESULTS_DIR / f"matches_{code}.csv", index=False, float_format="%.6f")
        figure = FIGURES_DIR / f"calibration_{code}.png"
    else:
        figure = model.ROOT / "data" / "raw" / f"calibration_{code}_rehearsal.png"  # git-ignored
    plot_calibration(rows, info["season"], figure)
    print(f"Chart: {figure}")


if __name__ == "__main__":
    main()
