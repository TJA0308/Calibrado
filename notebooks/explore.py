"""Phase 2: explore home, draw and away shares and goals.

Uses 2016/17 to 2024/25 only. The 2025/26 test season is not loaded (rule 5), and neither is the live 2026/27 season.

Run from the repo root:  python -m notebooks.explore
It writes three charts to figures/ and prints the numbers behind them.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save files only; no window opens
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from calibrado import data  # noqa: E402

FIGURES = Path(__file__).resolve().parent.parent / "figures"
EXPLORE_SEASONS = data.SEASONS[:9]  # 1617 to 2425 = 2016/17 to 2024/25
LEAGUES = {"E0": "Premier League", "SP1": "La Liga"}
Z95 = 1.96
COLOURS = {"home": "#1f4e79", "draw": "#bfbfbf", "away": "#c55a11"}


def home_advantage(df: pd.DataFrame) -> dict:
    """Home win share minus away win share, in percentage points, with a 95% interval."""
    n = len(df)
    p_home = (df["result"] == "H").mean()
    p_draw = (df["result"] == "D").mean()
    p_away = (df["result"] == "A").mean()
    diff = p_home - p_away
    # Variance of a difference of two shares from the same n matches.
    se = np.sqrt((p_home + p_away - diff**2) / n)
    return {
        "n": n,
        "home_win": 100 * p_home,
        "draw": 100 * p_draw,
        "away_win": 100 * p_away,
        "advantage_pp": 100 * diff,
        "ci_low": 100 * (diff - Z95 * se),
        "ci_high": 100 * (diff + Z95 * se),
    }


def goal_summary(df: pd.DataFrame) -> dict:
    """Average goals per match for each side, and the home goal margin with a 95% interval."""
    margin = df["home_goals"] - df["away_goals"]  # paired: one margin per match
    se = margin.std(ddof=1) / np.sqrt(len(df))
    return {
        "home_goals": df["home_goals"].mean(),
        "away_goals": df["away_goals"].mean(),
        "margin": margin.mean(),
        "margin_ci": Z95 * se,
    }


def by_season(matches: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (league, season), df in matches.groupby(["league", "season"]):
        rows.append({"league": league, "season": season, **home_advantage(df), **goal_summary(df)})
    return pd.DataFrame(rows)


def pooled(matches: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for league, df in matches.groupby("league"):
        rows.append({"league": league, "season": "all", **home_advantage(df), **goal_summary(df)})
    return pd.DataFrame(rows)


def plot_shares(seasons: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, (code, name) in zip(axes, LEAGUES.items()):
        t = seasons[seasons["league"] == code]
        x = np.arange(len(t))
        bottom = np.zeros(len(t))
        for key, column, label in [
            ("home", "home_win", "Home win"),
            ("draw", "draw", "Draw"),
            ("away", "away_win", "Away win"),
        ]:
            values = t[column].to_numpy()
            ax.bar(x, values, bottom=bottom, color=COLOURS[key], label=label)
            bottom += values
        ax.set_xticks(x, t["season"], rotation=45, ha="right")
        ax.set_title(name)
        ax.set_ylim(0, 100)
    axes[0].set_ylabel("Share of matches (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.suptitle("Results by season, 2016/17 to 2024/25")
    fig.tight_layout(rect=[0, 0.07, 1, 1])
    fig.savefig(FIGURES / "shares_by_season.png", dpi=150)
    plt.close(fig)


def plot_goals(seasons: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    width = 0.38
    for ax, (code, name) in zip(axes, LEAGUES.items()):
        t = seasons[seasons["league"] == code]
        x = np.arange(len(t))
        ax.bar(x - width / 2, t["home_goals"], width, color=COLOURS["home"], label="Home")
        ax.bar(x + width / 2, t["away_goals"], width, color=COLOURS["away"], label="Away")
        ax.set_xticks(x, t["season"], rotation=45, ha="right")
        ax.set_title(name)
        ax.set_ylim(0, 2)
    axes[0].set_ylabel("Goals per match")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.suptitle("Goals per match, home and away, 2016/17 to 2024/25")
    fig.tight_layout(rect=[0, 0.07, 1, 1])
    fig.savefig(FIGURES / "goals_by_season.png", dpi=150)
    plt.close(fig)


def plot_home_advantage(seasons: pd.DataFrame, overall: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, (code, name) in zip(axes, LEAGUES.items()):
        t = seasons[seasons["league"] == code]
        x = np.arange(len(t))
        centre = t["advantage_pp"].to_numpy()
        ax.errorbar(
            x,
            centre,
            yerr=[centre - t["ci_low"].to_numpy(), t["ci_high"].to_numpy() - centre],
            fmt="o",
            color=COLOURS["home"],
            capsize=3,
        )
        pooled_row = overall[overall["league"] == code].iloc[0]
        ax.axhspan(pooled_row["ci_low"], pooled_row["ci_high"], color=COLOURS["home"], alpha=0.12)
        ax.axhline(pooled_row["advantage_pp"], ls="--", color=COLOURS["home"], label="All seasons")
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(x, t["season"], rotation=45, ha="right")
        ax.set_title(name)
    axes[0].set_ylabel("Home win share minus away win share (pp)")
    axes[0].legend(frameon=False, loc="lower left")
    fig.suptitle("Home advantage by season, with 95% intervals")
    fig.tight_layout()
    fig.savefig(FIGURES / "home_advantage.png", dpi=150)
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(exist_ok=True)
    matches = data.load_matches(seasons=EXPLORE_SEASONS)
    assert set(matches["season"]) == {data.season_label(s) for s in EXPLORE_SEASONS}

    seasons = by_season(matches)
    overall = pooled(matches)
    shares_total = seasons[["home_win", "draw", "away_win"]].sum(axis=1)
    assert np.allclose(shares_total, 100), "shares should add to 100 per season"

    pd.set_option("display.width", 220)
    print("All seasons, 2016/17 to 2024/25, by league:")
    print(overall.round(2).to_string(index=False))
    print("\nBy season:")
    print(seasons.round(2).to_string(index=False))

    plot_shares(seasons)
    plot_goals(seasons)
    plot_home_advantage(seasons, overall)
    print(f"\nSaved 3 charts to {FIGURES}")


if __name__ == "__main__":
    main()
