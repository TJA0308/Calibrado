"""Download, load and clean football-data.co.uk match results and odds.

One row per match. Odds are kept only for the market benchmark; they are never model inputs.

Run `python -m calibrado.data` to download the raw CSVs and print the checks.
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

BASE_URL = "https://www.football-data.co.uk/mmz4281/{season}/{code}.csv"
RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

SEASONS = ["1617", "1718", "1819", "1920", "2021", "2122", "2223", "2324", "2425", "2526", "2627"]
LEAGUES = ["E0", "SP1"]  # Premier League, La Liga
PARTIAL_SEASONS = {"2026/27"}  # still being played; excluded from completeness checks
EXPECTED_MATCHES = 380  # 20 teams, each plays the other twice

REQUIRED_COLUMNS = ["Div", "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"]

# Pre-closing average odds. Newer files use Avg*, 2016/17 to 2018/19 use BbAv*.
PRE_CLOSING_SOURCES = [
    (("AvgH", "AvgD", "AvgA"), "Avg"),
    (("BbAvH", "BbAvD", "BbAvA"), "BbAv"),
]
PRE_CLOSING_NAMES = ("odds_home", "odds_draw", "odds_away")

# Closing average odds, used for the benchmark. Not present before 2019/20.
CLOSING_COLUMNS = ("AvgCH", "AvgCD", "AvgCA")
CLOSING_NAMES = ("close_home", "close_draw", "close_away")


def raw_path(season: str, code: str) -> Path:
    """Where one raw CSV is stored, e.g. data/raw/2425_E0.csv."""
    return RAW_DIR / f"{season}_{code}.csv"


def season_label(season: str) -> str:
    """Turn a file code into a readable season: '2425' -> '2024/25'."""
    return f"20{season[:2]}/{season[2:]}"


def download(season: str, code: str, refresh: bool = False) -> Path:
    """Save one raw CSV to data/raw/. Does nothing if the file is already there, unless refresh is set."""
    path = raw_path(season, code)
    if path.exists() and not refresh:
        return path
    url = BASE_URL.format(season=season, code=code)
    with urllib.request.urlopen(url, timeout=30) as response:
        content = response.read()
    # A failed request can return an HTML error page. Refuse anything that is not a results CSV.
    head = content[:200].decode("utf-8-sig", errors="replace")
    if not head.startswith("Div,"):
        raise ValueError(f"{url} did not return a results CSV; it starts with {head[:60]!r}")
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def parse_dates(raw: pd.Series) -> pd.Series:
    """Parse football-data dates, which are day-first: 03/01/2025 is 3 January, not 1 March."""
    with_full_year = pd.to_datetime(raw, format="%d/%m/%Y", errors="coerce")
    with_short_year = pd.to_datetime(raw, format="%d/%m/%y", errors="coerce")
    dates = with_full_year.fillna(with_short_year)
    if dates.isna().any():
        bad = raw[dates.isna()].head(5).tolist()
        raise ValueError(f"Dates that do not parse as day-first: {bad}")
    return dates


def _odds(raw: pd.DataFrame, columns, names) -> pd.DataFrame:
    """Odds as numbers under the given names. Missing columns become NaN, which is counted later."""
    if columns is None or not all(c in raw.columns for c in columns):
        return pd.DataFrame(np.nan, index=raw.index, columns=list(names))
    return pd.DataFrame(
        {name: pd.to_numeric(raw[col], errors="raise") for col, name in zip(columns, names)},
        index=raw.index,
    )


def load_season_file(path: Path, season: str) -> pd.DataFrame:
    """Read one raw CSV and return one clean row per match."""
    # utf-8-sig strips the byte-order mark that some files start with.
    raw = pd.read_csv(path, encoding="utf-8-sig").dropna(how="all")

    missing = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"{path.name} is missing columns: {missing}")

    pre_columns, odds_source = next(
        ((cols, source) for cols, source in PRE_CLOSING_SOURCES if all(c in raw.columns for c in cols)),
        (None, "none"),
    )
    result = raw["FTR"].astype("string").str.strip()
    unexpected = set(result.dropna()) - {"H", "D", "A"}
    if unexpected:
        raise ValueError(f"{path.name} has unexpected FTR values: {sorted(unexpected)}")

    matches = pd.DataFrame(
        {
            "league": raw["Div"].astype("string").str.strip(),
            "season": season_label(season),
            "date": parse_dates(raw["Date"]),
            "home_team": raw["HomeTeam"].astype("string").str.strip(),
            "away_team": raw["AwayTeam"].astype("string").str.strip(),
            "home_goals": pd.to_numeric(raw["FTHG"], errors="raise"),
            "away_goals": pd.to_numeric(raw["FTAG"], errors="raise"),
            "result": result,
            "odds_source": odds_source,
        },
        index=raw.index,
    )
    odds = _odds(raw, pre_columns, PRE_CLOSING_NAMES)
    closing = _odds(raw, CLOSING_COLUMNS, CLOSING_NAMES)
    return pd.concat([matches, odds, closing], axis=1)


def load_matches(seasons=SEASONS, leagues=LEAGUES) -> pd.DataFrame:
    """Both leagues, all seasons, in one table sorted by date. Downloads any raw file not yet saved."""
    frames = [load_season_file(download(s, c), s) for s in seasons for c in leagues]
    matches = pd.concat(frames, ignore_index=True)
    return matches.sort_values(["date", "league", "home_team"], kind="mergesort", ignore_index=True)


def summarize(matches: pd.DataFrame) -> pd.DataFrame:
    """One row per season and league: match count, missing results, missing odds."""
    flagged = matches.assign(
        has_result=matches["result"].notna(),
        no_odds=matches["odds_home"].isna(),
        no_closing=matches["close_home"].isna(),
    )
    table = flagged.groupby(["season", "league"], sort=False).agg(
        matches=("result", "size"),
        with_result=("has_result", "sum"),
        missing_odds=("no_odds", "sum"),
        missing_closing=("no_closing", "sum"),
        odds_source=("odds_source", "first"),
    )
    table["no_result"] = table["matches"] - table["with_result"]
    return table


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Download the raw files and print the checks.")
    parser.add_argument("--refresh", action="store_true", help="Download the unfinished season again.")
    if parser.parse_args(argv).refresh:
        for season in (s for s in SEASONS if season_label(s) in PARTIAL_SEASONS):
            for code in LEAGUES:
                download(season, code, refresh=True)

    paths = [download(s, c) for s in SEASONS for c in LEAGUES]
    print(f"Raw files present: {len(paths)} of {len(paths)} in {RAW_DIR}")

    matches = load_matches()
    pd.set_option("display.width", 200)
    print(f"\nMatches loaded: {len(matches)}  |  date range: {matches['date'].min().date()} to {matches['date'].max().date()}")
    print("\nPer season and league:")
    print(summarize(matches).to_string())

    complete = matches[~matches["season"].isin(PARTIAL_SEASONS)]
    counts = complete.groupby(["season", "league"]).size()
    wrong = counts[counts != EXPECTED_MATCHES]
    print(f"\nComplete seasons with a match count other than {EXPECTED_MATCHES}: {len(wrong)}")
    if len(wrong):
        print(wrong.to_string())
    print(f"Completed matches with no result: {int(complete['result'].isna().sum())}")
    print(f"Matches with no pre-closing odds (all seasons): {int(matches['odds_home'].isna().sum())} of {len(matches)}")
    print(f"Matches with no closing odds (all seasons): {int(matches['close_home'].isna().sum())} of {len(matches)}")


if __name__ == "__main__":
    main()
