"""Tests for calibrado/data.py. Data tests skip with a reason if the raw files are not downloaded."""

import numpy as np
import pandas as pd
import pytest

from calibrado import data


def test_parse_dates_is_day_first():
    parsed = data.parse_dates(pd.Series(["03/01/2025"]))
    assert parsed.iloc[0] == pd.Timestamp("2025-01-03")


def test_parse_dates_accepts_two_digit_year():
    parsed = data.parse_dates(pd.Series(["03/01/25"]))
    assert parsed.iloc[0] == pd.Timestamp("2025-01-03")


def test_parse_dates_rejects_garbage():
    with pytest.raises(ValueError):
        data.parse_dates(pd.Series(["not a date"]))


def test_season_label():
    assert data.season_label("1617") == "2016/17"
    assert data.season_label("2627") == "2026/27"


@pytest.fixture(scope="module")
def matches():
    missing = [p for p in (data.raw_path(s, c) for s in data.SEASONS for c in data.LEAGUES) if not p.exists()]
    if missing:
        pytest.skip(f"{len(missing)} raw files not downloaded; run `python -m calibrado.data` first")
    return data.load_matches()


@pytest.fixture(scope="module")
def complete(matches):
    return matches[~matches["season"].isin(data.PARTIAL_SEASONS)]


def test_required_columns_present(matches):
    expected = [
        "league", "season", "date", "home_team", "away_team", "home_goals", "away_goals", "result",
        "odds_home", "odds_draw", "odds_away", "close_home", "close_draw", "close_away", "odds_source",
    ]
    assert [c for c in expected if c not in matches.columns] == []


def test_sorted_by_date(matches):
    assert matches["date"].is_monotonic_increasing


def test_complete_seasons_have_380_matches_per_league(complete):
    counts = complete.groupby(["season", "league"]).size()
    assert (counts == data.EXPECTED_MATCHES).all(), counts[counts != data.EXPECTED_MATCHES]


def test_complete_seasons_have_no_missing_results(complete):
    assert complete["result"].notna().all()


def test_result_agrees_with_goals(complete):
    home_goals, away_goals = complete["home_goals"], complete["away_goals"]
    expected = np.where(home_goals > away_goals, "H", np.where(home_goals < away_goals, "A", "D"))
    assert (complete["result"].to_numpy() == expected).all()


def test_odds_source_switches_at_2019_20(matches):
    assert set(matches.loc[matches["season"] == "2016/17", "odds_source"]) == {"BbAv"}
    assert set(matches.loc[matches["season"] == "2024/25", "odds_source"]) == {"Avg"}
