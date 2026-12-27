"""Tests for the live prediction step in calibrado/model.py.

The input checks and the append-only rule need no data. The real-data tests skip if the raw files are missing.
"""

import pandas as pd
import pytest

from calibrado import data, model

HEADER = "date,league,home_team,away_team\n"


def _fixtures_file(tmp_path, body):
    path = tmp_path / "fixtures.csv"
    path.write_text(HEADER + body, encoding="utf-8")
    return path


def _one_round(p_home=0.5, p_draw=0.3, p_away=0.2):
    return pd.DataFrame(
        {
            "date": ["2027-01-03"],
            "league": ["E0"],
            "home_team": ["Arsenal"],
            "away_team": ["Chelsea"],
            "p_home": [p_home],
            "p_draw": [p_draw],
            "p_away": [p_away],
        }
    )


def test_fixture_dates_must_be_iso(tmp_path):
    path = _fixtures_file(tmp_path, "03/01/2027,E0,Arsenal,Chelsea\n")
    with pytest.raises(ValueError, match="2026-12-28"):
        model.read_fixtures(path)


def test_unknown_league_is_rejected(tmp_path):
    path = _fixtures_file(tmp_path, "2027-01-03,XX,Arsenal,Chelsea\n")
    with pytest.raises(ValueError, match="E0 or SP1"):
        model.read_fixtures(path)


def test_blank_cell_is_rejected(tmp_path):
    path = _fixtures_file(tmp_path, "2027-01-03,E0,Arsenal,\n")
    with pytest.raises(ValueError, match="blank"):
        model.read_fixtures(path)


def test_header_only_file_has_no_fixtures(tmp_path):
    assert len(model.read_fixtures(_fixtures_file(tmp_path, ""))) == 0


def test_probabilities_must_add_to_one(tmp_path):
    with pytest.raises(ValueError, match="add to 1"):
        model.write_round(_one_round(p_home=0.5, p_draw=0.3, p_away=0.5), directory=tmp_path)


def test_a_round_file_is_never_overwritten(tmp_path):
    model.write_round(_one_round(), directory=tmp_path)
    with pytest.raises(FileExistsError):
        model.write_round(_one_round(), directory=tmp_path)


def test_live_refuses_fixtures_already_in_the_past(tmp_path):
    path = _fixtures_file(tmp_path, "2020-01-01,E0,Arsenal,Chelsea\n")
    with pytest.raises(ValueError, match="backfill"):
        model.live(path)


@pytest.fixture(scope="module")
def raw_ready():
    missing = [p for p in (data.raw_path(s, c) for s in data.SEASONS for c in data.LEAGUES) if not p.exists()]
    if missing:
        pytest.skip(f"{len(missing)} raw files not downloaded; run `python -m calibrado.data` first")


def test_predictions_add_to_one_and_keep_the_fixture_teams(tmp_path, raw_ready):
    path = _fixtures_file(tmp_path, "2026-12-28,E0,Arsenal,Chelsea\n")
    predictions = model.predict_fixtures(model.read_fixtures(path))

    assert len(predictions) == 1
    row = predictions.iloc[0]
    assert (row["home_team"], row["away_team"]) == ("Arsenal", "Chelsea")
    assert row[["p_home", "p_draw", "p_away"]].sum() == pytest.approx(1.0, abs=1e-9)


def test_unknown_team_is_refused_not_guessed(tmp_path, raw_ready):
    path = _fixtures_file(tmp_path, "2026-12-28,E0,Arsenal,Nowhere FC\n")
    with pytest.raises(ValueError, match="No earlier matches"):
        model.predict_fixtures(model.read_fixtures(path))


def test_fixture_before_the_latest_completed_match_is_refused(tmp_path, raw_ready):
    path = _fixtures_file(tmp_path, "2026-12-01,E0,Arsenal,Chelsea\n")
    with pytest.raises(ValueError, match="not upcoming"):
        model.predict_fixtures(model.read_fixtures(path))
