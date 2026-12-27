"""Calibrado dashboard: streamlit run app.py"""

from datetime import date

import pandas as pd
import streamlit as st

from calibrado import benchmark, data, record

NAMES = {"E0": "Premier League", "SP1": "La Liga", "both": "Both"}
METHODS = {"model": "Model", "market": "Market (closing odds)", "rates": "Training rates",
           "always_home": "Always home win"}


@st.cache_data(ttl=3600)
def matches() -> pd.DataFrame:
    return data.load_matches()


def percent(table: pd.DataFrame) -> pd.DataFrame:
    out = table.copy()
    for column in ("p_home", "p_draw", "p_away"):
        out[column] = (out[column] * 100).round().astype(int).astype(str) + "%"
    return out


st.set_page_config(page_title="Calibrado", layout="wide")
st.title("Calibrado")
st.caption("How close can a simple football model get to the betting market, and where does it fail?")

predictions = record.load_predictions()
scored = record.score_record(predictions, matches())
upcoming_tab, record_tab, test_tab, ratings_tab = st.tabs(
    ["Upcoming", "Public record", "Model vs market", "Ratings"]
)

with upcoming_tab:
    upcoming = scored[scored["result"].isna() & (scored["date"] >= date.today().isoformat())]
    if upcoming.empty:
        st.info("No upcoming predictions saved. New rounds are written with `python -m calibrado.model --fixtures fixtures.csv`.")
    else:
        st.dataframe(
            percent(upcoming)[["date", "league", "home_team", "away_team", "p_home", "p_draw", "p_away"]],
            hide_index=True, use_container_width=True,
        )

with record_tab:
    st.write("Every saved prediction, written before kickoff. Lower log loss is better.")
    done = scored.dropna(subset=["model_loss", "market_loss"])
    if done.empty:
        st.info("No saved prediction has a result yet.")
    else:
        left, middle, right = st.columns(3)
        left.metric("Matches scored", len(done))
        middle.metric("Model log loss", f"{done['model_loss'].mean():.3f}")
        right.metric("Market log loss", f"{done['market_loss'].mean():.3f}")
    st.dataframe(
        percent(scored)[["date", "home_team", "away_team", "p_home", "p_draw", "p_away", "result",
                         "model_loss", "market_loss", "written_at_utc"]],
        hide_index=True, use_container_width=True,
    )

with test_tab:
    st.subheader("2025/26, scored once")
    summary = pd.read_csv(benchmark.RESULTS_DIR / "summary_2526.csv")
    summary["league"] = summary["league"].map(NAMES)
    summary["method"] = summary["method"].map(METHODS)
    st.dataframe(summary, hide_index=True, use_container_width=True)
    st.image(str(benchmark.FIGURES_DIR / "calibration_2526.png"))

with ratings_tab:
    st.write("Elo after each team's latest completed match. Leagues are rated separately and cannot be compared.")
    ratings = record.current_ratings(matches(), data.SEASONS[-1])
    for column, (code, group) in zip(st.columns(2), ratings.groupby("league")):
        column.subheader(NAMES[code])
        column.dataframe(group[["team", "rating"]].round(0), hide_index=True, use_container_width=True, height=740)
    st.caption(f"Results up to {matches().loc[matches()['result'].notna(), 'date'].max():%d %b %Y}.")
