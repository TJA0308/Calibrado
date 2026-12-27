"""Build the static page GitHub Pages serves: docs/index.html.

  python -m calibrado.webpage

It only reads predictions/, results/, figures/ and the downloaded data.
"""

from __future__ import annotations

import shutil
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from calibrado import benchmark, data, model, record

DOCS_DIR = model.ROOT / "docs"
CHART = "calibration_2526.png"
LEAGUE_NAMES = {"E0": "Premier League", "SP1": "La Liga", "both": "Both"}
METHOD_NAMES = {"model": "Model", "market": "Market (closing odds)", "rates": "Training rates",
                "always_home": "Always home win"}

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Calibrado</title>
<style>
  :root {{ color-scheme: light dark; --line: #8884; --muted: #777; }}
  body {{ font: 16px/1.5 system-ui, sans-serif; max-width: 860px; margin: 0 auto; padding: 24px 16px 64px; }}
  h1 {{ margin-bottom: 0; }}
  h2 {{ margin-top: 40px; }}
  .muted {{ color: var(--muted); }}
  .scroll {{ overflow-x: auto; }}
  table {{ border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; }}
  th, td {{ text-align: left; padding: 6px 10px; border-bottom: 1px solid var(--line); white-space: nowrap; }}
  img {{ max-width: 100%; background: #fff; }}
  .pair {{ display: grid; gap: 24px; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); }}
</style>
</head>
<body>
<h1>Calibrado</h1>
<p>How close can a simple football model get to the betting market, and where does it fail?</p>
<p class="muted">Built {built}. Results up to {latest}.
<a href="https://github.com/TJA0308/Calibrado">Code and method</a>. Not betting advice.</p>

<h2>Predictions</h2>
<p>Each round is saved before kickoff and never edited.</p>
<div class="scroll">{predictions}</div>

<h2>2025/26 test, scored once</h2>
<p>The model is behind the market. Lower log loss is better.</p>
<div class="scroll">{test}</div>
<p><img src="{chart}" alt="Calibration of model and market on 2025/26, for home wins, draws and away wins"></p>

<h2>Elo ratings</h2>
<p class="muted">Leagues are rated separately and cannot be compared.</p>
<div class="pair">{ratings}</div>
</body>
</html>
"""


def table(frame: pd.DataFrame) -> str:
    return frame.to_html(index=False, border=0, na_rep="", justify="unset")  # to_html escapes text


def prediction_table(scored: pd.DataFrame) -> str:
    if scored.empty:
        return "<p>No predictions saved yet.</p>"
    scored = scored.sort_values(["date", "league", "home_team"])
    outcome = scored["result"].map({"H": "Home", "D": "Draw", "A": "Away"}).fillna("not in data yet")
    percent = lambda column: (scored[column] * 100).round().astype(int).astype(str) + "%"
    return table(pd.DataFrame({
        "Date": scored["date"],
        "Match": scored["home_team"] + " v " + scored["away_team"],
        "Home": percent("p_home"),
        "Draw": percent("p_draw"),
        "Away": percent("p_away"),
        "Result": outcome,
    }))


def test_table(summary: pd.DataFrame) -> str:
    return table(pd.DataFrame({
        "League": summary["league"].map(LEAGUE_NAMES),
        "Method": summary["method"].map(METHOD_NAMES),
        "Matches": summary["matches"],
        "Log loss": summary["log_loss"].map(lambda v: "" if pd.isna(v) else f"{v:.3f}"),
        "Accuracy": summary["accuracy"].map(lambda v: f"{v:.1%}"),
    }))


def rating_tables(ratings: pd.DataFrame) -> str:
    blocks = []
    for league, group in ratings.groupby("league"):
        frame = pd.DataFrame({"Team": group["team"], "Elo": group["rating"].round().astype(int)})
        blocks.append(f"<div><h3>{LEAGUE_NAMES[league]}</h3>{table(frame)}</div>")
    return "".join(blocks)


def build(directory: Path = DOCS_DIR) -> Path:
    matches = data.load_matches()
    scored = record.score_record(record.load_predictions(), matches)
    latest = matches.loc[matches["result"].notna(), "date"].max()
    page = PAGE.format(
        built=datetime.now(timezone.utc).strftime("%d %b %Y %H:%M UTC"),
        latest=latest.strftime("%d %b %Y"),
        predictions=prediction_table(scored),
        test=test_table(pd.read_csv(benchmark.RESULTS_DIR / "summary_2526.csv")),
        chart=CHART,
        ratings=rating_tables(record.current_ratings(matches, data.SEASONS[-1])),
    )
    directory.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(benchmark.FIGURES_DIR / CHART, directory / CHART)
    (directory / ".nojekyll").touch()
    path = directory / "index.html"
    path.write_text(page, encoding="utf-8")
    return path


if __name__ == "__main__":
    print(f"Wrote {build()}")
