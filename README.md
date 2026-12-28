# Calibrado

A Premier League and La Liga match forecaster, benchmarked against betting-market odds.

**Question:** how close can a simple model get to the betting market, and where does it fail?

**Answer:** not all the way. On 2025/26, scored once, the model's log loss was 1.0145 and the closing
market's was 0.9892. Elo ratings alone did as well as the full model.

![tests](https://github.com/TJA0308/Calibrado/actions/workflows/tests.yml/badge.svg)

**Live page:** https://tja0308.github.io/Calibrado/

**Public record:** predictions saved before kickoff are in [`predictions/`](predictions/), for example
[29 and 30 December 2026](predictions/2026-12-29.csv).

## Results on 2025/26

759 matches; lower log loss is better. Every method is scored on the same matches.

| Method | Premier League | La Liga | Both | Accuracy (both) |
| --- | --- | --- | --- | --- |
| Market (closing average odds, margin removed) | 1.012 | 0.967 | **0.989** | 51.9% |
| Model | 1.040 | 0.989 | **1.015** | 50.2% |
| Training-season home, draw, away rates | 1.082 | 1.051 | **1.066** | 45.7% |
| Always predict a home win | | | | 45.7% |

The gap to the market is 0.025, with a 95% bootstrap interval of 0.010 to 0.041 (0.005 to 0.052 for
the Premier League, 0.002 to 0.043 for La Liga). The interval resamples matches as if they were
independent, so treat it as approximate.

![Calibration on 2025/26](figures/calibration_2526.png)

## Method

- **Data:** results and average odds from [football-data.co.uk](https://www.football-data.co.uk/),
  2016/17 onwards, leagues `E0` and `SP1`.
- **Inputs:** differences between the two teams in Elo rating, points per match over the last five,
  goal difference over the last five, and days of rest (capped at 14). All are known before kickoff.
- **Model:** multinomial logistic regression with scaled inputs, one model for both leagues.
- **Splits, by time:** train 2016/17 to 2023/24, choose settings on 2024/25 (Elo K = 40, home
  advantage = 0 in the Elo update), then fit through 2024/25 and score 2025/26 once.
- **Odds** are only the benchmark. They are never an input.

## Data used

7,932 matches from 2016/17 to 21 December 2026, in two leagues, with 67 teams. A match is used only
if both teams have an earlier match in the data.

| Purpose | Fitted on | Scored on |
| --- | --- | --- |
| Choosing settings | 6,037 matches, 2016/17 to 2023/24 | 759 matches, 2024/25 |
| Final test | 6,796 matches, 2016/17 to 2024/25 | 759 matches, 2025/26 |
| First live round | 7,885 matches, up to 21 December 2026 | 10 matches, 29 and 30 December 2026 |

## Checks

- **Tests:** `pytest` covers date parsing, season counts, Elo, leakage, the append-only record and
  the app. GitHub Actions runs it on every push.
- **One-off audit, 28 December 2026:** a separate rewrite of the CSV reading, Elo and features (not
  in this repository) gave the same model inputs for all 7,932 matches and the same validation and
  test log loss. Randomising later results changed no earlier inputs.
- **Home advantage setting:** on validation, values from -90 to 60 differ by about 0.0001 in log
  loss. The logistic regression learns home advantage itself, so the Elo setting matters very little.
- **What the checks cannot show:** that 2025/26 was scored only once rests on the commit history and
  a guard that refuses to overwrite the results file.

## Home advantage

2016/17 to 2024/25. Home advantage is the home win share minus the away win share, in percentage
points.

| League | Home wins | Away wins | Home advantage (95% interval) |
| --- | --- | --- | --- |
| Premier League | 44.9% | 32.4% | 12.5 (9.6 to 15.4) |
| La Liga | 45.1% | 28.5% | 16.6 (13.8 to 19.5) |

2020/21 stands out: in the Premier League, away wins outnumbered home wins (-2.4 points). Matches were
largely played without crowds that season, but this project does not test whether that was the cause.

![Home advantage by season](figures/home_advantage.png)

## What each input added

Log loss. The 2025/26 column was computed after the test score, so it describes the result and
chose nothing.

| Inputs | 2024/25 (validation) | 2025/26 |
| --- | --- | --- |
| Training rates only | 1.0767 | 1.0663 |
| Elo | 0.9805 | 1.0144 |
| Elo, form, goal difference | 0.9823 | 1.0144 |
| Elo, form, goal difference, rest (v1) | 0.9834 | 1.0145 |

Form, goal difference and rest added nothing measurable. An Elo rating already carries recent
results, which is the likely reason. Version 1 keeps all four inputs because it was fixed before
the test.

## Where it falls behind (2025/26, looked at after scoring)

| Matches | Count | Model | Market | Gap |
| --- | --- | --- | --- | --- |
| All | 759 | 1.015 | 0.989 | 0.025 |
| Ended in a draw | 197 | 1.386 | 1.339 | 0.047 |
| Did not end in a draw | 562 | 0.884 | 0.866 | 0.018 |
| August and September | 129 | 1.029 | 0.985 | 0.043 |
| October to May | 630 | 1.012 | 0.990 | 0.022 |
| A promoted team playing | 215 | 1.003 | 0.961 | 0.042 |
| Barcelona or Real Madrid playing | 74 | 0.748 | 0.683 | 0.065 |

The gap is wider early in the season and with promoted teams, where past results say least about a
squad. These slices are small and were not tested for significance.

**Promoted teams:** starting teams new to the data at 1350, 1400 or 1450 instead of 1500 changed
2024/25 log loss by 0.0002 at most, so the start stays at 1500.

## Limits

- Elo is zero-sum within a league, so ratings cannot be compared across leagues.
- The model knows nothing about injuries, line-ups or transfers.
- **2025/26 and live predictions:** live rounds refit on every completed match, including 2025/26,
  because current ratings need it. Nothing was tuned on 2025/26.
- The first saved round (29 and 30 December 2026) was fitted on results up to 21 December. The
  previous matchweek had not been published by the data source.
- Git commit times are the evidence that predictions came before kickoff. They can be edited by the
  author, so they are good evidence, not proof.
- There is no betting feature, and nothing here is betting advice.

## Run it

Needs Python 3.13 and an internet connection. On Windows PowerShell:

```powershell
git clone https://github.com/TJA0308/Calibrado.git
cd Calibrado
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m calibrado.data
pytest
streamlit run app.py
```

On macOS or Linux, activate with `source .venv/bin/activate`.

| Command | What it does |
| --- | --- |
| `python -m calibrado.data --refresh` | Download the current season again |
| `python -m calibrado.model` | Validation grid on 2024/25 |
| `python -m calibrado.benchmark` | Rehearse the scoring on 2024/25 (`--test` refuses to rescore 2025/26) |
| `python -m calibrado.analysis` | Ablation, bootstrap interval and error slices |
| `python -m calibrado.model --fixtures fixtures.csv` | Write a new round to `predictions/` |

A new round needs `fixtures.csv` filled with upcoming matches (`date,league,home_team,away_team`,
ISO dates, team names as they appear in the data). Saved rounds are never overwritten.

The public page is a static file in `docs/`, served by GitHub Pages. Rebuild it after new results or
a new round with `python -m calibrado.webpage`, then commit and push.

## Layout

```
calibrado/     data, Elo, features, model, benchmark, analysis, public record, web page
notebooks/     explore.py, which draws the exploration charts
figures/       charts
app.py         Streamlit dashboard
docs/          static page served by GitHub Pages
fixtures.csv   the round to predict next
predictions/   one file per round, append only
results/       2025/26 scores and analysis tables
tests/         pytest
```
