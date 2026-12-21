# Reproducibility package: Distinguishing Momentum from Pseudodependence in League of Legends: Implications for Win Prediction Models

Code, data and results for the paper (SPIKE 2027, special session of ICAART 2027).

- **Assembled:** 22 December 2026
- **Authors:** Lawrence Clegg and John Cartlidge, University of Bristol
- **Licence:** MIT for the code (`LICENSE`). The match records are from [Oracle's Elixir](https://oracleselixir.com) (see Data).

The paper asks whether the games of a professional best-of-three or best-of-five series are independent and identically distributed, given the strength of the two teams and the side of the map they play on. It tests this with a conditional ordering test and a random-effects dynamic logit, and shows what the answer implies for win prediction models.

## Setup

Clone the repository and work from its root:

```
git clone https://github.com/Faxulous/lol-momentum-pseudodependence.git
cd lol-momentum-pseudodependence
```

Requires **Python 3.14** and `make`, on Linux (the simulation and robustness stages start their processes with `fork`, which Windows does not have). Create an environment with [uv](https://docs.astral.sh/uv/), which also downloads Python 3.14 if needed:

```
uv venv --python 3.14 --seed .venv
source .venv/bin/activate
pip install -r requirements.txt
```

No GPU is needed.

## Reproducing the paper

**Quick check (seconds).** Regenerates every table and figure, and the plain-text summary `FINDINGS.txt`, from the included `out/results.json`:

```
make tables findings
```

**Full check (about four hours).** Rebuilds everything from the match records: the sample, every estimate, the simulations and the prediction models:

```
make all
git diff --stat FINDINGS.txt out/tables     # prints nothing if every table and the summary are the same
```

Each stage can also be run alone (`make independence`), because the outputs of the stages before it are included. `NPROC` sets the number of processes (default 6) and `NSIM` the simulation runs per value of the true momentum (default 500, twice that at zero). Logs go to `log/`.

The time is for 6 processes on a busy server; the machine learning stage (`stacking`) took two and a half hours of it and the simulations just under one.

Every stochastic step is seeded. A rebuild from the match records in a new environment (21 to 22 December 2026) gave the same `FINDINGS.txt`, tables and built data files, byte for byte. In `out/results.json` 40 simulation averages of the 18,582 values changed in the last digits of the floating-point number (relative difference below 1e-14), because the simulation runs finish in a different order each time. The figures look the same, but their PDF files carry the date they were made.

## Tables and figures

| Item | Stage that computes it | Output |
|---|---|---|
| Table 1 (series by season, tier and format) | `src/sample.py` | `out/tables/tab_sample.tex` |
| Table 2 (simulated bias and rejection rates) | `src/simulation.py` | `out/tables/tab_sim.tex`, runs in `out/sims.csv` |
| Table 3 (random-effects model, all i.i.d. terms) | `src/identical.py` | `out/tables/tab_iid.tex` |
| Table 4 (out-of-sample change in log-loss) | `src/forecast.py`, `src/formula.py` | `out/tables/tab_pred.tex` |
| Table 5 (machine learning models) | `src/stacking.py` | `out/tables/tab_ml.tex` |
| Figure 1 (win probability of the previous winner) | `src/independence.py` | `out/fig/fig_winner.pdf` |
| Figure 2 (workflow) | none (diagram) | `out/fig/fig_workflow.pdf` |
| Figure 3 (blue-side advantage by season) | `src/independence.py` | `out/fig/fig_side.pdf` |
| Figure 4 (momentum estimates) | `src/independence.py` | `out/fig/fig_momentum.pdf` |

`src/tables_figures.py` writes all of them from `out/results.json`.

## Numbers in the text

| Result | Script | Section of `out/results.json` |
|---|---|---|
| Series removed at each step, competitions, tiers (§3.2) | `src/build.py` | `build` |
| Dataset counts, share of series with the fearless draft (§3) | `src/sample.py` | `sample` |
| Blue's win probability between equal teams (§3.1) | `src/independence.py` | `independence` |
| Size, bias and power of both tests (§4.4) | `src/simulation.py` | `simulation` |
| Momentum: pooled logit, ordering test, random effects (abstract, §1, §5.1) | `src/independence.py` | `independence` |
| Series progress and series point, by season and tier (§5.2) | `src/identical.py` | `identical` |
| Bayesian updating against a momentum term (§5.3) | `src/forecast.py` | `forecast` |
| Closed-form series probability (§5.3) | `src/formula.py` | `formula` |
| Rebuilt model of Hitar-Garcia et al. (2023): log-loss, accuracy, momentum estimates (§6) | `src/stacking.py` | `stacking` |
| Momentum by draft format, with unchanged line-ups, and without 2026 | `src/independence.py` | `independence` → `cuts`, `lineups` |
| First pick in 2026; result two games back; fade by draft format | `src/identical.py` | `identical` → `other` |

## Stages

`make all` runs these in order. In the code a game of a series is called a map, and the ordering test is test J.

| Stage | Script | What it does |
|---|---|---|
| `build` | `src/build.py` | sample rules: series reconstruction, formats, tiers, Elo ratings; writes `data/panel.parquet` |
| `sample` | `src/sample.py` | sample description, side selection by season, draft format |
| `independence` | `src/independence.py` | momentum: pooled logit, ordering test, random effects, robustness |
| `identical` | `src/identical.py` | series progress and series point, the main model, joint tests |
| `simulation` | `src/simulation.py` | size, bias and power of every estimator on simulated series |
| `forecast` | `src/forecast.py` | out-of-sample game forecasts with and without updating |
| `formula` | `src/formula.py` | closed-form series probability against the fixed-probability formula |
| `ratios` | `src/ratios.py` | the 28 win ratios of Hitar-Garcia et al. (2023); writes `data/win_ratios.parquet` |
| `boosting` | `src/boosting.py` | boosted trees with and without the previous result (not in the paper; `stacking` uses its settings) |
| `stacking` | `src/stacking.py` | the rebuilt model of Hitar-Garcia et al. (2023), and updating applied to it |
| `tables` | `src/tables_figures.py` | tables and figures |
| `findings` | `src/findings.py` | `FINDINGS.txt` |

## Data

**Raw (included).** `data/oe_games.parquet` is the only input: 83,672 professional games from 12 January 2019 to 29 November 2026, from the match data that Tim Sevenhuysen compiles and releases free of charge at [Oracle's Elixir](https://oracleselixir.com/tools/downloads). It holds the columns this analysis reads, one row per game:

| Column | Meaning |
|---|---|
| `game_id`, `tournament`, `split`, `date` | provider's game id, competition code, split, start time (UTC) |
| `game` | provider's game number within the match (1, 2, ...; missing for 346 games) |
| `blue_team`, `red_team`, `winner` | the two teams (missing for 45 games); `winner` is 1 for blue, 2 for red |
| `blue_first_pick` | 1 if the blue team had first pick (recorded from the 2026 season) |
| `pl_<side>_<role>`, `ch_<side>_<role>` | player and champion of each side (`blue`, `red`) and role (`top`, `jungle`, `mid`, `bot`, `sup`) |

The records were collected by daily downloads of the provider's yearly files up to 2 December 2026. A game keeps the record published in the month after it was played, so later corrections by the provider are not in the file, and a download today will differ in a small share of games.

**Intermediary (included).** Built from the raw data by the scripts named, so that every stage can be run without the ones before it.
- `data/panel.parquet`, from `src/build.py`: one row per game of every valid multi-game series. `in_sample == True` marks the paper's sample: 17,944 series, 49,887 games, 109 competitions, 1,730 teams.
- `data/win_ratios.parquet`, from `src/ratios.py`: the 28 win ratios for every game of the panel, counted before the series starts, keyed by `game_id`.
- `out/exclusions.csv`: series dropped at each step of the sample rules. `out/tables/leagues.csv`: series and games by competition.
- `out/side_law_cells.csv`, `out/regime_cells.csv`: side-selection frequencies, and draft format (champion repeats) by competition and season.

Columns of the panel:

| Column | Meaning |
|---|---|
| `series`, `map_no`, `n`, `game_id` | series label, game number within it, games in the series, provider's game id |
| `tournament`, `split`, `season`, `date`, `tier` | competition code, split, calendar year, start time (UTC), `major` or `other` (the paper's minor tier) |
| `teamA`, `teamB` | team A is the team on blue side in game 1 |
| `blue_team`, `red_team`, `winner` | teams of the game; `winner` is 1 for blue, 2 for red |
| `a_blue`, `a_win`, `a_first_pick` | team A on blue, team A won, team A had first pick (missing where not recorded) |
| `elo_a`, `elo_b`, `elo_diff` | Elo ratings before game 1 of the series (K = 24, start 1500, 25% yearly regression to the mean) and their difference |
| `score`, `fmt` | final score and format (3 or 5; outside the paper's sample 2 for a best-of-two, missing where the format could not be established) |
| `in_sample`, `bo2_split`, `cs_has_bo2` | in the paper's sample; split classed as best-of-two; competition-season contains a 1-1 series |
| `own_rep`, `cross_rep` | a team re-picked its own champion in the series; any champion was picked twice |

## Layout

```
data/          match records, built sample, win ratios
src/           one script per stage, and the shared library lib.py (side selection, both tests, clustered errors, simulator)
out/           results.json (every number), tables/, fig/, simulation runs
FINDINGS.txt   plain-text summary of the results, written by src/findings.py
Makefile       one target per stage; make all runs every stage
```

## Credit

If you use the data files of this repository, credit Oracle's Elixir (Tim Sevenhuysen, [oracleselixir.com](https://oracleselixir.com)). Game statistics are the property of Riot Games, and any use of them must follow Riot Games' terms and policies. This repository was created under Riot Games' "Legal Jibber Jabber" policy using assets owned by Riot Games. Riot Games does not endorse or sponsor this project.
