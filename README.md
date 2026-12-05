# Learning Options Trading Decisions from Analyst Forecasts with Deep Learning

This project tests whether **I/B/E/S analyst forecasts, options quotes, and
stock-market information improve trading decisions after costs**. It assembles
daily point-in-time features, builds option trade packages, simulates their
execution, and evaluates trade selection in accounts with finite cash and
position limits.

The main result is the **52-session defined-risk option portfolio with a
validation-selected stock overlay**. It earned **$37,622.89 net** on $100,000
from January 2022 through August 2025, a **37.62% cumulative return** with a
**1.30 annualized Sharpe ratio** and **7.62% marked drawdown**. The
highest-return configuration observed in the historical grid earned
**$38,794.03**. [Portfolio results][portfolio-results]

## Getting started

Use Python 3.12 and run commands from the repository root. For a new Windows
environment, create the virtual environment and install the project dependencies.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

- [config.project.json](config.project.json) sets the dataset, dates, costs,
  strategies, and model settings.
- [project.ipynb](project.ipynb) is the standalone research notebook. Select
  the `.venv` kernel and run its cells in order. Its Step 7 covers neural ranking,
  training-sample comparisons, and capital-cap robustness. Use the application
  command for the consolidated defined-risk and stock-overlay replay.
- [src/analyst_options/app.py](src/analyst_options/app.py) is the application
  entry point. `--help` lists the stages. `--verbose` adds per-file, per-month,
  and model-fit diagnostics.
- A fresh extract requires authorized WRDS access to I/B/E/S, OptionMetrics,
  and CRSP. Use [.env.example](.env.example) to set `WRDS_USERNAME` locally.
  Licensed data and generated research outputs are stored locally and excluded
  from Git.

### Replay the saved portfolio

With the active data, completed execution archive, and pinned ranking fit in
place, run Step 7 directly.

```powershell
.\.venv\Scripts\python.exe src/analyst_options/app.py sequence
```

This uses the saved ranking fit
`20261130T034155Z_4d2dad7c` and reconstructs its market-only snapshot model
from the training labels. The default compares **52-session option holds**
with **5- and 15-session stock overlays**, a **$2,000 stock order cap**, and
**two concurrent stock positions**. It writes a new dated run folder. [Pinned ranking fit][ranking-fit]

### Build or refresh the pipeline

```powershell
$projectPython = ".\.venv\Scripts\python.exe"
& $projectPython src/analyst_options/app.py data
& $projectPython src/analyst_options/app.py eda
& $projectPython src/analyst_options/app.py normalize
& $projectPython src/analyst_options/app.py candidates
& $projectPython src/analyst_options/app.py outcomes
& $projectPython src/analyst_options/app.py benchmarks
& $projectPython src/analyst_options/app.py sequence
```

Start at the first stage whose inputs changed. The extract, normalization,
candidate, and outcome builders reuse completed work when their settings and
input fingerprints match. Use a distinct `data.run_id` for a different
extract or a distinct `dataset_name` for a different derived scope. Set
`sequence.portfolio.source_run` to `null` to fit a new ranking study on
changed inputs.

## Data and evaluation windows

The current dataset is `us_equity_options_400_per_cohort_2000_2026`. Its
requested end date is November 24, 2026. The common extract ends on
**August 29, 2025**, the last available OptionMetrics date in the extraction
report. The first trading session is January 3, 2000.

The universe uses two dated cohorts of **400 issuers each**. Two hundred issuers
appear in both cohorts, yielding **600 distinct issuers**, **601 securities**,
and **800 membership rows**. The extract inventory lists **4,780 data files**,
including **4,765 option quote files** and **461,145,216 raw option rows**.
[Extract manifest][extract-manifest] · [Data audit][eda-report]

| Window | Dates | Use |
|---|---|---|
| Training | 2000-01-01 to 2018-12-31 | Fit the option models. Stock-overlay training starts in 2011. |
| Checkpoint and probability calibration | 2019-01-01 to 2020-05-15 | Choose the Step 7 ranking checkpoint and calibrate execution probabilities. |
| Portfolio validation, fold 1 | 2020-05-18 to 2020-11-30 | Compare trade policies and evaluate stock overlays. |
| Portfolio validation, fold 2 | 2020-12-01 to 2021-06-17 | Repeat the comparison on the next period. |
| Portfolio validation, fold 3 | 2021-06-18 to 2021-12-31 | Complete the validation comparison before the historical replay. |
| Historical replay | 2022-01-01 to 2025-08-29 | Measure the after-cost performance of frozen policies. |

Step 6 selects its entry gates using expanding validation years from
2019 through 2021. Step 7 uses the chronological subperiods above. The saved
historical replay has been examined during research. `benchmark.final_test_period`
is `null` and can be set to a later, disjoint period once all required sources
cover it. [Ranking and split metadata][ranking-fit]

## Pipeline steps

### 01. Acquire the raw data

Run `app.py data`. The downloader loads or creates the dated universe, retrieves
I/B/E/S EPS forecasts and actuals, CRSP stock prices and corporate actions,
OptionMetrics quotes, and SPX and VIX closes. It intersects the applicable
vendor coverage to find the usable sample and groups option downloads by quote
month. Existing completed parts are checked before a download is queued.

The raw extract lives under `data/raw/<run_id>/`. The audit directory contains
the source inventory, field definitions, and coverage. `data/universe.csv`
provides a readable universe reference. [Extract manifest][extract-manifest]

### 02. Audit the extract

Run `app.py eda`. The audit checks schemas, file inventories, row counts, date
coverage, duplicates, missing values, security links, and sampled quotes.
The retained audit reported **zero file and manifest integrity issues**.
Read the same report for coverage and missing-data diagnostics. [Data audit][eda-report]

### 03. Build the daily point-in-time dataset

Run `app.py normalize`. This step aligns securities and issuers using dated
links and builds a common trading calendar. The daily feature table combines
stock returns and volatility, analyst revisions and dispersion, earnings
timing and surprise features, implied volatility and its term structure,
and SPX and VIX context.

Forecast features require analyst information to be available before the
signal. EPS comparisons use compatible share-adjustment factors. Option
liquidity uses prior-session open interest. Normalized quote partitions are
organized by month and contract bucket.

The retained dataset contains **6,454 trading sessions**, **2,156,011 daily
feature rows**, and **461,131,603 normalized option quote rows** across
**308 months**. Its normalized Parquet files occupy about **35.26 GiB**.
[Normalization manifest][normalization-manifest]

### 04. Construct signed option packages

Run `app.py candidates`. The builder uses signal-day quotes and liquidity to
select legs for **37 option strategies**, including single options, verticals,
straddles, strangles, butterflies, iron condors, calendars, diagonals, and
stock-option combinations. The holding schedule uses observed trading sessions
and checks that the planned exit leaves room before the first expiry.

Maturity recipes specify days-to-expiry ranges and a target days to expiry.
The target helps rank eligible contracts for entry. Holding sessions specify
the planned time between entry and exit.

The archive covers signal dates from January 3, 2000 through August 27, 2025
and **1 through 58 holding sessions**. It contains **97,815,568 packages** and
**198,016,158 signed leg rows**. Candidate, leg, and recipe tables plus the
holding schedule occupy about **24.53 GiB**.
[Candidate manifest][candidate-manifest]

### 05. Simulate fills, costs, and exits

Run `app.py outcomes`. The simulator attempts next-session entry for the whole
package, applies fees and spread slippage, reserves opening capital, and
attempts to close at the scheduled holding horizon. It retries an unavailable
exit for up to **five additional trading sessions**. The archive records
canceled entries, quote-based exits, qualifying expiry settlements, and
unresolved exits separately.

| Execution setting | Saved value |
|---|---:|
| Option commission | $0.65 per contract per side |
| Extra option slippage | 0.25 × quoted bid–ask spread on each side, beyond the bid or ask |
| Stock execution | Bid or ask with zero additional slippage and zero per-share commission |
| Daily volume participation | 5% for options and 1% for stock |
| Short-stock borrow rate | 3% annualized |

| Archive outcome | Rows |
|---|---:|
| Entry canceled | 860,184,235 |
| Quote-based exit filled | 655,467,859 |
| Expiry intrinsic settlement | 9,404,794 |
| Unresolved exit | 112,062,845 |
| **Total** | **1,637,119,733** |

An unresolved exit keeps committed capital and a missing realized P&L in
the label archive. The model replays apply their documented loss treatment.
The **16.05 GiB** outcome archive stores one label per candidate and holding
period, with monthly checkpoints. [Execution manifest][execution-manifest]

### 06. Benchmark trade selection

Run `app.py benchmarks`. The option study uses long calls, long puts, and
long straddles. It compares analyst revision and agreement rules, a
tightest-spread rule, ridge regression, gradient boosting, and two neural
models. One neural model uses market features. The other adds analyst
features. A long-stock ridge model and cash provide additional controls.

The benchmark tests fixed holds of **1, 3, 5, 15, 30, and 45 sessions** and a
variable horizon selected at entry. It reports one-position and portfolio
accounts with **$100,000** starting cash and a **$2,000** position cap.
[Benchmark settings and gates][benchmark-manifest]

### 07. Fit the ranking models and replay the portfolio

Run `app.py sequence`. A fresh fit compares snapshot MLP and temporal
convolutional network (TCN) models with market-only and analyst-plus-market
features. The study varies candidate sampling, ranking objectives, and
capital caps. Ranking accounts use forecast fill and exit probabilities,
after-cost return, and forecast time in the position. Candidates can be
screened out in favor of cash.

The default replay has three portfolio components.

1. **Original option guard.** The saved market-only snapshot model scores
   candidates, applies liquidity and execution quality checks, and ranks
   trades by forecast return per dollar and per funded session.
2. **Defined-risk option guard.** The same ranking then restricts the eligible
   packages to the defined-risk strategy list. It can take a lower-ranked
   eligible package when a trade is screened out.
3. **Stock overlay.** The overlay starts with point-in-time alerts for
   expected earnings releases. It compares stock rankings based on implied
   volatility, analyst agreement, and estimated trading costs. The rolling
   threshold uses prior analyst-agreement frequency. Option and stock
   orders share cash, issuer limits, and position limits. Options submit
   first.

The combined account admits up to ten open positions and three orders per
signal date. The option guard limits a position to 5% of account capital,
subject to a $20,000 absolute cap, and limits total reserved capital to 25%.
The stock overlay uses its separate per-order budget and slot limit.

Validation chooses the stock overlay before the historical replay. A rule
must beat its comparison policies in a majority of folds, meet the minimum
stock-fill count, and stay within the drawdown tolerance.
[Overlay validation][overlay-selection] · [Guard comparison][guard-comparison]

## Historical results

### Step 6 benchmarks

The primary five-session benchmark produced the following cumulative net
P&L on $100,000 between January 2022 and August 2025.

| Model or rule | One position | Portfolio |
|---|---:|---:|
| Analyst revision | −$5,883.30 | −$67,456.55 |
| Analyst agreement | −$10,275.75 | −$63,212.30 |
| Tightest option spread | −$7,161.30 | −$47,160.70 |
| Option ridge | −$28,674.10 | −$99,995.15 |
| Gradient boosting | −$2,477.60 | −$38,465.25 |
| Market-only neural options | −$2,422.55 | −$20,009.60 |
| Analyst-plus-market neural options | −$3,464.25 | −$47,504.90 |
| Stock ridge | −$405.97 | **+$8,193.98** |
| Cash | $0.00 | $0.00 |

The strongest historical Step 6 portfolio held for **30 sessions**. The
analyst-plus-market neural model earned **+12.24%**, compared with **+2.05%**
for the matching market-only neural model and **+11.28%** for the stock ridge
portfolio. The strongest one-position result was the 30-session option ridge
at **+7.17%** on 28 fills. These are historical grid results.
[Full benchmark results][benchmark-results]

### Step 7 portfolio

The table uses **52-session planned option holds**. Return is cumulative on
initial capital. Drawdown measures the largest peak-to-trough decline in
daily equity marked using estimated liquidation values. Sharpe uses daily
marked returns, 252 annual trading sessions, and a zero risk-free rate.

| Portfolio | Net P&L | Cumulative return | Annualized Sharpe | Marked drawdown | Fills |
|---|---:|---:|---:|---:|---:|
| Original options guard | +$32,461.24 | +32.46% | 1.03 | 10.53% | 115 |
| Defined-risk options only | +$37,005.20 | +37.01% | 1.27 | 7.69% | 80 |
| Defined-risk options + validation-selected 15-session stock overlay | +$37,622.89 | +37.62% | 1.30 | 7.62% | 109 |
| Defined-risk options + historical-leading 5-session stock overlay | **+$38,794.03** | **+38.79%** | **1.32** | **7.56%** | 137 |

The validation-selected overlay produced about **9.14% annualized compound
return** over the replay. The historical leader produced about **9.39%**.
All four historical reference accounts in the focused run matched their
saved P&L, fills, drawdown, and Sharpe. [Portfolio results][portfolio-results] · [Reference checks][reference-reproduction]

| Calendar year | Validation-selected overlay | Historical-leading overlay |
|---|---:|---:|
| 2022 | −2.08% | −2.64% |
| 2023 | +27.77% | +26.99% |
| 2024 | +5.98% | +7.94% |
| 2025 through August 29 | +3.79% | +4.01% |

These are marked calendar-year returns. Daily marked equity carries open
positions into the next year. [Annual return report][annual-returns]

### What drove the results

- **The risk guard drove the largest improvement.** It added **$4,543.95**
  to the original 52-session options portfolio and reduced marked drawdown
  by **2.84 percentage points**. [Guard comparison][guard-comparison]
- **The validation-selected overlay provided a smaller increment.** Its
  33 stock fills earned **$1,380.00**, and four displaced option fills cost
  **$762.30** in foregone P&L, giving a **$617.70** combined lift. It beat
  defined-risk options in two of three validation folds. [Overlay validation][overlay-validation] · [Historical attribution][overlay-comparison]
- **The historical-leading overlay preserved all 80 option fills.** Its
  57 stock fills added **$1,788.84**. The paired 95% block-bootstrap intervals
  for weekly gains included zero for both overlays. The five largest winners
  accounted for about **85%** of the validation-selected portfolio's net profit.
  [Paired comparisons][paired-effects] · [Portfolio results][portfolio-results]
- **The analyst contribution varied by horizon.** The analyst-plus-market
  neural benchmark led the market-only neural model at 30 sessions and
  trailed it at five sessions. The final option model uses market features.
  Analyst information enters the stock comparison and the rolling overlay
  threshold through prior agreement. The full-grid run's validation-selected
  variable-hold combination returned **−10.73%**. [Benchmark results][benchmark-results] · [Full-grid results][full-grid-results]

## Configuration and artifacts

The portfolio outputs live under
`outputs/shared/model_experiments/<run_id>/sequence_models/<run>/portfolio/`.

| Report | Purpose |
|---|---|
| `historical_test/standouts.csv` | Historical leaders and validation choices in separate rows |
| `historical_test/reference_reproduction.csv` | Verification against the saved results for matching inputs and settings |
| `defined_risk/historical_test/primary_comparison.csv` | Original and defined-risk options portfolios |
| `stock_overlay/validation/selection.csv` | Overlay choices made before the historical replay |
| `stock_overlay/historical_test/comparison.csv` | Stock P&L and changes in option fills and P&L |
| `stock_overlay/historical_test/daily_equity.parquet` | Realized and marked daily equity by account |

Each completed run writes `sequence_models.json`. For a replay-only run,
`portfolio.ranking_source` points to the fit and training labels. The
completed full-grid replay and focused replay are available locally for
comparison. [Full-grid results][full-grid-results] · [Focused results][portfolio-results]

To widen the study in [config.project.json](config.project.json):

- Set `sequence.portfolio.defined_risk.holding_sessions` to `"all"` to
  replay all fixed option holds and the variable hold.
- Set `sequence.portfolio.stock_overlay.option_holding_sessions` to
  `[52, "variable"]` for both stock-overlay comparisons.
- Within `sequence.portfolio.stock_overlay`, use `[5, 15, 26]` for
  `stock_holding_sessions`, `[1000, 2000]` for `stock_position_budgets`, and
  `[1, 2]` for `stock_position_limits` to restore the wider stock grid.
- Set `sequence.portfolio.source_run` to `null` for a new model fit and
  ranking study. A pinned fit uses its saved ranking settings and periods.

[extract-manifest]: outputs/shared/data_audits/us_equity_options_400_per_cohort_2000_2026/extraction.json
[eda-report]: outputs/shared/data_audits/us_equity_options_400_per_cohort_2000_2026/eda.json
[normalization-manifest]: data/processed/us_equity_options_400_per_cohort_2000_2026/daily/normalization.json
[candidate-manifest]: data/processed/us_equity_options_400_per_cohort_2000_2026/daily/trade_candidates/candidates.json
[execution-manifest]: data/processed/us_equity_options_400_per_cohort_2000_2026/daily/trade_candidates/trade_outcomes/outcomes.json
[benchmark-manifest]: outputs/shared/benchmarks/us_equity_options_400_per_cohort_2000_2026/trade_benchmarks/20261129T040630Z_97706fb3/benchmark.json
[benchmark-results]: outputs/shared/benchmarks/us_equity_options_400_per_cohort_2000_2026/trade_benchmarks/20261129T040630Z_97706fb3/historical_test/summary.csv
[ranking-fit]: outputs/shared/model_experiments/us_equity_options_400_per_cohort_2000_2026/sequence_models/20261130T034155Z_4d2dad7c/sequence_models.json
[portfolio-results]: outputs/shared/model_experiments/us_equity_options_400_per_cohort_2000_2026/sequence_models/20261204T021618Z_285758d9/portfolio/historical_test/standouts.csv
[reference-reproduction]: outputs/shared/model_experiments/us_equity_options_400_per_cohort_2000_2026/sequence_models/20261204T021618Z_285758d9/portfolio/historical_test/reference_reproduction.csv
[guard-comparison]: outputs/shared/model_experiments/us_equity_options_400_per_cohort_2000_2026/sequence_models/20261204T021618Z_285758d9/portfolio/defined_risk/historical_test/primary_comparison.csv
[overlay-selection]: outputs/shared/model_experiments/us_equity_options_400_per_cohort_2000_2026/sequence_models/20261204T021618Z_285758d9/portfolio/stock_overlay/validation/selection.csv
[overlay-validation]: outputs/shared/model_experiments/us_equity_options_400_per_cohort_2000_2026/sequence_models/20261204T021618Z_285758d9/portfolio/stock_overlay/validation/fold_comparison.csv
[overlay-comparison]: outputs/shared/model_experiments/us_equity_options_400_per_cohort_2000_2026/sequence_models/20261204T021618Z_285758d9/portfolio/stock_overlay/historical_test/comparison.csv
[annual-returns]: outputs/shared/model_experiments/us_equity_options_400_per_cohort_2000_2026/sequence_models/20261204T021618Z_285758d9/portfolio/stock_overlay/historical_test/annual_returns.csv
[paired-effects]: outputs/shared/model_experiments/us_equity_options_400_per_cohort_2000_2026/sequence_models/20261204T021618Z_285758d9/portfolio/stock_overlay/historical_test/paired_effects.csv
[full-grid-results]: outputs/shared/model_experiments/us_equity_options_400_per_cohort_2000_2026/sequence_models/20261204T012036Z_3ba9446a/portfolio/historical_test/standouts.csv
