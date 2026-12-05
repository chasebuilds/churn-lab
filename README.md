# churn-lab

Customer churn scoring from an event log, with the models written from scratch in the Python standard library.

This is a portfolio project. It runs on synthetic data only: a seeded generator builds customers whose churn follows a known formula, so every step (features, models, calibration, leakage checks) can be checked against the truth.

![Overview, light theme](docs/overview-light.png)

| Dark theme | Calibration | Lift and gains |
|---|---|---|
| ![Overview, dark theme](docs/overview-dark.png) | ![Reliability curve](docs/calibration.png) | ![Cumulative gains and lift](docs/lift.png) |

More views: [recovered drivers](docs/drivers-dark.png), [leakage check](docs/leakage.png). The full report is one self-contained file: [docs/example-report.html](docs/example-report.html) (download and open it; no network needed).

## What it does

- **Synthetic generator.** Seeded customers with a plan, a region, a daily usage rate that may start to decline, support tickets, monthly billing with failed payments, and churn drawn every 30 days from a documented logistic formula plus per-customer noise. Same seed, same bytes.
- **Leakage traps on purpose.** The customer export carries `cancellation_reason`, `last_activity_date` and `winback_emails_sent`, all filled in after the outcome. The event log carries `cancellation` and `winback_email` events that only exist because a customer left.
- **Point-in-time features.** Snapshots every 30 days. A snapshot is taken at 00:00 on its date, so only events dated strictly before it are read. Recency, frequency and trend over 30 and 60 day windows, tenure and plan. A test injects events on and after the snapshot date and checks that no feature moves.
- **Models from scratch.** L2-regularized logistic regression fit by Newton's method (IRLS) on standardized features, reported back on the raw scale. Gradient-boosted decision stumps on logistic loss with Newton leaf values, histogram splits and seeded row subsampling. A constant base-rate model as the floor.
- **Evaluation.** Time-based split (fit on early snapshots, calibrate on the next one, test on the last three). Rank-based ROC AUC with ties, PR AUC (average precision), log loss, Brier score, ECE, reliability table and curve, Platt or isotonic calibration, lift and cumulative gains by decile, cost-based threshold choice, coefficient and importance tables against the true drivers.
- **Leakage checker.** Future-dated columns, target-derived columns (categorical purity or near-perfect single-feature AUC), suspiciously high single-feature AUC, suspicious names, post-outcome event types, and a point-in-time recheck that recomputes sample rows from an event log cut at the snapshot. Each finding comes with its reasons.
- **Output formats.** Text, CSV, JSON, Markdown, and a self-contained HTML report (frosted-glass layout, light and dark themes with a toggle, inline SVG charts, respects `prefers-reduced-motion`).

## Install and run

Python 3.11 or newer. No runtime dependencies.

```bash
pip install -e ".[dev]"
churn-lab demo --out demo-out        # about 5 seconds; writes data, models and reports
```

The demo writes `customers.csv`, `events.csv`, `truth.json`, `features.csv`, `model_lr.json`, `model_gbm.json` and `report.{html,md,json,csv,txt}`.

Step by step:

```bash
churn-lab generate --customers 2000 --periods 12 --seed 7 --out data
churn-lab features --events data/events.csv --customers data/customers.csv --truth data/truth.json --out features.csv
churn-lab train    --features features.csv --model lr  --calibration platt    --out lr.json
churn-lab train    --features features.csv --model gbm --calibration isotonic --rounds 120 --out gbm.json
churn-lab evaluate --features features.csv --model lr.json --truth data/truth.json --format html --out report.html
churn-lab score    --features features.csv --model lr.json --out scores.csv
churn-lab leakage  --events data/events.csv --customers data/customers.csv --truth data/truth.json --strict
```

| Command | Does | Formats |
|---|---|---|
| `generate` | writes `customers.csv`, `events.csv`, `truth.json` | text, json summary |
| `features` | point-in-time feature table, one row per eligible customer and snapshot | CSV |
| `train` | fits on snapshots before `--test-from` (default: third-last snapshot); with calibration on, the last training snapshot is held out to fit the calibrator | model JSON |
| `evaluate` | scores the test snapshots | text, md, json, csv, html |
| `score` | ranks rows, adds calibrated probability and an `offer` flag at the break-even threshold | csv, json |
| `leakage` | checks a feature table (or builds one joined with every customer column) and the event log; `--strict` exits 2 on a failure | text, md, json, csv |
| `demo` | everything above, end to end | text (plus all report files) |

Cost settings for `evaluate`, `score` and `demo`: `--offer-cost` (default 10), `--saved-value` (200), `--save-rate` (0.3).

## Ground truth

For an active customer with at least 60 days of tenure, at each snapshot:

```
logit P(churn in the next 30 days) = -2.8
    - 1.4   * usage_trend            (logins last 30d vs the 30d before, in [-1, 1])
    - 0.03  * logins_30d
    + 0.025 * days_since_last_login  (capped at 90)
    + 0.30  * tickets_60d
    + 0.80  * failed_payments_60d
    + 0.50  * plan_basic
    - 0.60  * plan_enterprise
    - 0.035 * tenure_months
    + u,    u ~ Normal(0, 0.25) per customer, never observed
```

The generator computes these features from the events it has simulated so far, with the same function the feature builder later applies to the CSV, so the true coefficients live on the builder's feature scale. `logins_prev_30d`, `tickets_30d` and `days_since_last_ticket` are built too but have a true coefficient of 0.

## Demo results (seed 7, 2,000 customers, 12 snapshots)

12,227 customer-snapshots; test = the last three snapshots (from 2024-09-27): 3,138 rows, 269 churners, base rate 8.6%.

| Model (test) | ROC AUC | PR AUC | Log loss | Brier raw | Brier calibrated | Top-decile lift |
|---|---|---|---|---|---|---|
| constant (base rate) | 0.500 | 0.086 | 0.2925 | 0.0784 | 0.0784 | 0.93 |
| logistic + Platt | 0.807 | 0.385 | 0.2348 | 0.0648 | 0.0649 | 4.42 |
| boosted stumps + isotonic | 0.807 | 0.365 | 0.2619 | 0.0662 | 0.0670 | 4.27 |

- **Calibration did not help here.** The logistic model is the right shape for this data, so its raw probabilities were already calibrated (ECE 0.009) and Platt scaling moved Brier from 0.0648 to 0.0649. Isotonic regression fit on one snapshot (about 1,000 rows, under 100 churners) made the boosted model slightly worse. The test suite shows the other case: on an underconfident model (heavy L2) and on deliberately overconfident scores, calibration lowers Brier on held-out rows.
- **Lift.** The top 10% of scores hold 44% of churners (119 of 314 rows churned, 4.42 times the average rate).
- **Threshold.** With an offer cost of 10, a save rate of 0.3 and a saved value of 200, an offer pays when calibrated p > 10 / (0.3 x 200) = 0.167. That rule was fixed before looking at the test set: 459 offers, 144 churners reached, expected profit 4,050. The best threshold in hindsight (0.14) would have made 4,110; offering to everyone loses 15,240.

### Recovered vs true coefficients (logistic regression, raw feature scale, all 11 features)

| Feature | Recovered | True |
|---|---|---|
| usage_trend | -1.503 | -1.400 |
| failed_payments_60d | +0.721 | +0.800 |
| plan_basic | +0.585 | +0.500 |
| plan_enterprise | -0.517 | -0.600 |
| tickets_60d | +0.240 | +0.300 |
| days_since_last_login | +0.023 | +0.025 |
| logins_30d | -0.018 | -0.030 |
| tenure_months | -0.062 | -0.035 |
| logins_prev_30d | -0.007 | 0 |
| tickets_30d | +0.037 | 0 |
| days_since_last_ticket | -0.001 | 0 |
| intercept | -2.496 | -2.800 |

Every true driver comes back with the right sign, and six of eight land within 35% of the true value. Two do not:

- `tenure_months` comes back almost twice as strong. That is selection, not a bug: the unobserved frailty `u` makes frail customers leave early, so long-tenure survivors are less frail than average and tenure soaks up part of the frailty effect.
- `logins_30d` is shrunk toward 0 because it shares information with `logins_prev_30d` and `usage_trend` (the trend is built from both login counts).

### Leakage check on the demo data

The demo joins the feature table with every customer column (the way a rushed analysis might) and runs the checker:

| Column | Status | Why |
|---|---|---|
| cancellation_reason | fail | target-derived: its categories split churners from non-churners 100% cleanly |
| last_activity_date | fail | future-dated: 12,160 of 12,227 rows hold a date on or after the snapshot date |
| winback_emails_sent | fail | target-derived: single-feature AUC 0.995 inside snapshot 2024-10-27 |
| all 11 real features and `region` | ok | highest single-feature AUC 0.756 (`logins_30d`) |

Event types `cancellation` (1,038 events) and `winback_email` (2,906) fail: every one falls on or after the customer's churn date. The point-in-time recheck recomputed 300 rows from an event log cut at each snapshot: 0 mismatches.

Scores are computed per snapshot as well as pooled, and the worst snapshot is reported. A column filled in at export time is nearly perfect at the snapshot closest to the export, and can look weaker when all snapshots are pooled because a customer who churns later shows up with label 0 in earlier snapshots.

## Evaluation / limits

- **One author on both sides.** The data generator and the models were written by the same person, and the generator draws churn from a logistic formula over exactly the features the builder produces. Recovering the drivers shows the method works on data built to fit it. It says nothing about accuracy on real churn, where the true process is unknown, nonlinear and drifting.
- **Event dates are taken as true.** Real logs have late-arriving rows, backfills and changing definitions; point-in-time correctness here assumes an event's date is when it became known.
- **The cost model is a sketch:** one offer price, one save rate, no offer fatigue, and no extra cost when a customer who was never going to leave takes the offer.
- **The leakage checker finds the leaks it was designed around.** A subtle leak that only nudges AUC (say from 0.75 to 0.82) passes it. The thresholds (AUC 0.9 warn, 0.99 or 95% purity fail) are judgment calls.
- **Small calibration set.** The calibrator sees one snapshot, so isotonic regression can overfit; the demo shows it.
- **Pure Python speed.** Fine for tens of thousands of rows (the demo trains in under 2 seconds), not for millions.

## Development

```bash
pip install -e ".[dev]"
ruff check .
pytest -q
python scripts/screenshots.py --report docs/example-report.html --out docs --profile <throwaway dir>
```

The tests check metrics against hand-computed examples (AUC with ties, average precision, log loss, Brier, ECE, deciles), coefficient recovery on a synthetic logistic set, boosting against a constant baseline, calibration gains on miscalibrated scores, point-in-time correctness with injected future events, that every leakage trap fails while clean features pass, determinism by seed, every CLI command, a self-contained HTML report, and a repository scan for one forbidden character. No numpy or scikit-learn anywhere, including tests.

CI runs ruff and pytest on Ubuntu and Windows with Python 3.11 and 3.14.

## Package name

The PyPI JSON endpoint for `churn-lab` (https://pypi.org/pypi/churn-lab/json) returned 404 Not Found when checked on 2026-12-05, so the distribution name is `churn-lab`. Nothing has been published.

## Related projects

- [cohort-lab](https://github.com/chasebuilds/cohort-lab): customer retention cohorts and CLV
- [ab-stats](https://github.com/chasebuilds/ab-stats): A/B test planning and analysis
- [nps-text](https://github.com/chasebuilds/nps-text): NPS and survey comment analyzer

## License

MIT, copyright chasebuilds. See [LICENSE](LICENSE).
