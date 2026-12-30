# Hold Short: causal delay alerts for JFK, EWR and LGA

[![Tests](https://github.com/anshawasthisys/hold-short-alerts/actions/workflows/tests.yml/badge.svg)](https://github.com/anshawasthisys/hold-short-alerts/actions/workflows/tests.yml)

SkyBridge needs one decision per airport-hour: should extra ground crews be sent for the departure hour starting at `t`? This repository reproduces the original 100%-accurate notebook, audits why that result is an artefact, and rebuilds the pipeline using only information available before each hour starts.

The corrected out-of-time result is **F2 = 0.6898** at the 30% monthly alert budget, not 1.0000. The full audit is in [`AUDIT.md`](AUDIT.md); the executable evidence and saved outputs are in [`notebook.ipynb`](notebook.ipynb).

## Results at a glance

| Item | Value |
|---|---:|
| Original sign-off | accuracy 100%, F2 1.000 |
| Corrected F2, May-October out-of-time folds | **0.6898** |
| Recall / precision | 0.7000 / 0.6521 |
| Alerts used in validation | 2,762 / 9,214 (29.98%) |
| Logistic baseline F2 | 0.6806 |
| Final live predictions | 3,002 airport-hours |
| Live alerts | 900 (November 444/1,480; December 456/1,522) |

The original score was produced by fitting one copy of every case and scoring its identical second copy with one-nearest-neighbour. It also used settlement messages issued about an hour after the forecast hour. The replacement removes both shortcuts.

## What is in this repository

```
.
├── notebook.ipynb        # runnable analysis, saved outputs, plots and tests
├── AUDIT.md              # findings, proofs, fixes and residual risks
├── README.md             # this file
├── AI_USE.md             # AI assistance and verification
├── requirements.txt      # pinned Python dependencies
├── .github/workflows/    # GitHub Actions test workflow
├── roster.csv            # input: schedule / airport-hour table
├── messages.csv          # input: message snapshots
├── outcomes.csv          # input: archive labels only
├── Signoff.ipynb         # original starter notebook, unchanged
├── validation.csv        # May-October out-of-fold scores and alerts
├── predictions.csv       # November-December live scores and alerts
├── policy.json           # decision rule, features, model and metrics
├── figures/              # plots explaining the audit and validation
└── tests/
    └── test_invariants.py
```

Input files are included so a fresh clone is runnable. If using the original challenge download, place `roster.csv`, `messages.csv` and `outcomes.csv` in the repository root beside the notebook.

## Dependencies and setup

Python 3.9 or newer is required. The pinned environment is:

```text
numpy==1.26.4
pandas==2.2.2
scikit-learn==1.4.2
matplotlib==3.8.4
threadpoolctl==3.5.0
nbformat==5.10.4
nbclient==0.10.0
nbconvert==7.16.4
ipykernel==6.29.5
```

Set up on macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Reproduce the outputs

From the repository root, with the virtual environment active:

```bash
jupyter nbconvert --to notebook --execute notebook.ipynb --inplace \
  --ExecutePreprocessor.timeout=1200
```

Alternatively, open `notebook.ipynb` in Jupyter/VS Code and run all cells. The notebook first executes the original sign-off cells, then runs the audit, rebuild, nested validation, final fit and exports. It is deterministic with random state 2013. A laptop CPU is sufficient.

Run the independent output checks:

```bash
python -m unittest discover -s tests -v
```

The same command runs in GitHub Actions on every push and pull request via [`.github/workflows/tests.yml`](.github/workflows/tests.yml); the badge at the top shows the current result.

The seven tests re-check the monthly alert cap, case/airport-hour uniqueness, partition separation, labels, the reported F2, and that every submitted snapshot was actually the latest message with both clocks strictly before its case start (checked directly against `messages.csv`).

## Method

- **Unit of prediction:** one row per `case_id` / normalised airport-hour. Airports are stripped and upper-cased; kilometres are converted to miles; negative scheduled counts become missing.
- **Causal snapshot:** for each case, keep messages with `issued_utc < case_start_utc` **and** `received_utc < case_start_utc`; order by latest issue then latest receipt; deduplicate exact retries. One complete snapshot is selected. Missing values are never backfilled from other versions.
- **Sentinel handling:** delay values below -120 become missing; legitimate early-departure negatives remain valid. Missingness indicators are explicit.
- **Training scope:** January-October archive rows only (`partition == "archive"`, 14,801 rows). November-December live rows (3,002) have no labels and are used only for final scoring.
- **Validation:** nested rolling-origin by calendar month. Outer folds are May-October; each fold trains only on earlier months and selects its configuration only with earlier inner folds. No random split and no preprocessing fit on validation or live data.
- **Decision rule:** within each calendar month, rank `risk_score` descending and alert the top `floor(0.30 * n_airport_hours)`. The cap is enforced separately in each month and uses no labels.
- **Metric:** F2 = 5TP / (5TP + 4FN + FP), evaluated at the alert cap. Accuracy is not used as an operational objective.
- **Final model:** `HistGradientBoostingClassifier` (learning rate 0.03, 400 iterations, 15 leaves, minimum leaf size 30), selected by the inner rolling search, refit on all January-October archive rows.

## Output files

- **`validation.csv`** — 9,214 out-of-fold rows for May-October: `case_id`, local timestamp, airport, month, observed `delayed`, risk score, alert, snapshot age and the selected message clocks. January-April is the initial training window and therefore has no out-of-fold predictions.
- **`predictions.csv`** — 3,002 live rows for November-December: `case_id`, local timestamp, airport, month, risk score, alert, snapshot age and message clocks. No live label is present or claimed.
- **`policy.json`** — policy version, snapshot rule, 30% budget rule, training scope, feature lists, model parameters, validation metrics, outer-fold model choices and final alert counts.
- **`figures/`** — leakage/seasonality, monthly validation, F2-versus-budget and PR curves, and a missed-alert case study.

All figures and CSV outputs are regenerated by the notebook. The notebook's saved outputs are the ones produced by the pinned environment above.

## Important operating limits

Validation covers May-October 2013; November and December are unlabelled, so no live F2 is claimed. The 30% cap is a shared monthly quota across the three airports, not a per-airport quota. The data guide also notes that archived feeds include settlement traffic while live exports exclude it; this is a residual train/serve risk. See the final section of [`AUDIT.md`](AUDIT.md) for the full list of failure modes and monitoring recommendations.
