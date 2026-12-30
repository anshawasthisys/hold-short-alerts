# Audit: why the sign-off said 100%, and what the replacement supports

## Bottom line

The original **100% is not a forecast**. It is an exact-identity lookup: the notebook creates two copies of every case, trains the local copy, and scores the identical network copy with one-nearest-neighbour. Of 14,801 QA rows, all 14,801 have the same row position and the same case on the training side. The top-neighbour distance is therefore zero and the model retrieves the row's own label.

There was a second, independent problem. For **all 14,801 archive cases**, the message chosen by the original ledger was the settlement snapshot: **issued 61 minutes after the case starts** (one minute after the forecast hour ends) and received 67 minutes after. The original model was trained and "validated" on outcomes that had already happened.

The replacement is deliberately less impressive and more useful. On six out-of-time monthly folds (May-October, 9,214 airport-hours), with a separate 30% monthly alert budget, it achieves:

| Metric | Result |
|---|---:|
| F2 | **0.6898** |
| Recall | 0.7000 |
| Precision | 0.6521 |
| PR-AUC | 0.8435 |
| Alerts | 2,762 / 9,214 (29.98%) |
| Logistic baseline F2 | 0.6806 |

That is the number Maya should plan around, not 1.0000.

## What was reproduced

`Signoff.ipynb` was left unchanged. Its cells were copied into `notebook.ipynb` and executed in a pinned Python 3.9 environment. The original exhibit still reproduces exactly:

- 14,801 archive cases;
- 27 complete input signals after the original preprocessing;
- accuracy 100.00%, recall 100.00%, F2 1.0000, alert share 27.96%.

The original QA alert share, 27.96%, is essentially the archive delayed rate (4,138 / 14,801). That is the first hint that the result is label replication rather than a 30%-budget policy.

## Root cause 1: the QA set is a copy of the training set

The original code does this:

```python
desk = pd.DataFrame({
    "case_id": frame.case_id, "position": np.arange(len(frame)),
    "local": frame.airport, "network": "NYC"
})
stream = desk.melt(...)
fit_rows = stream.query("desk == 'local'").position
qa_rows = stream.query("desk == 'network'").position
```

Every case contributes two rows. `fit_rows` is always the local copy; `qa_rows` is always the identical network copy. There is no case-disjoint split at all. `KNeighborsClassifier(n_neighbors=1)` then finds an exact feature-vector twin in the fit set and returns its label.

Proof in `notebook.ipynb`:

- fit rows = QA rows = **14,801**;
- distinct cases fitted = distinct cases scored = **14,801**;
- intersection of row positions = **14,801**;
- every case is on both sides.

Counterfactuals using the same leaky features make the difference visible:

| Experiment | Accuracy | Recall | F2 | Alert share |
|---|---:|---:|---:|---:|
| Original local-fit / network-QA KNN | 1.0000 | 1.0000 | 1.0000 | 0.2796 |
| One row per case, random 70/30 KNN | 0.8442 | 0.6672 | 0.6829 | 0.2504 |
| One row per case, train Jan-Sep, test October KNN | 0.9044 | 0.5343 | 0.5578 | 0.1047 |

The random split still has duplicate-like neighbour proximity and future message features; even so, accuracy drops from 100%. The chronological October split drops F2 to 0.558. There is no honest reading of the original 1.000.

## Root cause 2: decision-time leakage in messages

The data guide's contract is precise: at the bell, take the latest snapshot whose **issued and received clocks are both strictly before** the case starts; break issued ties by latest receipt. The original code used:

```python
ledger = updates.sort_values("issued").drop_duplicates("case_id", keep="last")
```

It ignores the case start, the receipt clock and the strict inequality. In this data that is catastrophic:

| Scope | Cases | Invalid at cutoff | Selected-message offset from case start |
|---|---:|---:|---:|
| Archive (the original training rows) | 14,801 | **14,801** | issued **+61 min**, received **+67 min** |
| Live (not used by original model) | 3,002 | 1,688 | issued median -4 min; receipt often at/after start |
| All cases | 17,803 | 16,489 | — |

For every archive case, the original ledger used the settlement revision issued after the forecast hour ended. The causal selector has a valid earlier snapshot for all 17,803 cases: 25,507 candidate transmissions survive both cutoffs, and the selected snapshot is 4-12 minutes before the case start. Missing fields in that chosen snapshot are left missing; they are not backfilled from later versions.

The leakage is also visible in feature distributions. For delayed archive cases, mean `pressure` is 37.7 in the globally-latest (post-start) snapshot but 25.7 in the causal snapshot. The original model's "signal" includes the settlement revision it is supposed to predict.

## Other audit findings

| Finding | Evidence | Consequence | Fix |
|---|---|---|---|
| Padded/mixed-case airports | 960 rows use ` jfk `, ` ewr ` or ` lga `; six raw levels instead of three | Station identity is split and aliases lose pooling | Strip and upper-case before anything else |
| Mixed distance units | 13,407 miles, 4,396 kilometres | Raw distance is not comparable | Convert kilometres to miles (`/ 1.609344`) |
| Negative scheduled counts | 440 roster rows; 370 original `volume` values are negative | Unavailable counts treated as negative demand | Replace negative count values with missing |
| Missing is not zero | 519 missing `late_share_last_3h`, 1,031 missing `flights_overdue`; 836 `delay_last_1h` values below -120 | Global median fill hides unavailable sensors and treats a sentinel as delay | Missing flags; only values below -120 are sentinels; legitimate early-departure negatives are retained |
| Rolling feature is not a time series | Previous row is another airport in 87.1% of rows and has the same timestamp in 63.5% | "Previous four rows" is largely other airports in the same hour, not previous hours at this airport | Remove cross-row rolling; use row-local snapshot fields and safe ratios |
| Preprocessing fitted on all data | Median and `StandardScaler` fitted on all 14,801 rows before the local/network split | Validation statistics leak into training | Fit imputer/encoder/scaler inside every training fold |
| Temporal drift is large | Monthly delay rates: Jan 24.7%, Jun 39.6%, Jul 45.3%, Sep 12.6%, Oct 13.3% | Random splits mix easier/harder months; a 30% budget has very different precision by month | Rolling-origin validation by month |
| Objective mismatch | Original reports accuracy and an unconstrained threshold at 0.5 | Accuracy rewards the majority class; 27.96% alert share is not a crew-capacity policy | Evaluate F2 at the 30% monthly cap |
| No live output | Notebook stops at archive QA | November-December had no predictions or policy | Fit January-October, predict live, write files |

`notebook.ipynb` contains the table-level evidence for every row above, not just this summary.

## What changed after each fix

| Fix | Before | After | What it changed |
|---|---|---|---|
| Case-disjoint evaluation | Two copies per case; fit contains the QA row | One row per case; only earlier months train a fold | Removed exact twin lookup; random/chronological KNN counterfactuals collapse from 1.000 |
| Point-in-time snapshot | Globally latest archive message, issued +61 min | Latest message with both clocks strictly before start; tie by receipt | Every scored row now uses information available 4-12 minutes before the bell; post-start settlement excluded |
| Normalisation and sentinel handling | Six airport levels, mixed units, negative counts, sentinel delays | Three airports, miles, missing counts, delay sentinel masking | Avoids false station splits, unit distortion and treating unavailable counts as negative traffic |
| Explicit missingness | One global median fill | Ten missingness flags; median learned from training rows only; no backfill across versions | Preserves "unavailable" as information and removes full-data imputation leakage |
| Causal derived features | `pressure.rolling(4).mean()` across rows | Row-local ratios and pressure/delay differences | No previous-row assumption; previous row need not be a previous hour |
| Fold-contained preprocessing | Scaler/median on all archive rows | ColumnTransformer fitted inside each training fold | No validation statistics enter training |
| Validation design | Single random-ish desk split | Nested rolling-origin, outer May-October; inner selection only on earlier months | Tests both model fitting and model-selection procedure out of time |
| Budgeted decision rule | Threshold 0.5, accuracy target | Top `floor(0.30 * n)` scores per calendar month, labels never used | Every month uses exactly its allowed quota or less; evaluation is F2, not accuracy |
| Final step | None | Retrain all January-October archive rows; score 3,002 live rows | Produces `predictions.csv`, `validation.csv` and `policy.json` |

The final fitted configuration is `HistGradientBoostingClassifier` with learning rate 0.03, 400 iterations, 15 maximum leaves, minimum leaf size 30 and no L2 regularisation. It was selected by the inner rolling-origin search on all archive months; it was also selected inside every outer fold.

## Validation details and results

### Design

- **Period:** calendar month, as stated in `policy.json`.
- **Outer folds:** May, June, July, August, September, October. A fold for month `v` trains only on months before `v`.
- **Model selection:** inside each training window, an inner rolling-origin search compares five candidates (one regularised logistic model and four gradient-boosted configurations). The outer month is never used for fitting, imputation, encoding, scaling or choosing the model.
- **Decision rule:** rank that month's risk scores descending, break ties by `case_id`, alert the first `floor(0.30 * n)` rows. No labels participate.
- **Final fit:** select the configuration by the same inner procedure over January-October, then refit on all 14,801 archive rows.
- **Live:** 3,002 November-December rows, no labels used.

### Per-month results

| Month | Rows | Delayed | Alerts | Alert share | Precision | Recall | F2 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| May | 1,557 | 463 | 467 | 29.99% | 0.7302 | 0.7365 | 0.7352 |
| Jun | 1,516 | 601 | 454 | 29.95% | 0.8965 | 0.6772 | 0.7120 |
| Jul | 1,568 | 711 | 470 | 29.97% | 0.9234 | 0.6104 | 0.6548 |
| Aug | 1,545 | 406 | 463 | 29.97% | 0.6371 | 0.7266 | 0.7068 |
| Sep | 1,491 | 188 | 447 | 29.98% | 0.3535 | 0.8404 | 0.6589 |
| Oct | 1,537 | 204 | 461 | 29.99% | 0.3601 | 0.8137 | 0.6500 |
| **Pooled** | **9,214** | **2,573** | **2,762** | **29.98%** | **0.6521** | **0.7000** | **0.6898** |

`F2 = 5TP / (5TP + 4FN + FP)`, so a missed delayed hour costs four times as much as a false alarm in the denominator. The model catches 1,801 of 2,573 delayed hours and misses 772.

The seasonal pattern is the main story:

- In June and July, delayed hours are 40-45% of the month, so the 30% quota is mostly true positives (precision 0.90-0.92); recall is lower because the quota is smaller than the positive count.
- In September and October, only 12.6-13.3% of hours are delayed. The quota still has to be spent or can be used, so precision falls to about 0.35, while recall rises to 0.81-0.84. F2 stays in its narrow 0.65-0.74 band across very different months.
- The F2-versus-budget curve is still rising at 30%; the cap is binding. Do not interpret the score as evidence that more alerts would be free.

The non-nested logistic baseline gets F2 0.6806, recall 0.6906 and precision 0.6434 on the same folds. The boosted model's edge is modest, which is healthy: this is not a problem where a complex model should be unquestioned.

### Missed alerts

There are 772 false negatives. Their mean causal `pressure` is 7.4 versus 36.3 for caught delayed hours; mean `delay_last_1h` is 7.6 versus 39.3. Misses are concentrated in the low-prevalence months and are not solved by a better threshold: the quota has to be allocated somewhere.

One concrete missed alert, `H004137` (LGA, 2013-07-07 18:00), had `pressure` 9.45 before the cutoff, score 0.49, and no alert. A message issued 61 minutes later shows pressure 95.67. That settlement message is useful for after-the-fact diagnosis, but it was unavailable at 18:00 and is excluded from the model. The case study is shown in Figure 4.

## Where the model could still fail

1. **Live month shift.** November and December are unlabelled and have different seasonality. The model's mean live risk is 0.153 in November but 0.390 in December; that is a signal to monitor, not a performance estimate. Holiday schedules and winter operations may behave differently from January-October.
2. **Archive/live feed difference.** The data guide says archived feeds include settlement traffic while live exports exclude it. Rolling validation is on archived feeds. Even with causal cutoffs, the production feed may have different missingness, pressure revisions or reporting delays; I cannot verify that without live labels.
3. **Unmodelled causes.** Weather, runway configuration, ATC restrictions, de-icing, crew availability and gate conflicts are absent. A sudden weather or staffing shock can produce delay with only small pre-hour pressure.
4. **Missing telemetry.** `flights_overdue` and `late_share_last_3h` have explicit gaps. The model uses missingness flags, but if live missingness changes systematically, those flags may shift meaning.
5. **The 30% budget is a monthly ranking, not a fixed probability.** It optimises relative risk within each month. It is not a per-airport quota: in the final live months, December alerts are concentrated at EWR (213 of 510 airport-hours) versus JFK (125 of 537) and LGA (118 of 475). If Maya allocates crews per airport rather than from a shared pool, `policy.json` must be changed to per-airport quotas.
6. **Precision in quiet months.** At 30% of hours alerted in September-October, roughly two-thirds of alerts are false alarms. That is the cost of a fixed capacity that is larger than the positive rate; F2 rewards the high recall, but operations must tolerate the false alarms.
7. **Temporal drift and retraining.** The model is trained on one year of 2013 archive data. It has no online learning. Monitor monthly alert share, missingness rates, score distribution, and realised precision/recall as labels arrive, then retrain on a rolling window.
8. **Label aggregation.** `delayed` is an airport-hour mean at or above 15 minutes, not an individual flight or gate delay. Even a correct hour-level alert says nothing about which flight or gate needs the crew.

## Why Maya can trust the reported number

- **No identity shortcut remains.** Every evaluated row is a distinct case; no case is in both the training window and the validation month.
- **The clock is enforced in code and tested.** For every validation and live output, both `issued_utc` and `received_utc` are strictly before the case start; `tests/test_invariants.py` checks this against the raw messages for all 12,216 submitted rows.
- **No backfill or future statistics.** Missing fields remain missing; medians, encoders and scalers are fit inside each training fold. No live labels or live outcome-derived aggregates are used.
- **The split is chronological and the model-selection loop is nested.** Newer months test the entire procedure, not a hand-chosen model; hyperparameters for each fold are chosen only from its earlier months.
- **The capacity constraint is explicit.** Every validation and live month has at most `floor(0.30 * n)` alerts, and `validation.csv`/`predictions.csv` are checked by the tests.
- **The score is pessimistic, not perfect.** F2 0.6898, with monthly variation from 0.650 to 0.735, is what a real forecast on this data supports. The original 1.000 was impossible once the copies were removed.

The full arithmetic, plots, invariants and saved outputs are in `notebook.ipynb`; rerun instructions are in `README.md`.
