# AI use and verification

## Tools used

- **OpenCode CLI coding assistant** (`deepseek-v4.1-flash-free` model) was used to:
  - help inspect the starter notebook and data schema;
  - suggest audit checks for leakage, timing and preprocessing;
  - draft and refactor the replacement notebook, policy export, tests and documentation;
  - draft the explanatory plots and the missed-alert case study.
- **Python 3.9.6** with pandas, NumPy, scikit-learn, matplotlib and Jupyter nbconvert was used to execute the analysis and save the outputs.
- One web search was made to look for a public copy of the exercise wording or expected output schema. It returned unrelated ATC material and **no information from it was used**. No external dataset, label, weather feed or third-party code was introduced.

## What was checked by execution

The assistant did not treat prose suggestions as results. The following were run and inspected:

1. **Original reproduction:** `Signoff.ipynb` was executed unchanged with the pinned environment and still reports 100.00% accuracy, recall 1.0000, F2 1.0000 and 27.96% alert share.
2. **Audit counts:** roster/message/outcome shapes, unique keys, station aliases, units, missingness, sentinels, duplicate retries, and clock offsets were computed from the raw CSVs. The key finding is directly reproducible: all 14,801 archive cases have the globally latest message available only 61 minutes after the case starts.
3. **Duplicate-split proof:** the notebook checks that all 14,801 fit row positions are also the 14,801 QA row positions and reruns one-nearest-neighbour counterfactuals with one copy per case.
4. **End-to-end rebuild:** `notebook.ipynb` was executed from top to bottom with `nbconvert`; the saved outputs include the causal table, nested validation tables, figures and the final live predictions.
5. **Artifact verification:** `tests/test_invariants.py` reads the raw inputs and submitted outputs and passes seven independent checks. In particular it re-derives the latest pre-cutoff message for all 12,216 submitted rows directly from `messages.csv`, verifies the 30% monthly cap, and recomputes the reported F2 from `validation.csv`.
6. **Source review:** the audit proof, feature list and policy were checked against the original notebook and the data guide. No future column, label, live outcome or settlement revision is a model input.

## What the AI did not verify

- There are no live labels for November-December, so live recall, precision and F2 are unknown and are not claimed.
- Archive-versus-live feed differences described in the data guide cannot be measured without live outcomes; they are listed as a residual risk.
- The AI did not independently verify the provenance of the provided synthetic data.

A human reviewer can rerun `notebook.ipynb` and `python -m unittest discover -s tests -v` to reproduce every number in `AUDIT.md` and `README.md`.
