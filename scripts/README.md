# Scripts

Run commands from the project root, with the dependencies in `requirements.txt`
installed in your Python environment.

## Dataset preparation

```bash
python3 scripts/preprocess/preprocess.py
python3 scripts/preprocess/preprocess_existing.py
python3 scripts/preprocess/preprocess_expanded.py
python3 scripts/preprocess/preprocess_trends.py
```

`preprocess.py` contains the shared cleaning and historical-feature functions.
Running it directly reproduces the original progress-report CSVs. The three
small feature-set scripts reuse those functions, giving us consistent cleaning
and examples without copying the preprocessing code. See `data/README.md` for
the feature definitions and output locations. No scaling is fitted here.

## Progress-report models

The existing model scripts have moved into folders for each stage:

```text
scripts/
  train/train.py
  validate/validate.py
  test/test.py
```

Their model choices, splits, and saved-result locations are unchanged. They
still use the original 23-feature CSVs. Their root-path calculations and helper
imports have been updated for the new locations.

```bash
python3 scripts/train/train.py --run v2 --alphas 0.01 0.1 1 10 100 300 1000 3000 10000 100000
python3 scripts/validate/validate.py --run v2
python3 scripts/test/test.py --run v2
```

Training refuses to overwrite an existing run. Use a fresh run name to repeat
an experiment if its training outputs are already present. Validation and test
load the fitted models; neither refits their weights or scaling values.

## Final training experiments

```bash
python3 scripts/train/train_ridge.py --run final_v1
python3 scripts/train/train_lasso.py --run final_v1
python3 scripts/train/train_random_forest.py --run final_v1
```

Each command trains on all three feature sets by default: `existing` (23 inputs),
`expanded` (41), and `trends` (50). To train only one set, add `--datasets expanded`.
The scripts follow the same loading, training, metric, and saving flow as the
progress-report version. Common file handling and baselines live in `train.py`.

- Ridge tries ten alphas from 0.01 to 100000, including 300 from the earlier search.
- LASSO tries seven alphas from 0.0001 to 0.1 and records the number of nonzero
  coefficients. Its alphas use a different scale from Ridge's objective.
- Random Forest uses 200 trees with seed 42. It tries depths 3, 6, and 10 with
  minimum leaf sizes 3 and 10. Trees do not require standardization.

Ridge and LASSO fit a `StandardScaler` inside each training pipeline. Every run
also includes ordinary linear regression and the training-mean baseline; metrics
for the previous-season baseline are recorded without fitting. Training MSE and
MAE describe fit only; they do not select a winner.

Override grids with `--alphas`, `--max-depths`, or `--min-samples-leaf` as
appropriate. Use a new `--run` name to preserve existing experiments.

Outputs are grouped by run, method, and dataset:

```text
results/train/final_v1/ridge_l2/existing/metrics.csv
results/train/final_v1/ridge_l2/existing/config.json
models/final_v1/ridge_l2/existing/training_candidates.joblib
```

The other method names are `lasso_l1` and `random_forest`. Each model bundle saves
feature order, source-data checksum, candidate settings, and fitted pipelines.
The model binaries are ignored by Git. Run names `v1` and `v2` still refer to the
original progress-report experiments.

## Final validation

```bash
python3 scripts/validate/validate_final.py --run final_v1
```

One validation script handles all three methods because the operation is the
same: load a fitted pipeline, predict, and measure its errors. It reuses the
progress-report validation helpers, which still support the original runs.

By default, it compares all nine method-dataset combinations. Narrow the scope
with `--methods ridge_l2 lasso_l1` or `--datasets existing expanded` if needed.
Each model uses its own saved feature order and the matching validation CSV.
The script checks the training-data checksum, chronological boundary, and that
the validation examples and labels agree across comparisons. No fitting occurs.

Each combination saves metrics, predictions, and its best selection under
`results/validation/final_v1/<method>/<dataset>/`. The run-level folder contains:

- `all_metrics.csv`: every candidate's validation MSE and MAE, with its settings.
- `comparison.csv`: the best choice from each method-dataset combination.
- `selection.json`: the lowest-MSE choice across the requested comparison scope.

Baselines are allowed to win. Repeated baseline rows are the same comparisons,
not independent experiments. Exact MSE ties retain the original evaluation order.
Rerunning validation replaces the outputs for that requested scope without
changing saved models. A narrowed run-level summary describes only its recorded
scope; it does not imply comparison with combinations that were excluded.

## Final test comparisons

```bash
python3 scripts/test/test_final.py --run final_v1
```

`test.py` still supports the original progress-report experiments. The secondary
`test_final.py` reads the overall validation selection and its recorded comparison
scope. For each method-dataset combination in that scope, it evaluates only the
candidate already chosen by validation, plus the previous-season, training-mean,
and ordinary linear-regression baselines. It does not search all alphas on test.

The saved pipelines are used without refitting. Checksums detect changed model,
training, or validation files, and all comparisons must use the same test
examples and labels. Each folder under
`results/test/final_v1/<method>/<dataset>/` contains metrics, predictions, and
evaluation metadata. Predictions include `selected_error` (prediction minus
actual win percentage) and `selected_abs_error` for subsequent error analysis.

The run-level `comparison.csv` places validation and test scores side by side
and flags the overall validation-selected model. `all_metrics.csv` also includes
the baselines. `evaluation.json` preserves the validation choice and scope.
No new winner is selected from test scores; the comparison stays ordered by
validation MSE. Rerunning replaces only this run's test outputs.

The same historical test seasons were already examined for the progress report.
These final comparisons should be described with that history, and should not
be used to repeatedly tune the model against test outcomes.

## Error analysis

```bash
python3 scripts/analysis/analyse_errors.py --run final_v1
```

This script reads saved test predictions and generates label distributions,
errors by season and actual outcome group, large-error examples, summary
statistics, and two figures under `results/analysis/final_v1/`. It fits no models
and makes no new selection. Target-based outcome groups are for retrospective
analysis only. The final-report draft uses the generated PDF figures.
