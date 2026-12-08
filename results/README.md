# Experiment results

Use the same scripts for each experiment, with a separate run name and alpha list.
This keeps the learning/evaluation code consistent when comparing settings.

```text
results/
  train/
    v1/metrics.csv
    v2/metrics.csv
    v2/config.json
  validation/
    v1/metrics.csv
    v1/predictions.csv
    v1/selection.json
    v2/metrics.csv
    v2/predictions.csv
    v2/selection.json
  validation_comparison.csv
models/
  v1/training_candidates.joblib
  v2/training_candidates.joblib
```

The original v1 files were moved into this layout unchanged. The original run
used alphas `[0.01, 0.1, 1, 10, 100, 1000]`. Its selection JSON predates run
metadata and its training folder has no config file. New training runs save
settings, feature order, and a training-file checksum in `config.json`.
Saved model binaries are ignored by Git and can be regenerated through training.

## Extended alpha experiment

```bash
.venv/bin/python scripts/train/train.py --run v2 --alphas 0.01 0.1 1 10 100 300 1000 3000 10000 100000
.venv/bin/python scripts/validate/validate.py --run v2
```

Training refuses to overwrite an existing run. Use a new name for a new
experiment. Validation evaluates the named run without fitting or changing its
models; rerunning it replaces only that run's validation outputs. Commands resolve
paths from the repository location rather than the current working directory.

Both experiments use the same 23 features and chronological splits. New runs also
include a training-mean baseline: a constant prediction learned only from training
labels. This helps interpret the effect of very strong Ridge regularization.
The original v1 outputs are preserved without adding that baseline retroactively.

MSE is the selection metric; MAE is also reported. The comparison CSV summarizes
these two runs and their previous-season baseline. This is validation-driven
tuning, not independent evidence of final performance. Test data was reserved
through both tuning runs, then evaluated separately as described below.

## Test evaluation

```bash
.venv/bin/python scripts/test/test.py --run v2
```

The test script loads the validation-selected model from the saved run and calls
`predict` without refitting its weights or scaler. It evaluates only that choice
and the baselines, not every alpha. All fitted values still come exclusively from
the 390 training examples. It saves `metrics.csv`, `predictions.csv`, and
`evaluation.json` under `results/test/v2/`. Rerunning replaces those outputs.

The test contains 90 team-season examples, with target ending years 2024-2026.
Metrics include MSE, MAE, RMSE (square root of MSE), and RSS (sum of squared
prediction errors, equal to MSE times the number of examples). None includes
the Ridge weight penalty. MSE and MAE are the main report metrics; RSS depends
on sample count. The selected model and alpha are fixed before test evaluation.
The observed test results should not guide further tuning of this experiment.

## Final training runs

The final experiments are saved separately under `train/final_v1/`, then grouped
by method (`ridge_l2`, `lasso_l1`, or `random_forest`) and dataset (`existing`,
`expanded`, or `trends`). Each folder contains `metrics.csv` and `config.json`.
The matching fitted models are under `models/final_v1/<method>/<dataset>/`.

All nine combinations use the same 390 training examples. Ridge and LASSO fit
scaling only on these examples; Random Forest does not need scaling. The three
feature sets contain 23, 41, and 50 inputs. Training metrics include the
previous-season baseline, a training-mean predictor, ordinary linear regression,
and the method-specific candidates. Baselines repeated across methods are the
same comparisons, not separate independent experiments.

No winner is chosen from training errors. The old progress-report results are
preserved.

## Final validation runs

`validation/final_v1/` follows the same method/dataset folders as training. Each
contains `metrics.csv`, `predictions.csv`, and `selection.json`. At the run level,
`all_metrics.csv` records all 96 candidate/baseline comparisons, `comparison.csv`
summarizes the best choice from each of the nine combinations, and
`selection.json` records the overall validation-MSE selection and scope.

All candidates predict the same 90 validation examples from target ending years
2021-2023. Saved training weights and scaling values remain fixed. The original
23-feature Ridge model with alpha 300 is still best by validation MSE in this
experiment. Expanded features and engineered summaries did not improve MSE over
it. These are validation selection results, not new test results.

The progress-report test results remain unchanged. No final-version test
evaluation was performed in this validation step.

## Final test comparisons

`test/final_v1/` evaluates the nine candidates selected by validation and their
simple/trained baselines on the same 90 test examples. Each method/dataset folder
contains `metrics.csv`, `predictions.csv`, and `evaluation.json`. Metrics are MSE,
MAE, RMSE, and RSS. The selected model's signed and absolute errors are saved
alongside predictions for error analysis. No weights or scaling values are refit.

At the run level, `comparison.csv` shows the nine candidates' validation and test
metrics, with an `is_validation_selected` flag. `all_metrics.csv` contains all 36
rows including repeated baselines. `evaluation.json` retains the original
validation-based choice rather than creating a test-based selection.

The original Ridge model (alpha 300, existing features) remains the validation
choice and has the lowest test MSE among the nine method-specific candidates.
Ordinary linear regression with existing features has slightly lower test MSE
than this Ridge model despite its worse validation MSE. This difference should
be reported, not used to change the prior selection or discard the baseline.
The progress-report test CSVs remain unchanged.
