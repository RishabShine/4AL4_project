# Scripts

Run commands from the project root, with the dependencies in `requirements.txt`
installed in your Python environment.

## Dataset preparation

```bash
python3 scripts/preprocess.py
python3 scripts/preprocess_existing.py
python3 scripts/preprocess_expanded.py
python3 scripts/preprocess_trends.py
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

This change prepares the three feature-set datasets and organizes the original
pipeline. New LASSO and tree training experiments have not been added or run yet.
