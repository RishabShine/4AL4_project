# Feature-set datasets

The raw input is `raw/Team Summaries.csv`. It is preserved unchanged.
All versions use three completed historical seasons to predict the next season's
win percentage. The source uses ending years: 2024 means the 2023-24 season.

| Feature set | Inputs | Question |
| --- | ---: | --- |
| `existing` | 23 | Does changing the model help with our original inputs? |
| `expanded` | 41 | Do additional team statistics improve predictions? |
| `trends` | 50 | Do explicit trends and consistency summaries help further? |

Run these scripts from the project root:

```bash
python3 scripts/preprocess/preprocess_existing.py
python3 scripts/preprocess/preprocess_expanded.py
python3 scripts/preprocess/preprocess_trends.py
```

Each saves `train.csv`, `validation.csv`, and `test.csv` inside its own folder:
`data/preprocessed/existing/`, `data/preprocessed/expanded/`, or
`data/preprocessed/trends/`. The original progress-report CSVs directly under
`data/preprocessed/` are preserved. If setting up from raw data alone, first run
`python3 scripts/preprocess/preprocess.py` to produce those original reference files.

## Feature definitions

The existing set includes seven statistics at lags 1, 2, and 3: win percentage,
offensive rating, defensive rating, effective field-goal percentage, turnover
percentage, offensive rebounding percentage, and defensive rebounding percentage.
It also includes lag1-minus-lag2 changes in win percentage and net rating.

The expanded set keeps all existing features and adds three historical values
of SRS, pace, three-point attempt rate, free throws made per field-goal attempt,
opponent effective field-goal percentage, and opponent turnover percentage.
They describe schedule-adjusted performance, playing style, and defensive
performance beyond the original inputs.

The trends set retains the expanded features and adds three summaries for each
of win percentage, net rating, and SRS:

- `mean3`: average of lag1, lag2, and lag3.
- `slope3`: (lag1 minus lag3) / 2, the average annual change across the window.
- `std3`: standard deviation of the three historical values, using `ddof=0`.

Means and slopes summarize information already in the inputs; they are not new
historical evidence. Standard deviations describe nonlinear variation. These
are team-performance features, not measurements of preseason roster changes.

## Shared examples and evaluation

| Split | Target ending years | Examples per feature set |
| --- | --- | ---: |
| Training | 2008-2020 | 390 |
| Validation | 2021-2023 | 90 |
| Test | 2024-2026 | 90 |

Every version uses the same example order, identifiers, and labels. The scripts
check this against the original CSVs before writing. They reuse the original
cleaning, team mappings, and consecutive-history checks. No target-season
statistics enter the features. There are no missing required values in the
current modern-season snapshot.

`team_id`, `team`, and `target_season` identify rows. They are not numerical model
inputs. `target_win_pct` is the label. All other columns are features. Source
units are retained; scaling is learned later using only training examples.

The progress-report pipeline still uses the original 23-feature CSVs. The new
`train_ridge.py`, `train_lasso.py`, and `train_random_forest.py` scripts in
`scripts/train/` use these feature-set folders and save separate experiments.
