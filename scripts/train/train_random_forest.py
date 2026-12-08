# random forest: do nonlinear relationships help across the 23, 41, and 50 feature sets?
# vary tree depth and minimum leaf size to control how closely the trees fit.

import argparse

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

from train import DATASETS, baseline_candidates, evaluate, run_training


MAX_DEPTHS = [3, 6, 10]
MIN_SAMPLES_LEAF = [3, 10]
N_ESTIMATORS = 200
RANDOM_STATE = 42


def training(X_train, y_train, max_depth, min_samples_leaf):
    # trees split on feature values, so they do not need standardization.
    model = Pipeline([
        ("regression", RandomForestRegressor(
            n_estimators=N_ESTIMATORS,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )),
    ])
    model.fit(X_train, y_train)
    return model


def train_candidates(X_train, y_train, max_depths, min_samples_leaf):
    models, rows = baseline_candidates(X_train, y_train)
    for depth in max_depths:
        for leaf_size in min_samples_leaf:
            name = f"forest_depth_{depth}_leaf_{leaf_size}"
            model = training(X_train, y_train, depth, leaf_size)
            models[name] = model
            rows.append({
                "model": name,
                "alpha": None,
                "max_depth": depth,
                "min_samples_leaf": leaf_size,
                "n_estimators": N_ESTIMATORS,
                "split": "train",
                **evaluate(y_train, model.predict(X_train)),
            })
    return models, pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Train random forest candidates on the selected feature sets.")
    parser.add_argument("--run", default="final_v1")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--max-depths", nargs="+", type=int, default=MAX_DEPTHS)
    parser.add_argument("--min-samples-leaf", nargs="+", type=int, default=MIN_SAMPLES_LEAF)
    args = parser.parse_args()
    if any(value < 1 for value in args.max_depths + args.min_samples_leaf):
        parser.error("Tree depths and leaf sizes must be positive integers.")
    run_training(args, "random_forest", train_candidates, {
        "max_depths": list(dict.fromkeys(args.max_depths)),
        "min_samples_leaf": list(dict.fromkeys(args.min_samples_leaf)),
    })


if __name__ == "__main__":
    main()
