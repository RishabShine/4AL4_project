# ridge (l2): does shrinking the weights help across the 23, 41, and 50 feature sets?
# fit each alpha on training data only, then leave model selection to validation.

import argparse

import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from train import DATASETS, baseline_candidates, evaluate, run_training


ALPHAS = [0.01, 0.1, 1.0, 10.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0, 100000.0]


def training(X_train, y_train, alpha):
    model = Pipeline([
        ("scale", StandardScaler()),
        ("regression", Ridge(alpha=alpha)),
    ])
    # both the scaling values and weights come only from the training rows.
    model.fit(X_train, y_train)
    return model


def train_candidates(X_train, y_train, alphas):
    models, rows = baseline_candidates(X_train, y_train)
    for alpha in alphas:
        name = f"ridge_alpha_{alpha:g}"
        model = training(X_train, y_train, alpha)
        models[name] = model
        rows.append({
            "model": name,
            "alpha": alpha,
            "split": "train",
            **evaluate(y_train, model.predict(X_train)),
        })
    return models, pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Train ridge candidates on the selected feature sets.")
    parser.add_argument("--run", default="final_v1")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--alphas", nargs="+", type=float, default=ALPHAS)
    args = parser.parse_args()
    run_training(args, "ridge_l2", train_candidates, {"alphas": args.alphas})


if __name__ == "__main__":
    main()
