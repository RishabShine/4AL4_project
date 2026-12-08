# lasso (l1): can removing some weights help across the 23, 41, and 50 feature sets?
# some coefficients can become zero, so we also record how many features remain.

import argparse

import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from train import DATASETS, baseline_candidates, evaluate, run_training


# lasso uses a different objective, so its alphas are not the same scale as ridge.
ALPHAS = [0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1]


def training(X_train, y_train, alpha):
    model = Pipeline([
        ("scale", StandardScaler()),
        ("regression", Lasso(alpha=alpha, max_iter=100000, tol=1e-5)),
    ])
    # allow enough iterations for the correlated historical features to converge.
    model.fit(X_train, y_train)
    return model


def train_candidates(X_train, y_train, alphas):
    models, rows = baseline_candidates(X_train, y_train)
    for alpha in alphas:
        name = f"lasso_alpha_{alpha:g}"
        model = training(X_train, y_train, alpha)
        models[name] = model
        rows.append({
            "model": name,
            "alpha": alpha,
            "split": "train",
            "n_nonzero_features": int(np.count_nonzero(model.named_steps["regression"].coef_)),
            **evaluate(y_train, model.predict(X_train)),
        })
    return models, pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Train lasso candidates on the selected feature sets.")
    parser.add_argument("--run", default="final_v1")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--alphas", nargs="+", type=float, default=ALPHAS)
    args = parser.parse_args()
    run_training(args, "lasso_l1", train_candidates, {"alphas": args.alphas})


if __name__ == "__main__":
    main()
