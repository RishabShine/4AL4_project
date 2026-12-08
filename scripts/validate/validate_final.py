# validation: which saved method and feature set predicts later seasons best?
# compare the 23, 41, and 50 feature sets without changing any weights or scaling.

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from validate import ROOT, IDENTIFIER_COLUMNS, load_validation_data, validate_candidates


METHODS = ["ridge_l2", "lasso_l1", "random_forest"]
DATASETS = ["existing", "expanded", "trends"]


def validate_run(run, method, dataset):
    relative = Path(run) / method / dataset
    model_file = ROOT / "models" / relative / "training_candidates.joblib"
    train_file = ROOT / "data" / "preprocessed" / dataset / "train.csv"
    validation_file = train_file.with_name("validation.csv")
    bundle = joblib.load(model_file)

    # make sure the saved model belongs to this dataset and the training data is unchanged.
    if bundle["dataset"] != dataset or bundle["method"] != method:
        raise ValueError("The saved model does not match the requested method and dataset.")
    if bundle["training_file_sha256"] != hashlib.sha256(train_file.read_bytes()).hexdigest():
        raise ValueError("Training data changed since fitting. Create a new training run.")

    X_validation, y_validation, predictions = load_validation_data(
        bundle, validation_file, train_file
    )
    results, predictions = validate_candidates(
        bundle["models"], X_validation, y_validation, predictions
    )
    results.insert(0, "dataset", dataset)
    results.insert(1, "method", method)

    # keep the relevant settings beside each score for the model comparisons.
    for name, model in bundle["models"].items():
        regression = model.named_steps["regression"]
        parameters = regression.get_params()
        for setting in ["max_depth", "min_samples_leaf", "n_estimators"]:
            if setting in parameters:
                results.loc[results["model"].eq(name), setting] = parameters[setting]
        if name.startswith("lasso_alpha_"):
            results.loc[results["model"].eq(name), "n_nonzero_features"] = int(
                np.count_nonzero(regression.coef_)
            )

    # the baseline is allowed to win if the learned candidates do not improve on it.
    best = results.iloc[0]
    selection = {
        "run": run,
        "method": method,
        "dataset": dataset,
        "model": best["model"],
        "alpha": None if pd.isna(best["alpha"]) else float(best["alpha"]),
        "parameters": bundle["candidate_parameters"].get(best["model"], {}),
        "n_features": len(bundle["feature_columns"]),
        "selection_metric": "validation_mse",
        "validation_mse": float(best["mse"]),
        "validation_mae": float(best["mae"]),
        "validation_examples": len(y_validation),
        "model_file": model_file.relative_to(ROOT).as_posix(),
        "model_file_sha256": hashlib.sha256(model_file.read_bytes()).hexdigest(),
        "validation_file_sha256": hashlib.sha256(validation_file.read_bytes()).hexdigest(),
    }
    return results, predictions, selection


def main():
    parser = argparse.ArgumentParser(description="Compare saved final candidates on validation data.")
    parser.add_argument("--run", default="final_v1")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    args = parser.parse_args()
    if not args.run or any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for character in args.run):
        parser.error("Run names can contain only letters, numbers, underscores, and hyphens.")
    methods = list(dict.fromkeys(args.methods))
    datasets = list(dict.fromkeys(args.datasets))

    evaluations = []
    reference_examples = None
    for method in methods:
        for dataset in datasets:
            results, predictions, selection = validate_run(args.run, method, dataset)
            # each comparison must use the same examples, labels, and row order.
            examples = predictions[IDENTIFIER_COLUMNS + ["target_win_pct"]]
            if reference_examples is None:
                reference_examples = examples
            else:
                pd.testing.assert_frame_equal(reference_examples, examples)
            evaluations.append((results, predictions, selection))

    output_dir = ROOT / "results" / "validation" / args.run
    comparison_rows = []
    for results, predictions, selection in evaluations:
        folder = output_dir / selection["method"] / selection["dataset"]
        folder.mkdir(parents=True, exist_ok=True)
        results.to_csv(folder / "metrics.csv", index=False)
        predictions.to_csv(folder / "predictions.csv", index=False)
        with (folder / "selection.json").open("w") as file:
            json.dump(selection, file, indent=2)
            file.write("\n")
        comparison_rows.append({
            "method": selection["method"],
            "dataset": selection["dataset"],
            "n_features": selection["n_features"],
            "model": selection["model"],
            "alpha": selection["alpha"],
            "validation_mse": selection["validation_mse"],
            "validation_mae": selection["validation_mae"],
        })

    # compare the best choice from each method and feature set using validation mse.
    comparison = pd.DataFrame(comparison_rows).sort_values(
        "validation_mse", kind="stable"
    ).reset_index(drop=True)
    comparison.to_csv(output_dir / "comparison.csv", index=False)
    pd.concat([item[0] for item in evaluations], ignore_index=True).to_csv(
        output_dir / "all_metrics.csv", index=False
    )
    best = comparison.iloc[0]
    overall_selection = next(
        selection.copy() for _, _, selection in evaluations
        if selection["method"] == best["method"] and selection["dataset"] == best["dataset"]
    )
    overall_selection["comparison_scope"] = {"methods": methods, "datasets": datasets}
    with (output_dir / "selection.json").open("w") as file:
        json.dump(overall_selection, file, indent=2)
        file.write("\n")

    print(comparison.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    print(f"Selected: {best['model']} with {best['dataset']} features.")
    print(f"Saved {output_dir.relative_to(ROOT)}/. No models were refitted or tested.")


if __name__ == "__main__":
    main()
