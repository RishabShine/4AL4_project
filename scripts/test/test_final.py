# testing: how do the validation-selected models perform on the same 90 test examples?
# compare all validated methods and feature sets without fitting or selecting again.

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import pandas as pd

from test import ROOT, IDENTIFIER_COLUMNS, load_test_data, test_selected_model


def test_run(run, method, dataset):
    relative = Path(run) / method / dataset
    model_file = ROOT / "models" / relative / "training_candidates.joblib"
    selection_file = ROOT / "results" / "validation" / relative / "selection.json"
    data_dir = ROOT / "data" / "preprocessed" / dataset
    bundle = joblib.load(model_file)
    selection = json.loads(selection_file.read_text())

    # check that testing uses the same data and model that validation selected.
    if bundle["method"] != method or bundle["dataset"] != dataset:
        raise ValueError("The saved model does not match the requested method and dataset.")
    if (selection["run"], selection["method"], selection["dataset"]) != (run, method, dataset):
        raise ValueError("The validation selection does not match this experiment.")
    for expected, path in [
        (bundle["training_file_sha256"], data_dir / "train.csv"),
        (selection["validation_file_sha256"], data_dir / "validation.csv"),
        (selection["model_file_sha256"], model_file),
    ]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"{path.name} changed since training or validation.")

    selected_name = selection["model"]
    if selected_name != "previous_season_baseline" and selected_name not in bundle["models"]:
        raise ValueError("The validation-selected model is missing from the saved run.")
    X_test, y_test, predictions = load_test_data(
        bundle, data_dir / "test.csv", data_dir / "validation.csv"
    )
    results, predictions = test_selected_model(
        bundle, selected_name, X_test, y_test, predictions, include_linear=True
    )
    results.insert(0, "dataset", dataset)
    results.insert(1, "method", method)

    # positive errors mean we overpredicted the team's win percentage.
    predictions["selected_error"] = predictions[selected_name] - y_test
    predictions["selected_abs_error"] = predictions["selected_error"].abs()
    evaluation = {
        "run": run,
        "method": method,
        "dataset": dataset,
        "selected_model": selected_name,
        "alpha": selection["alpha"],
        "parameters": selection["parameters"],
        "n_features": selection["n_features"],
        "selection_source": "validation_mse",
        "validation_mse": selection["validation_mse"],
        "validation_mae": selection["validation_mae"],
        "refitted": False,
        "test_examples": len(y_test),
        "test_target_years": sorted(predictions["target_season"].unique().tolist()),
        "model_file_sha256": selection["model_file_sha256"],
        "validation_selection_sha256": hashlib.sha256(selection_file.read_bytes()).hexdigest(),
        "test_file_sha256": hashlib.sha256((data_dir / "test.csv").read_bytes()).hexdigest(),
    }
    return results, predictions, evaluation


def main():
    parser = argparse.ArgumentParser(description="Test the candidates already selected using validation.")
    parser.add_argument("--run", default="final_v1")
    args = parser.parse_args()
    if not args.run or any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for character in args.run):
        parser.error("Run names can contain only letters, numbers, underscores, and hyphens.")

    selection_file = ROOT / "results" / "validation" / args.run / "selection.json"
    overall_selection = json.loads(selection_file.read_text())
    scope = overall_selection["comparison_scope"]
    evaluations = []
    reference_examples = None
    for method in scope["methods"]:
        for dataset in scope["datasets"]:
            results, predictions, evaluation = test_run(args.run, method, dataset)
            examples = predictions[IDENTIFIER_COLUMNS + ["target_win_pct"]]
            if reference_examples is None:
                reference_examples = examples
            else:
                pd.testing.assert_frame_equal(reference_examples, examples)
            evaluations.append((results, predictions, evaluation))

    selected_key = (
        overall_selection["method"], overall_selection["dataset"], overall_selection["model"]
    )
    matching = [item for item in evaluations if (
        item[2]["method"], item[2]["dataset"], item[2]["selected_model"]
    ) == selected_key]
    if len(matching) != 1 or matching[0][2]["model_file_sha256"] != overall_selection["model_file_sha256"]:
        raise ValueError("The overall validation choice does not match the evaluated selections.")

    output_dir = ROOT / "results" / "test" / args.run
    comparison_rows = []
    for results, predictions, evaluation in evaluations:
        folder = output_dir / evaluation["method"] / evaluation["dataset"]
        folder.mkdir(parents=True, exist_ok=True)
        results.to_csv(folder / "metrics.csv", index=False)
        predictions.to_csv(folder / "predictions.csv", index=False)
        with (folder / "evaluation.json").open("w") as file:
            json.dump(evaluation, file, indent=2)
            file.write("\n")
        selected = results.loc[results["model"].eq(evaluation["selected_model"])].iloc[0]
        comparison_rows.append({
            "method": evaluation["method"],
            "dataset": evaluation["dataset"],
            "n_features": evaluation["n_features"],
            "model": evaluation["selected_model"],
            "validation_mse": evaluation["validation_mse"],
            "validation_mae": evaluation["validation_mae"],
            "test_mse": float(selected["mse"]),
            "test_mae": float(selected["mae"]),
            "test_rmse": float(selected["rmse"]),
            "test_rss": float(selected["rss"]),
            "is_validation_selected": (
                evaluation["method"], evaluation["dataset"], evaluation["selected_model"]
            ) == selected_key,
        })

    # keep the table ordered by validation performance, not by a new test selection.
    comparison = pd.DataFrame(comparison_rows).sort_values(
        "validation_mse", kind="stable"
    ).reset_index(drop=True)
    comparison.to_csv(output_dir / "comparison.csv", index=False)
    pd.concat([item[0] for item in evaluations], ignore_index=True).to_csv(
        output_dir / "all_metrics.csv", index=False
    )
    with (output_dir / "evaluation.json").open("w") as file:
        json.dump({
            "validation_selected": overall_selection,
            "validation_selection_sha256": hashlib.sha256(selection_file.read_bytes()).hexdigest(),
            "comparison_scope": scope,
            "selection_source": "validation_mse",
            "refitted": False,
        }, file, indent=2)
        file.write("\n")

    print(comparison[["method", "dataset", "model", "test_mse", "test_mae", "is_validation_selected"]].to_string(
        index=False, float_format=lambda value: f"{value:.6f}"
    ))
    print(f"Saved {output_dir.relative_to(ROOT)}/. The overall model choice remains based on validation.")


if __name__ == "__main__":
    main()
