# examine the saved test errors without fitting or selecting another model.
# save supporting statistics and figures for the final report.

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]


def group_errors(data, column):
    return data.groupby(column, observed=True).agg(
        n_examples=("error", "size"),
        mse=("squared_error", "mean"),
        mae=("abs_error", "mean"),
        mean_error=("error", "mean"),
        previous_season_mae=("previous_abs_error", "mean"),
        linear_regression_mae=("linear_abs_error", "mean"),
    ).reset_index()


def main():
    parser = argparse.ArgumentParser(description="Analyse the saved validation-selected model's test errors.")
    parser.add_argument("--run", default="final_v1")
    args = parser.parse_args()
    if not args.run or any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for character in args.run):
        parser.error("Run names can contain only letters, numbers, underscores, and hyphens.")

    test_dir = ROOT / "results" / "test" / args.run
    evaluation = json.loads((test_dir / "evaluation.json").read_text())
    selection = evaluation["validation_selected"]
    data = pd.read_csv(test_dir / selection["method"] / selection["dataset"] / "predictions.csv")
    data["prediction"] = data[selection["model"]]
    data["error"] = data["prediction"] - data["target_win_pct"]
    data["abs_error"] = data["error"].abs()
    data["squared_error"] = data["error"] ** 2
    data["previous_abs_error"] = (data["previous_season_baseline"] - data["target_win_pct"]).abs()
    data["linear_abs_error"] = (data["linear_regression"] - data["target_win_pct"]).abs()

    # these target-based groups are for retrospective analysis, not input features.
    groups = ["below 0.4", "0.4 to 0.6", "above 0.6"]
    strength = np.select(
        [data["target_win_pct"] < 0.4, data["target_win_pct"] <= 0.6],
        groups[:2], default=groups[2],
    )
    data["actual_strength"] = pd.Categorical(strength, categories=groups, ordered=True)
    by_season = group_errors(data, "target_season")
    by_strength = group_errors(data, "actual_strength")
    worst = data.sort_values("abs_error", ascending=False).head(10)

    output_dir = ROOT / "results" / "analysis" / args.run
    output_dir.mkdir(parents=True, exist_ok=True)
    by_season.to_csv(output_dir / "errors_by_season.csv", index=False)
    by_strength.to_csv(output_dir / "errors_by_actual_strength.csv", index=False)
    worst[["team", "target_season", "target_win_pct", "prediction", "previous_season_baseline", "error", "abs_error"]].to_csv(
        output_dir / "largest_errors.csv", index=False
    )
    distributions = []
    for split in ["train", "validation", "test"]:
        labels = pd.read_csv(ROOT / "data" / "preprocessed" / selection["dataset"] / f"{split}.csv")["target_win_pct"]
        distributions.append({
            "split": split, "n_examples": len(labels), "mean": labels.mean(),
            "std": labels.std(ddof=1), "min": labels.min(), "max": labels.max(),
        })
    pd.DataFrame(distributions).to_csv(output_dir / "label_distributions.csv", index=False)
    with (output_dir / "summary.json").open("w") as file:
        json.dump({
            "model": selection["model"], "dataset": selection["dataset"],
            "n_examples": len(data), "mae": float(data["abs_error"].mean()),
            "mean_error": float(data["error"].mean()),
            "median_abs_error": float(data["abs_error"].median()),
            "errors_above_0_2": int((data["abs_error"] > 0.2).sum()),
            "beats_previous_season_examples": int((data["abs_error"] < data["previous_abs_error"]).sum()),
        }, file, indent=2)
        file.write("\n")

    # plot the selected model against perfect predictions.
    figure, axis = plt.subplots(figsize=(3.3, 2.7))
    axis.scatter(data["target_win_pct"], data["prediction"], s=16, alpha=0.7)
    axis.plot([0, 1], [0, 1], "--", color="black", linewidth=1, label="Perfect prediction")
    axis.set(xlabel="Actual win percentage", ylabel="Predicted win percentage", xlim=(0, 1), ylim=(0, 1))
    axis.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(output_dir / "predicted_vs_actual.pdf")
    figure.savefig(output_dir / "predicted_vs_actual.png", dpi=160)
    plt.close(figure)

    # compare season-level errors with the same two baseline predictions.
    figure, axis = plt.subplots(figsize=(3.3, 2.7))
    positions = np.arange(len(by_season))
    width = 0.25
    for offset, column, label in [
        (-1, "previous_season_mae", "Previous season"),
        (0, "linear_regression_mae", "Linear regression"),
        (1, "mae", "Ridge"),
    ]:
        axis.bar(positions + offset * width, by_season[column] * 100, width, label=label)
    axis.set(xticks=positions, xticklabels=by_season["target_season"], xlabel="Target ending year", ylabel="MAE (percentage points)")
    axis.set_ylim(0, by_season[["previous_season_mae", "linear_regression_mae", "mae"]].max().max() * 100 * 1.35)
    axis.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(output_dir / "errors_by_season.pdf")
    figure.savefig(output_dir / "errors_by_season.png", dpi=160)
    plt.close(figure)
    print(f"Saved error-analysis statistics and figures in {output_dir.relative_to(ROOT)}/.")


if __name__ == "__main__":
    main()
