"""
Temporal Forecasting Model Comparison
Author: Rabin Prakash Dahal
"""

from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

RESULTS = Path("results")
FIGURES = Path("figures")

FIGURES.mkdir(exist_ok=True)

rf = pd.read_csv(
    RESULTS / "random_forest_metrics.csv"
)

xgb = pd.read_csv(
    RESULTS / "xgboost_metrics.csv"
)

baseline = pd.read_csv(
    RESULTS / "baseline_forecasting_metrics.csv"
)

selected = pd.read_csv(
    RESULTS / "selected_baseline_test_performance.csv"
)

keys = ["target", "horizon_hours"]

baseline = baseline.merge(
    selected[keys + ["model"]],
    on=keys + ["model"],
    validate="many_to_one"
)

baseline["model"] = "Selected_Baseline"

columns = [
    "target",
    "horizon_hours",
    "split",
    "model",
    "observations",
    "mae",
    "rmse",
    "r2",
    "bias"
]

comparison = pd.concat(
    [
        baseline[columns],
        rf[columns],
        xgb[columns]
    ],
    ignore_index=True
)

# Check equal evaluation sample sizes.
counts = comparison.groupby(
    keys + ["split"]
)["observations"].nunique()

if (counts != 1).any():
    raise ValueError(
        "Evaluation sample counts differ"
    )

comparison.to_csv(
    RESULTS / "temporal_model_comparison.csv",
    index=False
)

validation = comparison[
    comparison["split"] == "validation"
]

test = comparison[
    comparison["split"] == "test"
]

# Select models using validation only.
best_validation = validation.loc[
    validation.groupby(keys)["rmse"].idxmin()
].copy()

best_validation = best_validation[
    keys + ["model", "rmse"]
].rename(columns={
    "rmse": "validation_rmse"
})

best_test = best_validation.merge(
    test,
    on=keys + ["model"],
    validate="one_to_one"
)

best_test.to_csv(
    RESULTS / "temporal_selected_models.csv",
    index=False
)

# RMSE comparison table.
rmse = test.pivot(
    index=keys,
    columns="model",
    values="rmse"
)

rmse["XGB_vs_RF_percent"] = 100 * (
    1 - rmse["XGBoost"]
    / rmse["Random_Forest"]
)

rmse["XGB_vs_baseline_percent"] = 100 * (
    1 - rmse["XGBoost"]
    / rmse["Selected_Baseline"]
)

rmse.to_csv(
    RESULTS / "temporal_rmse_comparison.csv"
)

print("=" * 75)
print("TEMPORAL MODEL RMSE COMPARISON")
print("=" * 75)

print(rmse.round(4).to_string())

print("\n" + "=" * 75)
print("VALIDATION-SELECTED MODELS")
print("=" * 75)

print(
    best_test[
        keys + [
            "model",
            "validation_rmse",
            "mae",
            "rmse",
            "r2"
        ]
    ].round(4).to_string(index=False)
)

# ============================================================
# SCIENTIFIC FIGURES
# ============================================================

units = {
    "wind_speed": "m/s",
    "power_density": "W/m²",
    "energy": "kWh"
}

models = [
    "Selected_Baseline",
    "Random_Forest",
    "XGBoost"
]

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "font.size": 11
})

for target in units:

    subset = test[
        test["target"] == target
    ]

    for metric in ["rmse", "r2", "mae"]:

        fig, ax = plt.subplots(
            figsize=(11, 6)
        )

        for model in models:

            data = subset[
                subset["model"] == model
            ].sort_values("horizon_hours")

            ax.plot(
                data["horizon_hours"],
                data[metric],
                marker="o",
                linewidth=2,
                label=model.replace("_", " ")
            )

        ax.set_xscale("log")

        ax.set_xticks(
            [1, 6, 24, 168, 720]
        )

        ax.set_xticklabels(
            ["1h", "6h", "24h", "7d", "30d"]
        )

        ylabel = (
            "R²" if metric == "r2"
            else f"{metric.upper()} ({units[target]})"
        )

        ax.set_ylabel(ylabel)
        ax.set_xlabel("Forecast horizon")

        ax.set_title(
            f"Temporal Model Comparison — "
            f"{target.replace('_', ' ').title()}"
        )

        ax.legend()
        ax.grid(alpha=0.25)

        fig.tight_layout()

        filename = (
            f"temporal_comparison_{target}_{metric}.png"
        )

        fig.savefig(
            FIGURES / filename,
            bbox_inches="tight"
        )

        plt.close(fig)

        print("[FIGURE]", filename)

print("\nMODEL COMPARISON COMPLETED")
