import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

# ============================================================
# CONFIGURATION
# ============================================================

RESULT_DIR = Path("results")
FIGURE_DIR = Path("figures")

FIGURE_DIR.mkdir(exist_ok=True)

TARGETS = [
    "wind_speed",
    "power_density",
    "energy"
]

HORIZONS = [1, 6, 24, 168, 720]

MODELS = [
    "Selected_Baseline",
    "Random_Forest",
    "XGBoost",
    "LSTM",
    "GRU"
]

UNITS = {
    "wind_speed": "m/s",
    "power_density": "W/m²",
    "energy": "kWh"
}

COLORS = {
    "Selected_Baseline": "#777777",
    "Random_Forest": "#2ca02c",
    "XGBoost": "#ff7f0e",
    "LSTM": "#1f77b4",
    "GRU": "#d62728"
}

COLUMNS = [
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

print("=" * 75)
print("COMPREHENSIVE WIND FORECASTING MODEL COMPARISON")
print("=" * 75)

# ============================================================
# LOAD MODEL METRICS
# ============================================================

files = {
    "Random_Forest": "random_forest_metrics.csv",
    "XGBoost": "xgboost_metrics.csv",
    "LSTM": "lstm_metrics.csv",
    "GRU": "gru_metrics.csv"
}

frames = []

for model, filename in files.items():

    data = pd.read_csv(RESULT_DIR / filename)

    data["model"] = model

    frames.append(data[COLUMNS])

    print(f"[OK] {filename}: {data.shape}")

# ============================================================
# LOAD SELECTED STATISTICAL BASELINES
# ============================================================

baseline = pd.read_csv(
    RESULT_DIR / "baseline_forecasting_metrics.csv"
)

selected_baseline = pd.read_csv(
    RESULT_DIR / "selected_baseline_test_performance.csv"
)

baseline = baseline.merge(
    selected_baseline[[
        "target",
        "horizon_hours",
        "model"
    ]],
    on=[
        "target",
        "horizon_hours",
        "model"
    ],
    how="inner",
    validate="many_to_one"
)

baseline["baseline_name"] = baseline["model"]

baseline["model"] = "Selected_Baseline"

frames.append(baseline[COLUMNS])

# ============================================================
# COMBINE AND VALIDATE
# ============================================================

comparison = pd.concat(
    frames,
    ignore_index=True
)

keys = [
    "target",
    "horizon_hours",
    "split",
    "model"
]

if comparison.duplicated(keys).any():

    raise ValueError(
        "Duplicate evaluation records detected"
    )

expected_records = (
    len(TARGETS)
    * len(HORIZONS)
    * len(MODELS)
    * 2
)

assert len(comparison) == expected_records

group_keys = [
    "target",
    "horizon_hours",
    "split"
]

counts = comparison.groupby(
    group_keys
)["observations"].nunique()

if counts.max() != 1:

    raise ValueError(
        "Evaluation observation counts differ"
    )

print("\nEvaluation records:", len(comparison))

# ============================================================
# VERIFY EXACT FORECAST ORIGINS
# ============================================================

prediction_files = {
    "Random_Forest": "random_forest_predictions.parquet",
    "XGBoost": "xgboost_predictions.parquet",
    "LSTM": "lstm_predictions.parquet",
    "GRU": "gru_predictions.parquet"
}

prediction_keys = [
    "target",
    "horizon_hours",
    "split",
    "forecast_origin",
    "target_timestamp"
]

def load_predictions(filename):

    data = pd.read_parquet(
        RESULT_DIR / filename
    )

    for column in [
        "forecast_origin",
        "target_timestamp"
    ]:

        data[column] = pd.to_datetime(
            data[column],
            utc=True
        )

    if data.duplicated(prediction_keys).any():

        raise ValueError(
            f"Duplicate predictions: {filename}"
        )

    return data

reference = load_predictions(
    "baseline_forecasting_predictions.parquet"
)

reference = reference.merge(
    selected_baseline[[
        "target",
        "horizon_hours",
        "model"
    ]],
    on=["target", "horizon_hours"],
    how="left",
    validate="many_to_one"
)

reference["Selected_Baseline"] = np.nan

for name in reference["model"].unique():

    mask = reference["model"].eq(name)

    reference.loc[
        mask, "Selected_Baseline"
    ] = reference.loc[mask, name]

combined = reference[
    prediction_keys + [
        "actual",
        "Selected_Baseline"
    ]
].copy()

for model, filename in prediction_files.items():

    data = load_predictions(filename)

    data = data[
        prediction_keys + ["actual", model]
    ].rename(
        columns={"actual": "model_actual"}
    )

    merged = combined.merge(
        data,
        on=prediction_keys,
        how="outer",
        validate="one_to_one",
        indicator=True
    )

    if not merged["_merge"].eq("both").all():

        raise ValueError(
            f"Forecast origin mismatch: {model}"
        )

    if not np.allclose(
        merged["actual"],
        merged["model_actual"],
        rtol=1e-5,
        atol=1e-5
    ):

        raise ValueError(
            f"Actual value mismatch: {model}"
        )

    combined = merged.drop(
        columns=["model_actual", "_merge"]
    )

    print(f"[VERIFIED] {model}: {len(combined)} rows")

if not np.isfinite(
    combined[["actual"] + MODELS].to_numpy()
).all():

    raise ValueError(
        "Non-finite predictions detected"
    )

# ============================================================
# RECOMPUTE RMSE FROM ALIGNED PREDICTIONS
# ============================================================

for key, group in combined.groupby(group_keys):

    target, horizon, split = key

    for model in MODELS:

        rmse = np.sqrt(
            np.mean(
                (
                    group[model].to_numpy(dtype=float)
                    - group["actual"].to_numpy(dtype=float)
                ) ** 2
            )
        )

        mask = (
            comparison["target"].eq(target)
            & comparison["horizon_hours"].eq(horizon)
            & comparison["split"].eq(split)
            & comparison["model"].eq(model)
        )

        stored_rmse = comparison.loc[
            mask, "rmse"
        ].iloc[0]

        if not np.isclose(
            rmse,
            stored_rmse,
            rtol=1e-4,
            atol=1e-5
        ):

            raise ValueError(
                f"RMSE mismatch: {key}, {model}"
            )

print("[VERIFIED] All stored RMSE values")

# ============================================================
# CALCULATE BASELINE SKILL
# ============================================================

baseline_rmse = comparison.loc[
    comparison["model"].eq("Selected_Baseline"),
    group_keys + ["rmse"]
].rename(
    columns={"rmse": "baseline_rmse"}
)

comparison = comparison.merge(
    baseline_rmse,
    on=group_keys,
    validate="many_to_one"
)

comparison["baseline_skill_percent"] = 100 * (
    1
    - comparison["rmse"]
    / comparison["baseline_rmse"]
)

comparison.to_csv(
    RESULT_DIR / "final_model_comparison.csv",
    index=False
)

combined.to_parquet(
    RESULT_DIR / "final_aligned_predictions.parquet",
    index=False
)

# ============================================================
# VALIDATION-BASED MODEL SELECTION
# ============================================================

validation = comparison[
    comparison["split"].eq("validation")
].copy()

test = comparison[
    comparison["split"].eq("test")
].copy()

selected = validation.loc[
    validation.groupby([
        "target",
        "horizon_hours"
    ])["rmse"].idxmin()
].copy()

selected = selected[[
    "target",
    "horizon_hours",
    "model",
    "rmse",
    "r2",
    "baseline_skill_percent"
]].rename(
    columns={
        "rmse": "validation_rmse",
        "r2": "validation_r2",
        "baseline_skill_percent": "validation_skill"
    }
)

selected = selected.merge(
    test,
    on=[
        "target",
        "horizon_hours",
        "model"
    ],
    validate="one_to_one"
)

selected.to_csv(
    RESULT_DIR / "final_selected_models.csv",
    index=False
)

print("\n" + "=" * 75)
print("VALIDATION-SELECTED MODELS")
print("=" * 75)

print(
    selected[[
        "target",
        "horizon_hours",
        "model",
        "validation_rmse",
        "rmse",
        "r2",
        "baseline_skill_percent"
    ]].round(4).to_string(index=False)
)

# ============================================================
# PRACTICAL MODEL SELECTION
# ============================================================

# Sensitivity analysis:
# Prefer climatology/persistence if the best ML model
# improves validation RMSE by less than 1%.

practical = selected.copy()

small_improvement = (
    practical["validation_skill"] < 1.0
)

practical.loc[
    small_improvement, "model"
] = "Selected_Baseline"

practical = practical[[
    "target",
    "horizon_hours",
    "model"
]]

practical = practical.merge(
    validation[[
        "target",
        "horizon_hours",
        "model",
        "rmse",
        "baseline_skill_percent"
    ]].rename(
        columns={
            "rmse": "validation_rmse",
            "baseline_skill_percent": "validation_skill"
        }
    ),
    on=["target", "horizon_hours", "model"],
    validate="one_to_one"
)

practical = practical.merge(
    test,
    on=["target", "horizon_hours", "model"],
    validate="one_to_one"
)

practical.to_csv(
    RESULT_DIR / "final_practical_models.csv",
    index=False
)

print("\nPRACTICAL MODEL SELECTION (1% THRESHOLD)")

print(
    practical[[
        "target",
        "horizon_hours",
        "model",
        "validation_skill",
        "rmse",
        "r2"
    ]].round(4).to_string(index=False)
)

# ============================================================
# DESCRIPTIVE TEST RANKINGS
# ============================================================

test["test_rank"] = test.groupby([
    "target",
    "horizon_hours"
])["rmse"].rank(
    method="min"
)

test.to_csv(
    RESULT_DIR / "final_test_rankings.csv",
    index=False
)

winners = test[
    test["test_rank"].eq(1)
]

wins = winners["model"].value_counts().reindex(
    MODELS,
    fill_value=0
)

ranking_summary = pd.DataFrame({
    "model": MODELS,
    "test_wins": wins.to_numpy()
})

ranking_summary["mean_test_rank"] = (
    ranking_summary["model"].map(
        test.groupby("model")["test_rank"].mean()
    )
)

ranking_summary.to_csv(
    RESULT_DIR / "final_model_ranking_summary.csv",
    index=False
)

print("\nDESCRIPTIVE TEST RANKINGS")

print(
    ranking_summary.round(4).to_string(index=False)
)

# ============================================================
# COMPUTATIONAL PERFORMANCE
# ============================================================

runtime = pd.DataFrame({
    "model": [
        "Random_Forest",
        "XGBoost",
        "LSTM",
        "GRU"
    ],
    "runtime_minutes": [
        102.47,
        7.51,
        55.85,
        53.38
    ],
    "trained_models": [
        15,
        15,
        5,
        5
    ]
})

runtime.to_csv(
    RESULT_DIR / "final_computational_comparison.csv",
    index=False
)

# ============================================================
# SCIENTIFIC FIGURES
# ============================================================

figure_count = 0

for target in TARGETS:

    subset = test[
        test["target"].eq(target)
    ]

    for metric in [
        "rmse",
        "mae",
        "r2",
        "baseline_skill_percent"
    ]:

        fig, ax = plt.subplots(figsize=(10, 6))

        for model in MODELS:

            model_data = subset[
                subset["model"].eq(model)
            ].sort_values("horizon_hours")

            ax.plot(
                model_data["horizon_hours"],
                model_data[metric],
                marker="o",
                linewidth=2,
                color=COLORS[model],
                label=model.replace("_", " ")
            )

        ax.set_xscale("log")
        ax.set_xticks(HORIZONS)

        ax.set_xticklabels([
            "1h", "6h", "24h", "7d", "30d"
        ])

        ax.set_xlabel("Forecast horizon")

        if metric in ["rmse", "mae"]:

            ax.set_ylabel(
                f"{metric.upper()} ({UNITS[target]})"
            )

        elif metric == "r2":

            ax.set_ylabel("R²")

        else:

            ax.set_ylabel("Baseline skill (%)")

            ax.axhline(
                0,
                color="black",
                linestyle="--",
                linewidth=1
            )

        ax.set_title(
            target.replace("_", " ").title()
            + " — Forecast Performance"
        )

        ax.grid(alpha=0.25)
        ax.legend()

        fig.tight_layout()

        fig.savefig(
            FIGURE_DIR
            / f"final_{target}_{metric}.png",
            dpi=300
        )

        plt.close(fig)

        figure_count += 1

# ============================================================
# MODEL SKILL HEATMAP
# ============================================================

for target in TARGETS:

    matrix = test[
        test["target"].eq(target)
    ].pivot(
        index="model",
        columns="horizon_hours",
        values="baseline_skill_percent"
    ).reindex(
        index=MODELS,
        columns=HORIZONS
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    limit = max(
        abs(matrix.to_numpy()).max(),
        1
    )

    im = ax.imshow(
        matrix.to_numpy(),
        cmap="RdYlGn",
        vmin=-limit,
        vmax=limit,
        aspect="auto"
    )

    for i in range(len(MODELS)):

        for j in range(len(HORIZONS)):

            ax.text(
                j,
                i,
                f"{matrix.iloc[i, j]:.1f}%",
                ha="center",
                va="center"
            )

    ax.set_xticks(range(len(HORIZONS)))

    ax.set_xticklabels([
        "1h", "6h", "24h", "7d", "30d"
    ])

    ax.set_yticks(range(len(MODELS)))

    ax.set_yticklabels([
        model.replace("_", " ")
        for model in MODELS
    ])

    ax.set_title(
        target.replace("_", " ").title()
        + " — Baseline Skill"
    )

    fig.colorbar(
        im,
        ax=ax,
        label="RMSE improvement (%)"
    )

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR
        / f"final_{target}_skill_heatmap.png",
        dpi=300
    )

    plt.close(fig)

    figure_count += 1

# ============================================================
# COMPUTATIONAL COMPARISON FIGURE
# ============================================================

fig, ax = plt.subplots(figsize=(9, 5))

bars = ax.bar(
    runtime["model"],
    runtime["runtime_minutes"],
    color=[
        COLORS[model]
        for model in runtime["model"]
    ]
)

ax.bar_label(
    bars,
    fmt="%.2f min",
    padding=4
)

ax.set_ylabel("Total runtime (minutes)")
ax.set_title("Computational Cost of Forecasting Models")
ax.set_ylim(0, runtime["runtime_minutes"].max() * 1.2)

ax.grid(axis="y", alpha=0.25)

fig.tight_layout()

fig.savefig(
    FIGURE_DIR / "final_computational_comparison.png",
    dpi=300
)

plt.close(fig)

figure_count += 1

# ============================================================
# METADATA
# ============================================================

metadata = {
    "models": MODELS,
    "targets": TARGETS,
    "forecast_horizons_hours": HORIZONS,
    "evaluation_records": len(comparison),
    "aligned_prediction_rows": len(combined),
    "primary_selection": "Minimum validation RMSE",
    "practical_selection": (
        "Sensitivity analysis using minimum 1% "
        "validation RMSE improvement over baseline"
    ),
    "test_rankings": "Descriptive only",
    "forecast_origin_alignment": "Verified",
    "actual_target_alignment": "Verified",
    "stored_rmse": "Verified",
    "runtime_source": "Recorded local training logs",
    "scientific_figures": figure_count,
    "limitations": [
        "Single chronological test period",
        "Single random seed for neural networks",
        "Different feature representations across model families",
        "Retrospective meteorological inputs",
        "Hypothetical turbine energy production"
    ]
}

with open(
    RESULT_DIR / "final_comparison_metadata.json",
    "w"
) as f:

    json.dump(metadata, f, indent=4)

print("\n" + "=" * 75)
print("FINAL MODEL COMPARISON COMPLETED")
print("=" * 75)

print("Forecasting approaches:", len(MODELS))
print("Evaluation records:", len(comparison))
print("Aligned prediction rows:", len(combined))
print("Validation-selected experiments:", len(selected))
print("Scientific figures:", figure_count)

print("Results:", RESULT_DIR.resolve())
print("Figures:", FIGURE_DIR.resolve())
