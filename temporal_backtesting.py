import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ============================================================
# CONFIGURATION
# ============================================================

START = time.perf_counter()

RESULT_DIR = Path("results")
FIGURE_DIR = Path("figures")

FIGURE_DIR.mkdir(exist_ok=True)

TIMEZONE = "Asia/Kathmandu"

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

SEASONS = [
    "Winter",
    "Pre-monsoon",
    "Monsoon",
    "Post-monsoon"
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
    "GRU": "#d62728",
    "Practical_Selected": "#9467bd"
}

print("=" * 75)
print("TEMPORAL BACKTESTING AND SEASONAL GENERALIZATION")
print("=" * 75)

# ============================================================
# LOAD ALIGNED PREDICTIONS
# ============================================================

df = pd.read_parquet(
    RESULT_DIR / "final_aligned_predictions.parquet"
)

selection = pd.read_csv(
    RESULT_DIR / "final_practical_models.csv"
)

selection = selection[[
    "target",
    "horizon_hours",
    "model"
]].rename(
    columns={"model": "selected_model"}
)

df = df[
    df["split"].eq("test")
].copy()

df["forecast_origin"] = pd.to_datetime(
    df["forecast_origin"],
    utc=True
)

df["target_timestamp"] = pd.to_datetime(
    df["target_timestamp"],
    utc=True
)

df = df.merge(
    selection,
    on=["target", "horizon_hours"],
    how="left",
    validate="many_to_one"
)

if df["selected_model"].isna().any():
    raise ValueError("Missing selected model")

df["Practical_Selected"] = np.nan

for model in MODELS:

    mask = df["selected_model"].eq(model)

    df.loc[
        mask,
        "Practical_Selected"
    ] = df.loc[mask, model]

ALL_MODELS = MODELS + ["Practical_Selected"]

if not np.isfinite(
    df[["actual"] + ALL_MODELS].to_numpy()
).all():

    raise ValueError("Non-finite predictions")

print("Test prediction rows:", len(df))

# ============================================================
# LOCAL TIME AND SEASONAL CLASSIFICATION
# ============================================================

local_time = df[
    "target_timestamp"
].dt.tz_convert(TIMEZONE)

df["year"] = local_time.dt.year
df["month"] = local_time.dt.month
df["hour"] = local_time.dt.hour

df["year_month"] = (
    local_time.dt.strftime("%Y-%m")
)

season_map = {
    12: "Winter",
    1: "Winter",
    2: "Winter",
    3: "Pre-monsoon",
    4: "Pre-monsoon",
    5: "Pre-monsoon",
    6: "Monsoon",
    7: "Monsoon",
    8: "Monsoon",
    9: "Monsoon",
    10: "Post-monsoon",
    11: "Post-monsoon"
}

df["season"] = df["month"].map(
    season_map
)

df["time_of_day"] = pd.cut(
    df["hour"],
    bins=[-1, 5, 11, 17, 23],
    labels=[
        "Night",
        "Morning",
        "Afternoon",
        "Evening"
    ]
)

print("Timezone:", TIMEZONE)

print(
    "Target period:",
    local_time.min(),
    "to",
    local_time.max()
)

# ============================================================
# METRICS
# ============================================================

def calculate_metrics(actual, predicted):

    actual = np.asarray(
        actual,
        dtype=np.float64
    )

    predicted = np.asarray(
        predicted,
        dtype=np.float64
    )

    errors = predicted - actual

    rmse = np.sqrt(
        mean_squared_error(
            actual,
            predicted
        )
    )

    return {
        "observations": len(actual),

        "actual_mean": float(
            np.mean(actual)
        ),

        "predicted_mean": float(
            np.mean(predicted)
        ),

        "mae": float(
            mean_absolute_error(
                actual,
                predicted
            )
        ),

        "rmse": float(rmse),

        "r2": (
            float(r2_score(actual, predicted))
            if len(actual) > 1
            and np.var(actual) > 0
            else np.nan
        ),

        "bias": float(
            np.mean(errors)
        ),

        "relative_bias_percent": (
            float(
                100 * np.mean(errors)
                / np.mean(actual)
            )
            if np.mean(actual) > 0
            else np.nan
        ),

        "nrmse_percent": (
            float(
                100 * rmse
                / np.mean(actual)
            )
            if np.mean(actual) > 0
            else np.nan
        ),

        "error_std": float(
            np.std(errors)
        ),

        "error_p05": float(
            np.quantile(errors, 0.05)
        ),

        "error_p50": float(
            np.quantile(errors, 0.50)
        ),

        "error_p95": float(
            np.quantile(errors, 0.95)
        )
    }

# ============================================================
# GROUPED BACKTESTING
# ============================================================

def evaluate_groups(group_column):

    records = []

    groups = df.groupby(
        [
            "target",
            "horizon_hours",
            group_column
        ],
        observed=True
    )

    for key, group in groups:

        target, horizon, period = key

        actual = group[
            "actual"
        ].to_numpy()

        baseline_rmse = np.sqrt(
            mean_squared_error(
                actual,
                group["Selected_Baseline"]
            )
        )

        for model in ALL_MODELS:

            metrics = calculate_metrics(
                actual,
                group[model].to_numpy()
            )

            metrics.update({
                "target": target,
                "horizon_hours": horizon,
                group_column: period,
                "model": model,
                "baseline_rmse": baseline_rmse,

                "baseline_skill_percent": (
                    100 * (
                        1
                        - metrics["rmse"]
                        / baseline_rmse
                    )
                    if baseline_rmse > 0
                    else np.nan
                )
            })

            records.append(metrics)

    return pd.DataFrame(records)

analyses = {
    "monthly": "month",
    "seasonal": "season",
    "annual": "year",
    "hourly": "hour",
    "diurnal": "time_of_day",
    "year_month": "year_month"
}

results = {}

for name, column in analyses.items():

    result = evaluate_groups(column)

    results[name] = result

    path = (
        RESULT_DIR
        / f"backtesting_{name}_metrics.csv"
    )

    result.to_csv(
        path,
        index=False
    )

    print(
        f"[OK] {name}: "
        f"{len(result)} evaluation records"
    )

# ============================================================
# SELECTED MODEL SUMMARY
# ============================================================

seasonal = results["seasonal"]

selected_seasonal = seasonal[
    seasonal["model"].eq(
        "Practical_Selected"
    )
].copy()

selected_seasonal.to_csv(
    RESULT_DIR
    / "backtesting_selected_seasonal.csv",
    index=False
)

annual = results["annual"].copy()

annual = annual[
    annual["year"].isin([2024, 2025])
].copy()

annual.to_csv(
    RESULT_DIR / "backtesting_annual_metrics.csv",
    index=False
)

results["annual"] = annual

selected_annual = annual[
    annual["model"].eq(
        "Practical_Selected"
    )
].copy()

selected_annual.to_csv(
    RESULT_DIR
    / "backtesting_selected_annual.csv",
    index=False
)

print("\n" + "=" * 75)
print("24-HOUR SEASONAL PERFORMANCE")
print("=" * 75)

print(
    selected_seasonal.loc[
        selected_seasonal[
            "horizon_hours"
        ].eq(24),
        [
            "target",
            "season",
            "observations",
            "mae",
            "rmse",
            "r2",
            "bias",
            "baseline_skill_percent"
        ]
    ].round(4).to_string(index=False)
)

print("\n" + "=" * 75)
print("ANNUAL PERFORMANCE: SELECTED MODELS")
print("=" * 75)

print(
    selected_annual[[
        "target",
        "horizon_hours",
        "year",
        "observations",
        "rmse",
        "r2",
        "baseline_skill_percent"
    ]].round(4).to_string(index=False)
)

# ============================================================
# MONTHLY GENERALIZATION SUMMARY
# ============================================================

monthly = results["monthly"]

selected_monthly = monthly[
    monthly["model"].eq(
        "Practical_Selected"
    )
].copy()

summary_records = []

for key, group in selected_monthly.groupby([
    "target",
    "horizon_hours"
]):

    target, horizon = key

    best = group.loc[
        group["rmse"].idxmin()
    ]

    worst = group.loc[
        group["rmse"].idxmax()
    ]

    summary_records.append({
        "target": target,
        "horizon_hours": horizon,

        "lowest_rmse_month": int(
            best["month"]
        ),

        "lowest_monthly_rmse": best["rmse"],

        "highest_rmse_month": int(
            worst["month"]
        ),

        "highest_monthly_rmse": worst["rmse"],

        "monthly_rmse_mean": (
            group["rmse"].mean()
        ),

        "monthly_rmse_std": (
            group["rmse"].std()
        ),

        "months_beating_baseline": int(
            (
                group[
                    "baseline_skill_percent"
                ] > 0
            ).sum()
        ),

        "months_evaluated": len(group)
    })

generalization = pd.DataFrame(
    summary_records
)

generalization.to_csv(
    RESULT_DIR
    / "backtesting_generalization_summary.csv",
    index=False
)

print("\n" + "=" * 75)
print("MONTHLY GENERALIZATION SUMMARY")
print("=" * 75)

print(
    generalization.round(4)
    .to_string(index=False)
)

# ============================================================
# FIGURE 1: MONTHLY RMSE
# ============================================================

figure_count = 0

MONTH_LABELS = [
    "Jan", "Feb", "Mar", "Apr",
    "May", "Jun", "Jul", "Aug",
    "Sep", "Oct", "Nov", "Dec"
]

for target in TARGETS:

    subset = monthly[
        monthly["target"].eq(target)
        & monthly["horizon_hours"].eq(24)
    ]

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    for model in MODELS:

        data = subset[
            subset["model"].eq(model)
        ].sort_values("month")

        ax.plot(
            data["month"],
            data["rmse"],
            marker="o",
            linewidth=1.8,
            color=COLORS[model],
            label=model.replace("_", " ")
        )

    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(MONTH_LABELS)

    ax.set_ylabel(
        f"RMSE ({UNITS[target]})"
    )

    ax.set_title(
        f"Monthly 24-hour forecasting: "
        f"{target.replace('_', ' ').title()}"
    )

    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR
        / f"backtesting_{target}_monthly_rmse.png",
        dpi=300
    )

    plt.close(fig)

    figure_count += 1

# ============================================================
# FIGURE 2: SEASONAL SKILL HEATMAP
# ============================================================

for target in TARGETS:

    matrix = selected_seasonal[
        selected_seasonal["target"].eq(target)
    ].pivot(
        index="season",
        columns="horizon_hours",
        values="baseline_skill_percent"
    ).reindex(
        index=SEASONS,
        columns=HORIZONS
    )

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    limit = max(
        np.nanmax(
            np.abs(matrix.to_numpy())
        ),
        1
    )

    im = ax.imshow(
        matrix.to_numpy(),
        cmap="RdYlGn",
        vmin=-limit,
        vmax=limit,
        aspect="auto"
    )

    for i in range(len(SEASONS)):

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

    ax.set_yticks(range(len(SEASONS)))
    ax.set_yticklabels(SEASONS)

    ax.set_title(
        f"Seasonal forecasting skill: "
        f"{target.replace('_', ' ').title()}"
    )

    fig.colorbar(
        im,
        ax=ax,
        label="RMSE improvement (%)"
    )

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR
        / f"backtesting_{target}_seasonal_skill.png",
        dpi=300
    )

    plt.close(fig)

    figure_count += 1

# ============================================================
# FIGURE 3: DIURNAL RMSE
# ============================================================

hourly = results["hourly"]

for target in TARGETS:

    subset = hourly[
        hourly["target"].eq(target)
        & hourly["model"].eq(
            "Practical_Selected"
        )
    ]

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    for horizon in [1, 6, 24]:

        data = subset[
            subset["horizon_hours"].eq(
                horizon
            )
        ].sort_values("hour")

        ax.plot(
            data["hour"],
            data["rmse"],
            marker="o",
            label=f"{horizon}h"
        )

    ax.set_xticks(range(0, 24, 2))

    ax.set_xlabel(
        "Target hour — Nepal local time"
    )

    ax.set_ylabel(
        f"RMSE ({UNITS[target]})"
    )

    ax.set_title(
        f"Diurnal forecasting error: "
        f"{target.replace('_', ' ').title()}"
    )

    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR
        / f"backtesting_{target}_diurnal_rmse.png",
        dpi=300
    )

    plt.close(fig)

    figure_count += 1

# ============================================================
# FIGURE 4: ANNUAL GENERALIZATION
# ============================================================

for target in TARGETS:

    subset = selected_annual[
        selected_annual["target"].eq(target)
    ]

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    for year in sorted(
        subset["year"].unique()
    ):

        data = subset[
            subset["year"].eq(year)
        ].sort_values("horizon_hours")

        ax.plot(
            data["horizon_hours"],
            data["rmse"],
            marker="o",
            label=str(year)
        )

    ax.set_xscale("log")
    ax.set_xticks(HORIZONS)

    ax.set_xticklabels([
        "1h", "6h", "24h", "7d", "30d"
    ])

    ax.set_xlabel("Forecast horizon")

    ax.set_ylabel(
        f"RMSE ({UNITS[target]})"
    )

    ax.set_title(
        f"Annual generalization: "
        f"{target.replace('_', ' ').title()}"
    )

    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR
        / f"backtesting_{target}_annual_rmse.png",
        dpi=300
    )

    plt.close(fig)

    figure_count += 1

# ============================================================
# FIGURE 5: SEASONAL FORECAST BIAS
# ============================================================

for target in TARGETS:

    matrix = selected_seasonal[
        selected_seasonal["target"].eq(target)
    ].pivot(
        index="season",
        columns="horizon_hours",
        values="relative_bias_percent"
    ).reindex(
        index=SEASONS,
        columns=HORIZONS
    )

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    limit = max(
        np.nanmax(
            np.abs(matrix.to_numpy())
        ),
        1
    )

    im = ax.imshow(
        matrix.to_numpy(),
        cmap="RdBu_r",
        vmin=-limit,
        vmax=limit,
        aspect="auto"
    )

    for i in range(len(SEASONS)):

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

    ax.set_yticks(range(len(SEASONS)))
    ax.set_yticklabels(SEASONS)

    ax.set_title(
        f"Seasonal forecast bias: "
        f"{target.replace('_', ' ').title()}"
    )

    fig.colorbar(
        im,
        ax=ax,
        label="Relative bias (%)"
    )

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR
        / f"backtesting_{target}_seasonal_bias.png",
        dpi=300
    )

    plt.close(fig)

    figure_count += 1

# ============================================================
# METADATA
# ============================================================

metadata = {
    "analysis": "Temporal backtesting",
    "evaluation_split": "test",
    "timezone": TIMEZONE,
    "prediction_rows": len(df),
    "forecast_horizons_hours": HORIZONS,
    "targets": TARGETS,
    "models": ALL_MODELS,
    "grouping_timestamp": "target_timestamp",
    "grouping_variables": analyses,
    "season_definition": season_map,
    "selection_source": (
        "final_practical_models.csv"
    ),
    "scientific_figures": figure_count,
    "limitations": [
        "Fixed trained models, not rolling retraining",
        "Retrospective meteorological inputs",
        "Temporal dependence between forecast errors",
        "Unequal sample counts across horizons",
        "Local calendar boundary effects",
        "Monthly RMSE depends on resource intensity",
        "No measured turbine generation"
    ]
}

with open(
    RESULT_DIR
    / "temporal_backtesting_metadata.json",
    "w"
) as f:

    json.dump(
        metadata,
        f,
        indent=4
    )

print("\n" + "=" * 75)
print("TEMPORAL BACKTESTING COMPLETED")
print("=" * 75)

print("Test prediction rows:", len(df))
print("Analysis categories:", len(analyses))

print(
    "Grouped evaluation records:",
    sum(
        len(result)
        for result in results.values()
    )
)

print("Scientific figures:", figure_count)

print(
    "Runtime (seconds):",
    round(
        time.perf_counter() - START,
        2
    )
)

print("Results:", RESULT_DIR.resolve())
print("Figures:", FIGURE_DIR.resolve())
