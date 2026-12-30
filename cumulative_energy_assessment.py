import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

START = time.perf_counter()

RESULT_DIR = Path("results")
FIGURE_DIR = Path("figures")

FIGURE_DIR.mkdir(exist_ok=True)

HORIZONS = [1, 6, 24, 168, 720]

MODELS = [
    "Selected_Baseline",
    "Random_Forest",
    "XGBoost",
    "LSTM",
    "GRU"
]

WINDOWS = {
    "Daily": 24,
    "Weekly": 168,
    "Monthly_30d": 720
}

MAX_HOURLY_ENERGY = 1000 * 0.97 * 0.95

print("=" * 75)
print("CUMULATIVE WIND ENERGY ASSESSMENT")
print("=" * 75)

# ============================================================
# LOAD ENERGY FORECASTS
# ============================================================

df = pd.read_parquet(
    RESULT_DIR / "final_aligned_predictions.parquet"
)

df = df[
    df["target"].eq("energy")
    & df["split"].eq("test")
].copy()

for column in [
    "forecast_origin",
    "target_timestamp"
]:

    df[column] = pd.to_datetime(
        df[column],
        utc=True
    )

selection = pd.read_csv(
    RESULT_DIR / "final_practical_models.csv"
)

selection = selection[
    selection["target"].eq("energy")
]

selection = selection.set_index(
    "horizon_hours"
)["model"].to_dict()

df["Practical_Selected"] = np.nan

for horizon, model in selection.items():

    mask = df["horizon_hours"].eq(horizon)

    df.loc[
        mask,
        "Practical_Selected"
    ] = df.loc[mask, model]

ALL_MODELS = MODELS + ["Practical_Selected"]

if not np.isfinite(
    df[["actual"] + ALL_MODELS].to_numpy()
).all():

    raise ValueError("Non-finite energy predictions")

print("Hourly energy forecast rows:", len(df))

# ============================================================
# METRICS
# ============================================================

def calculate_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    error = predicted - actual

    rmse = np.sqrt(
        np.mean(error ** 2)
    )

    denominator = np.sum(
        (actual - actual.mean()) ** 2
    )

    return {
        "observations": len(actual),

        "actual_mean_kwh": actual.mean(),

        "predicted_mean_kwh": predicted.mean(),

        "actual_total_kwh": actual.sum(),

        "predicted_total_kwh": predicted.sum(),

        "mae_kwh": np.mean(np.abs(error)),

        "rmse_kwh": rmse,

        "bias_kwh": error.mean(),

        "relative_total_bias_percent": (
            100 * error.sum() / actual.sum()
            if actual.sum() > 0
            else np.nan
        ),

        "nrmse_percent": (
            100 * rmse / actual.mean()
            if actual.mean() > 0
            else np.nan
        ),

        "r2": (
            1 - np.sum(error ** 2) / denominator
            if len(actual) > 1 and denominator > 0
            else np.nan
        )
    }

# ============================================================
# COMMON TARGET PERIOD
# ============================================================

# Use identical target timestamps for all forecast horizons.
# This prevents differences in evaluation periods from
# influencing cumulative energy comparisons.

timestamp_sets = []

for horizon in HORIZONS:

    group = df[
        df["horizon_hours"].eq(horizon)
    ]

    if group["target_timestamp"].duplicated().any():

        raise ValueError(
            f"Duplicate target timestamps: {horizon}h"
        )

    timestamp_sets.append(
        set(group["target_timestamp"])
    )

common_timestamps = sorted(
    set.intersection(*timestamp_sets)
)

if not common_timestamps:

    raise ValueError("No common evaluation timestamps")

common = df[
    df["target_timestamp"].isin(common_timestamps)
].copy()

print(
    "Common hourly timestamps:",
    len(common_timestamps)
)

print(
    "Common evaluation period:",
    common_timestamps[0],
    "to",
    common_timestamps[-1]
)

reference = common.pivot(
    index="target_timestamp",
    columns="horizon_hours",
    values="actual"
)

if not np.allclose(
    reference.to_numpy(),
    reference.iloc[:, [0]].to_numpy()
):

    raise ValueError(
        "Reference energy differs between horizons"
    )

print("Common reference alignment: VERIFIED")

# ============================================================
# NON-OVERLAPPING CUMULATIVE WINDOWS
# ============================================================

window_records = []
performance_records = []

for horizon in HORIZONS:

    group = common[
        common["horizon_hours"].eq(horizon)
    ].sort_values(
        "target_timestamp"
    ).reset_index(drop=True)

    differences = group[
        "target_timestamp"
    ].diff().dropna()

    if not differences.eq(
        pd.Timedelta(hours=1)
    ).all():

        raise ValueError(
            f"Non-continuous hourly series: {horizon}h"
        )

    for period, hours in WINDOWS.items():

        number_windows = len(group) // hours

        if number_windows == 0:

            continue

        usable = group.iloc[
            :number_windows * hours
        ].copy()

        usable["window_id"] = (
            np.arange(len(usable)) // hours
        )

        aggregated = usable.groupby(
            "window_id"
        )[["actual"] + ALL_MODELS].sum()

        boundaries = usable.groupby(
            "window_id"
        )["target_timestamp"].agg(
            ["min", "max"]
        )

        aggregated = aggregated.join(
            boundaries
        ).reset_index()

        baseline_rmse = np.sqrt(
            np.mean(
                (
                    aggregated["Selected_Baseline"]
                    - aggregated["actual"]
                ) ** 2
            )
        )

        for model in ALL_MODELS:

            actual = aggregated[
                "actual"
            ].to_numpy(dtype=float)

            predicted = aggregated[
                model
            ].to_numpy(dtype=float)

            metrics = calculate_metrics(
                actual,
                predicted
            )

            metrics.update({
                "horizon_hours": horizon,
                "aggregation_period": period,
                "aggregation_hours": hours,
                "model": model,
                "baseline_rmse_kwh": baseline_rmse,

                "baseline_skill_percent": (
                    100 * (
                        1
                        - metrics["rmse_kwh"]
                        / baseline_rmse
                    )
                    if baseline_rmse > 0
                    else np.nan
                )
            })

            performance_records.append(metrics)

            for i, row in aggregated.iterrows():

                window_records.append({
                    "horizon_hours": horizon,
                    "aggregation_period": period,
                    "aggregation_hours": hours,
                    "window_id": int(row["window_id"]),
                    "window_start": row["min"],
                    "window_end": row["max"],
                    "model": model,
                    "actual_kwh": row["actual"],
                    "predicted_kwh": row[model],
                    "error_kwh": (
                        row[model] - row["actual"]
                    )
                })

        print(
            f"[OK] {horizon}h | {period}: "
            f"{number_windows} complete windows"
        )

performance = pd.DataFrame(
    performance_records
)

windows = pd.DataFrame(
    window_records
)

performance.to_csv(
    RESULT_DIR / "cumulative_energy_metrics.csv",
    index=False
)

windows.to_parquet(
    RESULT_DIR / "cumulative_energy_windows.parquet",
    index=False
)

# ============================================================
# SELECTED MODEL PERFORMANCE
# ============================================================

selected = performance[
    performance["model"].eq("Practical_Selected")
].copy()

selected.to_csv(
    RESULT_DIR / "cumulative_energy_selected_models.csv",
    index=False
)

print("\n" + "=" * 75)
print("CUMULATIVE ENERGY PERFORMANCE")
print("=" * 75)

print(
    selected[[
        "horizon_hours",
        "aggregation_period",
        "observations",
        "actual_mean_kwh",
        "predicted_mean_kwh",
        "rmse_kwh",
        "nrmse_percent",
        "relative_total_bias_percent",
        "baseline_skill_percent"
    ]].round(4).to_string(index=False)
)

# ============================================================
# ANNUAL ENERGY ACCOUNTING
# ============================================================

annual_records = []

# UTC calendar years are used to match the
# original chronological dataset boundaries.

common["year"] = common[
    "target_timestamp"
].dt.year

for key, group in common.groupby([
    "horizon_hours",
    "year"
]):

    horizon, year = key

    hours = len(group)

    expected_hours = int(
        (
            pd.Timestamp(
                f"{year + 1}-01-01",
                tz="UTC"
            )
            - pd.Timestamp(
                f"{year}-01-01",
                tz="UTC"
            )
        ) / pd.Timedelta(hours=1)
    )

    actual = group["actual"].sum()

    for model in ALL_MODELS:

        predicted = group[model].sum()

        annual_records.append({
            "horizon_hours": horizon,
            "year": year,
            "model": model,
            "observed_hours": hours,
            "calendar_year_hours": expected_hours,

            "complete_calendar_year": (
                hours == expected_hours
            ),

            "coverage_percent": (
                100 * hours / expected_hours
            ),

            "actual_energy_mwh": actual / 1000,

            "predicted_energy_mwh": predicted / 1000,

            "energy_error_mwh": (
                predicted - actual
            ) / 1000,

            "relative_error_percent": (
                100 * (predicted - actual) / actual
                if actual > 0
                else np.nan
            ),

            "actual_capacity_factor_percent": (
                100 * actual / (1000 * hours)
            ),

            "predicted_capacity_factor_percent": (
                100 * predicted / (1000 * hours)
            )
        })

annual = pd.DataFrame(
    annual_records
)

annual.to_csv(
    RESULT_DIR / "cumulative_energy_annual.csv",
    index=False
)

print("\n" + "=" * 75)
print("ANNUAL ENERGY ACCOUNTING")
print("=" * 75)

print(
    annual.loc[
        annual["model"].eq("Practical_Selected"),
        [
            "horizon_hours",
            "year",
            "observed_hours",
            "coverage_percent",
            "actual_energy_mwh",
            "predicted_energy_mwh",
            "relative_error_percent",
            "actual_capacity_factor_percent"
        ]
    ].round(4).to_string(index=False)
)

# ============================================================
# TOTAL ENERGY BIAS
# ============================================================

total_records = []

for horizon, group in common.groupby(
    "horizon_hours"
):

    actual = group["actual"].sum()

    for model in ALL_MODELS:

        predicted = group[model].sum()

        total_records.append({
            "horizon_hours": horizon,
            "model": model,
            "hours": len(group),
            "actual_energy_mwh": actual / 1000,
            "predicted_energy_mwh": predicted / 1000,

            "relative_error_percent": (
                100 * (predicted - actual) / actual
                if actual > 0
                else np.nan
            )
        })

total = pd.DataFrame(total_records)

total.to_csv(
    RESULT_DIR / "cumulative_energy_total_bias.csv",
    index=False
)

print("\nTOTAL ENERGY BIAS: SELECTED MODELS")

print(
    total[
        total["model"].eq("Practical_Selected")
    ].round(4).to_string(index=False)
)

# ============================================================
# SCIENTIFIC FIGURES
# ============================================================

figure_count = 0

# Figure 1-3: Aggregated forecast error

for period in WINDOWS:

    subset = performance[
        performance["aggregation_period"].eq(period)
    ]

    fig, ax = plt.subplots(figsize=(10, 6))

    for model in MODELS:

        data = subset[
            subset["model"].eq(model)
        ].sort_values("horizon_hours")

        ax.plot(
            data["horizon_hours"],
            data["nrmse_percent"],
            marker="o",
            label=model.replace("_", " ")
        )

    ax.set_xscale("log")
    ax.set_xticks(HORIZONS)

    ax.set_xticklabels([
        "1h", "6h", "24h", "7d", "30d"
    ])

    ax.set_xlabel("Hourly forecast lead time")
    ax.set_ylabel("Aggregated NRMSE (%)")

    ax.set_title(
        f"{period.replace('_', ' ')} Energy "
        "Aggregation Error"
    )

    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR
        / f"cumulative_energy_{period.lower()}_nrmse.png",
        dpi=300
    )

    plt.close(fig)

    figure_count += 1

# Figure 4-6: Actual versus predicted energy windows

for period in WINDOWS:

    subset = windows[
        windows["aggregation_period"].eq(period)
        & windows["horizon_hours"].eq(24)
        & windows["model"].eq("Practical_Selected")
    ].sort_values("window_start")

    fig, ax = plt.subplots(figsize=(13, 6))

    ax.plot(
        subset["window_start"],
        subset["actual_kwh"] / 1000,
        color="black",
        label="Reference"
    )

    ax.plot(
        subset["window_start"],
        subset["predicted_kwh"] / 1000,
        label="Aggregated 24h-ahead forecasts"
    )

    ax.set_ylabel("Energy (MWh)")

    ax.set_title(
        f"{period.replace('_', ' ')} "
        "Energy Production"
    )

    ax.grid(alpha=0.25)
    ax.legend()

    fig.autofmt_xdate()
    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR
        / f"cumulative_energy_{period.lower()}_series.png",
        dpi=300
    )

    plt.close(fig)

    figure_count += 1

# Figure 7: Cumulative energy trajectories

fig, ax = plt.subplots(figsize=(13, 7))

reference_group = common[
    common["horizon_hours"].eq(1)
].sort_values("target_timestamp")

ax.plot(
    reference_group["target_timestamp"],
    reference_group["actual"].cumsum() / 1000,
    color="black",
    linewidth=3,
    label="Reference"
)

for horizon in HORIZONS:

    group = common[
        common["horizon_hours"].eq(horizon)
    ].sort_values("target_timestamp")

    ax.plot(
        group["target_timestamp"],
        group["Practical_Selected"].cumsum() / 1000,
        label=f"{horizon}h lead time"
    )

ax.set_ylabel("Cumulative energy (MWh)")
ax.set_title("Cumulative Wind Energy Production")

ax.grid(alpha=0.25)
ax.legend()

fig.autofmt_xdate()
fig.tight_layout()

fig.savefig(
    FIGURE_DIR / "cumulative_energy_trajectories.png",
    dpi=300
)

plt.close(fig)

figure_count += 1

# Figure 8: Total energy bias

fig, ax = plt.subplots(figsize=(10, 6))

for model in MODELS:

    subset = total[
        total["model"].eq(model)
    ].sort_values("horizon_hours")

    ax.plot(
        subset["horizon_hours"],
        subset["relative_error_percent"],
        marker="o",
        label=model.replace("_", " ")
    )

ax.axhline(
    0,
    linestyle="--",
    color="black"
)

ax.set_xscale("log")
ax.set_xticks(HORIZONS)

ax.set_xticklabels([
    "1h", "6h", "24h", "7d", "30d"
])

ax.set_xlabel("Hourly forecast lead time")
ax.set_ylabel("Total energy bias (%)")
ax.set_title("Long-Term Energy Accounting Bias")

ax.grid(alpha=0.25)
ax.legend()

fig.tight_layout()

fig.savefig(
    FIGURE_DIR / "cumulative_energy_total_bias.png",
    dpi=300
)

plt.close(fig)

figure_count += 1

# Figure 9: Aggregation error heatmap

matrix = selected.pivot(
    index="aggregation_period",
    columns="horizon_hours",
    values="nrmse_percent"
).reindex(
    index=list(WINDOWS),
    columns=HORIZONS
)

fig, ax = plt.subplots(figsize=(10, 5))

im = ax.imshow(
    matrix.to_numpy(),
    cmap="YlOrRd",
    aspect="auto"
)

for i in range(len(WINDOWS)):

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

ax.set_yticks(range(len(WINDOWS)))
ax.set_yticklabels(list(WINDOWS))

ax.set_xlabel("Hourly forecast lead time")

ax.set_title(
    "Cumulative Energy Forecast Error"
)

fig.colorbar(
    im,
    ax=ax,
    label="NRMSE (%)"
)

fig.tight_layout()

fig.savefig(
    FIGURE_DIR / "cumulative_energy_error_heatmap.png",
    dpi=300
)

plt.close(fig)

figure_count += 1

# ============================================================
# METADATA
# ============================================================

metadata = {
    "analysis": "Rolling forecast energy aggregation",

    "evaluation_split": "test",

    "forecast_horizons_hours": HORIZONS,

    "aggregation_windows_hours": WINDOWS,

    "common_hourly_timestamps": len(common_timestamps),

    "common_period_start": str(common_timestamps[0]),

    "common_period_end": str(common_timestamps[-1]),

    "window_type": "Non-overlapping fixed-duration windows",

    "annual_accounting_timezone": "UTC",

    "rated_power_kw": 1000,

    "maximum_hourly_energy_kwh": MAX_HOURLY_ENERGY,

    "performance_records": len(performance),

    "aggregated_window_records": len(windows),

    "annual_records": len(annual),

    "scientific_figures": figure_count,

    "limitations": [
        "Aggregated rolling forecasts are not single-origin trajectories",
        "Common evaluation period excludes some boundary observations",
        "Incomplete calendar years are explicitly identified",
        "Thirty-day windows are not calendar months",
        "Forecast errors remain temporally correlated",
        "Hourly prediction intervals cannot simply be summed",
        "Turbine production is hypothetical",
        "No measured turbine generation"
    ]
}

with open(
    RESULT_DIR / "cumulative_energy_metadata.json",
    "w"
) as f:

    json.dump(metadata, f, indent=4)

print("\n" + "=" * 75)
print("CUMULATIVE ENERGY ASSESSMENT COMPLETED")
print("=" * 75)

print(
    "Common hourly timestamps:",
    len(common_timestamps)
)

print(
    "Performance records:",
    len(performance)
)

print(
    "Aggregated window records:",
    len(windows)
)

print(
    "Annual records:",
    len(annual)
)

print(
    "Scientific figures:",
    figure_count
)

print(
    "Runtime (seconds):",
    round(time.perf_counter() - START, 2)
)
