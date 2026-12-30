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

MODELS = [
    "Selected_Baseline",
    "Random_Forest",
    "XGBoost",
    "LSTM",
    "GRU"
]

HORIZONS = [1, 6, 24, 168, 720]

# Hypothetical low-wind turbine configuration

RATED_POWER = 1000.0
CUT_IN = 2.0
RATED_SPEED = 8.0
CUT_OUT = 25.0

REFERENCE_DENSITY = 1.225
AVAILABILITY = 0.97
ELECTRICAL_EFFICIENCY = 0.95
TIME_STEP = 1.0

MAX_ENERGY = (
    RATED_POWER
    * AVAILABILITY
    * ELECTRICAL_EFFICIENCY
    * TIME_STEP
)

print("=" * 75)
print("PHYSICAL CONSISTENCY OF WIND FORECASTS")
print("=" * 75)

# ============================================================
# LOAD FORECASTS
# ============================================================

df = pd.read_parquet(
    RESULT_DIR / "final_aligned_predictions.parquet"
)

df = df[df["split"].eq("test")].copy()

for column in ["forecast_origin", "target_timestamp"]:

    df[column] = pd.to_datetime(
        df[column],
        utc=True
    )

KEYS = [
    "forecast_origin",
    "target_timestamp",
    "horizon_hours"
]

if df.duplicated(KEYS + ["target"]).any():

    raise ValueError("Duplicate forecast records")

wide = df.pivot(
    index=KEYS,
    columns="target",
    values=["actual"] + MODELS
)

wide.columns = [
    f"{model}_{target}"
    for model, target in wide.columns
]

wide = wide.reset_index()

if wide.isna().any().any():

    raise ValueError("Incomplete target alignment")

print("Aligned multi-target forecasts:", len(wide))

# ============================================================
# LOAD ATMOSPHERIC DENSITY
# ============================================================

density = pd.read_parquet(
    "data/processed/ml/sailung_temporal_features.parquet",
    columns=[
        "nasa_air_density_moist"
    ]
)

# Timestamp may be stored as a column or index

if isinstance(density.index, pd.DatetimeIndex):

    density = density.reset_index()

    density = density.rename(
        columns={density.columns[0]: "timestamp"}
    )

else:

    source = pd.read_parquet(
        "data/processed/ml/sailung_temporal_features.parquet"
    )

    timestamp_column = next(
        (
            column
            for column in ["timestamp_utc", "timestamp"]
            if column in source.columns
        ),
        None
    )

    if timestamp_column is None:

        raise ValueError("Timestamp column not found")

    density = source[[
        timestamp_column,
        "nasa_air_density_moist"
    ]].rename(
        columns={timestamp_column: "timestamp"}
    )

    del source

density["timestamp"] = pd.to_datetime(
    density["timestamp"],
    utc=True
)

density = density.rename(
    columns={
        "nasa_air_density_moist": "origin_density"
    }
)

wide = wide.merge(
    density.rename(
        columns={"timestamp": "forecast_origin"}
    ),
    on="forecast_origin",
    how="left",
    validate="many_to_one"
)

if (
    not np.isfinite(wide["origin_density"]).all()
    or (wide["origin_density"] <= 0).any()
):

    raise ValueError("Invalid origin density")

print("Density alignment: VERIFIED")

# ============================================================
# PRACTICAL MODEL SELECTION
# ============================================================

selection = pd.read_csv(
    RESULT_DIR / "final_practical_models.csv"
)

for target in [
    "wind_speed",
    "power_density",
    "energy"
]:

    wide[f"Practical_Selected_{target}"] = np.nan

    for horizon in HORIZONS:

        model = selection.loc[
            selection["target"].eq(target)
            & selection["horizon_hours"].eq(horizon),
            "model"
        ].iloc[0]

        mask = wide["horizon_hours"].eq(horizon)

        wide.loc[
            mask,
            f"Practical_Selected_{target}"
        ] = wide.loc[
            mask,
            f"{model}_{target}"
        ]

ALL_MODELS = MODELS + ["Practical_Selected"]

# ============================================================
# PHYSICAL RECONSTRUCTION
# ============================================================

def wind_power_density(speed, rho):

    speed = np.maximum(speed, 0)

    return 0.5 * rho * speed ** 3


def turbine_energy(speed, rho):

    speed = np.maximum(speed, 0)

    equivalent_speed = speed * (
        rho / REFERENCE_DENSITY
    ) ** (1 / 3)

    fraction = (
        equivalent_speed ** 3 - CUT_IN ** 3
    ) / (
        RATED_SPEED ** 3 - CUT_IN ** 3
    )

    fraction = np.clip(fraction, 0, 1)

    power = RATED_POWER * fraction

    operating = (
        (speed >= CUT_IN)
        & (speed < CUT_OUT)
    )

    power = np.where(
        operating,
        power,
        0.0
    )

    return (
        power
        * AVAILABILITY
        * ELECTRICAL_EFFICIENCY
        * TIME_STEP
    )


def metrics(actual, predicted):

    error = predicted - actual

    denominator = np.sum(
        (actual - np.mean(actual)) ** 2
    )

    return {
        "mae": np.mean(np.abs(error)),
        "rmse": np.sqrt(np.mean(error ** 2)),
        "bias": np.mean(error),
        "r2": (
            1 - np.sum(error ** 2) / denominator
            if denominator > 0
            else np.nan
        )
    }

# ============================================================
# EVALUATE DIRECT AND PHYSICAL FORECASTS
# ============================================================

performance_records = []
consistency_records = []
prediction_frames = []

for horizon, group in wide.groupby("horizon_hours"):

    rho = group["origin_density"].to_numpy(
        dtype=float
    )

    for model in ALL_MODELS:

        speed = group[
            f"{model}_wind_speed"
        ].to_numpy(dtype=float)

        direct_wpd = group[
            f"{model}_power_density"
        ].to_numpy(dtype=float)

        direct_energy = group[
            f"{model}_energy"
        ].to_numpy(dtype=float)

        physical_wpd = wind_power_density(
            speed, rho
        )

        physical_energy = turbine_energy(
            speed, rho
        )

        consistency_records.append({
            "model": model,
            "horizon_hours": horizon,
            "observations": len(group),

            "wpd_disagreement_mae": np.mean(
                np.abs(direct_wpd - physical_wpd)
            ),

            "energy_disagreement_mae": np.mean(
                np.abs(direct_energy - physical_energy)
            ),

            "wpd_disagreement_rmse": np.sqrt(
                np.mean(
                    (direct_wpd - physical_wpd) ** 2
                )
            ),

            "energy_disagreement_rmse": np.sqrt(
                np.mean(
                    (direct_energy - physical_energy) ** 2
                )
            ),

            "negative_speed_count": int(
                (speed < 0).sum()
            ),

            "negative_wpd_count": int(
                (direct_wpd < 0).sum()
            ),

            "negative_energy_count": int(
                (direct_energy < 0).sum()
            ),

            "energy_above_capacity_count": int(
                (direct_energy > MAX_ENERGY + 1e-6).sum()
            ),

            "positive_energy_below_cut_in_count": int(
                (
                    (speed < CUT_IN)
                    & (direct_energy > 1e-6)
                ).sum()
            ),

            "positive_energy_above_cut_out_count": int(
                (
                    (speed >= CUT_OUT)
                    & (direct_energy > 1e-6)
                ).sum()
            )
        })

        for target, direct, physical in [

            (
                "power_density",
                direct_wpd,
                physical_wpd
            ),

            (
                "energy",
                direct_energy,
                physical_energy
            )
        ]:

            actual = group[
                f"actual_{target}"
            ].to_numpy(dtype=float)

            direct_metrics = metrics(actual, direct)

            physical_metrics = metrics(actual, physical)

            performance_records.append({
                "target": target,
                "model": model,
                "horizon_hours": horizon,
                "observations": len(group),

                **{
                    f"direct_{key}": value
                    for key, value in direct_metrics.items()
                },

                **{
                    f"physical_{key}": value
                    for key, value in physical_metrics.items()
                },

                "physical_rmse_improvement_percent": (
                    100 * (
                        1
                        - physical_metrics["rmse"]
                        / direct_metrics["rmse"]
                    )
                    if direct_metrics["rmse"] > 0
                    else np.nan
                )
            })

            predictions = group[KEYS].copy()

            predictions["target"] = target
            predictions["model"] = model
            predictions["actual"] = actual
            predictions["direct"] = direct
            predictions["physical"] = physical

            prediction_frames.append(predictions)

performance = pd.DataFrame(performance_records)

consistency = pd.DataFrame(consistency_records)

predictions = pd.concat(
    prediction_frames,
    ignore_index=True
)

performance.to_csv(
    RESULT_DIR / "physical_forecast_comparison.csv",
    index=False
)

consistency.to_csv(
    RESULT_DIR / "physical_consistency_metrics.csv",
    index=False
)

predictions.to_parquet(
    RESULT_DIR / "physical_forecast_predictions.parquet",
    index=False
)

# ============================================================
# SUMMARY
# ============================================================

selected = performance[
    performance["model"].eq("Practical_Selected")
]

print("\n" + "=" * 75)
print("DIRECT VS PHYSICALLY RECONSTRUCTED FORECASTS")
print("=" * 75)

print(
    selected[[
        "target",
        "horizon_hours",
        "direct_rmse",
        "physical_rmse",
        "direct_r2",
        "physical_r2",
        "physical_rmse_improvement_percent"
    ]].round(4).to_string(index=False)
)

print("\n" + "=" * 75)
print("PHYSICAL CONSISTENCY DIAGNOSTICS")
print("=" * 75)

print(
    consistency.loc[
        consistency["model"].eq("Practical_Selected"),
        [
            "horizon_hours",
            "wpd_disagreement_mae",
            "energy_disagreement_mae",
            "energy_above_capacity_count",
            "positive_energy_below_cut_in_count"
        ]
    ].round(4).to_string(index=False)
)

# ============================================================
# SCIENTIFIC FIGURES
# ============================================================

figure_count = 0

for target in ["power_density", "energy"]:

    subset = selected[
        selected["target"].eq(target)
    ].sort_values("horizon_hours")

    unit = "W/m²" if target == "power_density" else "kWh"

    for metric in ["rmse", "r2", "bias"]:

        fig, ax = plt.subplots(figsize=(10, 6))

        ax.plot(
            subset["horizon_hours"],
            subset[f"direct_{metric}"],
            marker="o",
            label="Direct prediction"
        )

        ax.plot(
            subset["horizon_hours"],
            subset[f"physical_{metric}"],
            marker="s",
            label="Physical reconstruction"
        )

        ax.set_xscale("log")
        ax.set_xticks(HORIZONS)

        ax.set_xticklabels([
            "1h", "6h", "24h", "7d", "30d"
        ])

        ax.set_xlabel("Forecast horizon")

        ax.set_ylabel(
            "R²" if metric == "r2"
            else f"{metric.upper()} ({unit})"
        )

        ax.set_title(
            target.replace("_", " ").title()
            + " — Direct vs Physical Forecast"
        )

        ax.grid(alpha=0.25)
        ax.legend()

        fig.tight_layout()

        fig.savefig(
            FIGURE_DIR
            / f"physical_{target}_{metric}.png",
            dpi=300
        )

        plt.close(fig)

        figure_count += 1

for target, column in [

    ("power_density", "wpd_disagreement_mae"),

    ("energy", "energy_disagreement_mae")

]:

    fig, ax = plt.subplots(figsize=(10, 6))

    for model in ALL_MODELS:

        subset = consistency[
            consistency["model"].eq(model)
        ].sort_values("horizon_hours")

        ax.plot(
            subset["horizon_hours"],
            subset[column],
            marker="o",
            label=model.replace("_", " ")
        )

    ax.set_xscale("log")
    ax.set_xticks(HORIZONS)

    ax.set_xticklabels([
        "1h", "6h", "24h", "7d", "30d"
    ])

    ax.set_xlabel("Forecast horizon")
    ax.set_ylabel("Mean absolute disagreement")

    ax.set_title(
        target.replace("_", " ").title()
        + " — Physical Reconstruction Disagreement"
    )

    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR
        / f"physical_{target}_consistency.png",
        dpi=300
    )

    plt.close(fig)

    figure_count += 1

# ============================================================
# METADATA
# ============================================================

metadata = {
    "evaluation_split": "test",
    "density_assumption": "Forecast-origin density persistence",
    "rated_power_kw": RATED_POWER,
    "cut_in_speed_ms": CUT_IN,
    "rated_speed_ms": RATED_SPEED,
    "cut_out_speed_ms": CUT_OUT,
    "reference_density": REFERENCE_DENSITY,
    "availability": AVAILABILITY,
    "electrical_efficiency": ELECTRICAL_EFFICIENCY,
    "maximum_hourly_energy_kwh": MAX_ENERGY,
    "performance_records": len(performance),
    "consistency_records": len(consistency),
    "scientific_figures": figure_count,
    "limitations": [
        "Future density is not explicitly forecast",
        "Density persistence is an approximation",
        "Turbine power curve is hypothetical",
        "Nonlinear transformations of mean forecasts "
        "need not equal mean transformed forecasts",
        "Disagreement is not necessarily a physical violation",
        "Test comparison is descriptive, not model selection"
    ]
}

with open(
    RESULT_DIR / "physical_consistency_metadata.json",
    "w"
) as f:

    json.dump(metadata, f, indent=4)

print("\n" + "=" * 75)
print("PHYSICAL CONSISTENCY ANALYSIS COMPLETED")
print("=" * 75)

print("Aligned multi-target forecasts:", len(wide))
print("Performance records:", len(performance))
print("Consistency records:", len(consistency))
print("Prediction rows:", len(predictions))
print("Scientific figures:", figure_count)

print(
    "Runtime (seconds):",
    round(time.perf_counter() - START, 2)
)
