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

LEVELS = [0.80, 0.90, 0.95, 0.99]

METHODS = [
    "Global",
    "Seasonal"
]

UNITS = {
    "wind_speed": "m/s",
    "power_density": "W/m²",
    "energy": "kWh"
}

MAX_ENERGY = 1000 * 0.97 * 0.95

SEASON_MAP = {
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

print("=" * 75)
print("WIND FORECAST UNCERTAINTY AND PREDICTION INTERVALS")
print("=" * 75)

# ============================================================
# LOAD ALIGNED FORECASTS
# ============================================================

df = pd.read_parquet(
    RESULT_DIR / "final_aligned_predictions.parquet"
)

df["target_timestamp"] = pd.to_datetime(
    df["target_timestamp"],
    utc=True
)

df["forecast_origin"] = pd.to_datetime(
    df["forecast_origin"],
    utc=True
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

local_time = df[
    "target_timestamp"
].dt.tz_convert(TIMEZONE)

df["season"] = local_time.dt.month.map(
    SEASON_MAP
)

validation = df[
    df["split"].eq("validation")
].copy()

test = df[
    df["split"].eq("test")
].copy()

print("Validation rows:", len(validation))
print("Test rows:", len(test))

# ============================================================
# CALIBRATION AND INTERVAL FUNCTIONS
# ============================================================

def residual_quantiles(residuals, level):

    alpha = 1 - level

    return np.quantile(
        residuals,
        [alpha / 2, 1 - alpha / 2]
    )


def construct_intervals(
    predicted,
    lower_quantile,
    upper_quantile,
    target
):

    lower = np.maximum(
        predicted + lower_quantile,
        0
    )

    upper = np.maximum(
        predicted + upper_quantile,
        0
    )

    if target == "energy":

        lower = np.minimum(
            lower,
            MAX_ENERGY
        )

        upper = np.minimum(
            upper,
            MAX_ENERGY
        )

    if (lower > upper).any():

        raise ValueError(
            "Invalid prediction interval"
        )

    return lower, upper


def interval_metrics(
    actual,
    lower,
    upper,
    level
):

    alpha = 1 - level

    covered = (
        (actual >= lower)
        & (actual <= upper)
    )

    width = upper - lower

    below = actual < lower
    above = actual > upper

    # Winkler interval score:
    # penalizes both wide intervals and missed observations.

    score = (
        width
        + (2 / alpha)
        * np.maximum(lower - actual, 0)
        + (2 / alpha)
        * np.maximum(actual - upper, 0)
    )

    coverage = np.mean(covered)

    return {
        "observations": len(actual),

        "nominal_coverage_percent": (
            100 * level
        ),

        "empirical_coverage_percent": (
            100 * coverage
        ),

        "coverage_error_pp": (
            100 * (coverage - level)
        ),

        "mean_interval_width": (
            np.mean(width)
        ),

        "median_interval_width": (
            np.median(width)
        ),

        "normalized_width_percent": (
            100 * np.mean(width)
            / np.mean(actual)
            if np.mean(actual) > 0
            else np.nan
        ),

        "below_interval_percent": (
            100 * np.mean(below)
        ),

        "above_interval_percent": (
            100 * np.mean(above)
        ),

        "mean_interval_score": (
            np.mean(score)
        )
    }

# ============================================================
# CALIBRATE ON VALIDATION, EVALUATE ON TEST
# ============================================================

calibration_records = []
performance_records = []
seasonal_records = []
prediction_frames = []

for target in TARGETS:

    for horizon in HORIZONS:

        val_group = validation.loc[
            validation["target"].eq(target)
            & validation["horizon_hours"].eq(horizon)
        ].copy()

        test_group = test.loc[
            test["target"].eq(target)
            & test["horizon_hours"].eq(horizon)
        ].copy()

        if val_group.empty or test_group.empty:

            raise ValueError(
                f"Missing data: {target}, {horizon}"
            )

        actual = test_group[
            "actual"
        ].to_numpy(dtype=float)

        for model in ALL_MODELS:

            predicted = test_group[
                model
            ].to_numpy(dtype=float)

            residuals = (
                val_group["actual"].to_numpy(dtype=float)
                - val_group[model].to_numpy(dtype=float)
            )

            for level in LEVELS:

                q_low, q_high = residual_quantiles(
                    residuals,
                    level
                )

                calibration_records.append({
                    "target": target,
                    "horizon_hours": horizon,
                    "model": model,
                    "method": "Global",
                    "season": "All",
                    "level": level,
                    "calibration_observations": len(residuals),
                    "lower_residual_quantile": q_low,
                    "upper_residual_quantile": q_high
                })

                for method in METHODS:

                    lower_quantiles = np.full(
                        len(test_group),
                        q_low,
                        dtype=float
                    )

                    upper_quantiles = np.full(
                        len(test_group),
                        q_high,
                        dtype=float
                    )

                    if method == "Seasonal":

                        for season in SEASON_MAP.values():

                            # Each season is processed once below.
                            pass

                        for season in sorted(
                            set(SEASON_MAP.values())
                        ):

                            val_mask = val_group[
                                "season"
                            ].eq(season).to_numpy()

                            test_mask = test_group[
                                "season"
                            ].eq(season).to_numpy()

                            season_residuals = residuals[
                                val_mask
                            ]

                            if len(season_residuals) >= 100:

                                s_low, s_high = (
                                    residual_quantiles(
                                        season_residuals,
                                        level
                                    )
                                )

                                source = "Seasonal"

                            else:

                                s_low, s_high = q_low, q_high
                                source = "Global fallback"

                            lower_quantiles[test_mask] = s_low
                            upper_quantiles[test_mask] = s_high

                            calibration_records.append({
                                "target": target,
                                "horizon_hours": horizon,
                                "model": model,
                                "method": "Seasonal",
                                "season": season,
                                "level": level,
                                "calibration_observations": (
                                    len(season_residuals)
                                ),
                                "lower_residual_quantile": s_low,
                                "upper_residual_quantile": s_high,
                                "calibration_source": source
                            })

                    lower, upper = construct_intervals(
                        predicted,
                        lower_quantiles,
                        upper_quantiles,
                        target
                    )

                    metrics = interval_metrics(
                        actual,
                        lower,
                        upper,
                        level
                    )

                    metrics.update({
                        "target": target,
                        "horizon_hours": horizon,
                        "model": model,
                        "method": method,
                        "level": level
                    })

                    performance_records.append(metrics)

                    # Evaluate coverage by season

                    for season in sorted(
                        test_group["season"].unique()
                    ):

                        mask = test_group[
                            "season"
                        ].eq(season).to_numpy()

                        season_metrics = interval_metrics(
                            actual[mask],
                            lower[mask],
                            upper[mask],
                            level
                        )

                        season_metrics.update({
                            "target": target,
                            "horizon_hours": horizon,
                            "model": model,
                            "method": method,
                            "level": level,
                            "season": season
                        })

                        seasonal_records.append(
                            season_metrics
                        )

                    # Save detailed intervals only for
                    # the practical selected forecasts.

                    if model == "Practical_Selected":

                        output = test_group[[
                            "forecast_origin",
                            "target_timestamp",
                            "target",
                            "horizon_hours",
                            "season",
                            "selected_model"
                        ]].copy()

                        output["actual"] = actual
                        output["prediction"] = predicted
                        output["lower"] = lower
                        output["upper"] = upper
                        output["level"] = level
                        output["method"] = method

                        prediction_frames.append(output)

        print(
            f"[OK] {target}: {horizon}h"
        )

# ============================================================
# SAVE RESULTS
# ============================================================

calibration = pd.DataFrame(
    calibration_records
)

performance = pd.DataFrame(
    performance_records
)

seasonal = pd.DataFrame(
    seasonal_records
)

predictions = pd.concat(
    prediction_frames,
    ignore_index=True
)

calibration.to_csv(
    RESULT_DIR / "uncertainty_calibration.csv",
    index=False
)

performance.to_csv(
    RESULT_DIR / "uncertainty_performance.csv",
    index=False
)

seasonal.to_csv(
    RESULT_DIR / "uncertainty_seasonal_performance.csv",
    index=False
)

predictions.to_parquet(
    RESULT_DIR / "uncertainty_predictions.parquet",
    index=False,
    compression="snappy"
)

selected = performance[
    performance["model"].eq("Practical_Selected")
].copy()

selected.to_csv(
    RESULT_DIR / "uncertainty_selected_models.csv",
    index=False
)

# ============================================================
# PRINT 90% INTERVAL PERFORMANCE
# ============================================================

print("\n" + "=" * 75)
print("90% PREDICTION INTERVAL PERFORMANCE")
print("=" * 75)

print(
    selected.loc[
        np.isclose(selected["level"], 0.90),
        [
            "target",
            "horizon_hours",
            "method",
            "empirical_coverage_percent",
            "mean_interval_width",
            "coverage_error_pp",
            "mean_interval_score"
        ]
    ].round(4).to_string(index=False)
)

print("\n" + "=" * 75)
print("95% SEASONAL INTERVAL PERFORMANCE")
print("=" * 75)

print(
    selected.loc[
        np.isclose(selected["level"], 0.95)
        & selected["method"].eq("Seasonal"),
        [
            "target",
            "horizon_hours",
            "empirical_coverage_percent",
            "mean_interval_width",
            "below_interval_percent",
            "above_interval_percent"
        ]
    ].round(4).to_string(index=False)
)

# ============================================================
# SCIENTIFIC FIGURES
# ============================================================

figure_count = 0

for target in TARGETS:

    subset = selected[
        selected["target"].eq(target)
    ]

    # --------------------------------------------------------
    # Figure 1: Reliability diagram
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(8, 7))

    ax.plot(
        [75, 100],
        [75, 100],
        linestyle="--",
        color="black",
        label="Ideal calibration"
    )

    for horizon in HORIZONS:

        data = subset[
            subset["horizon_hours"].eq(horizon)
            & subset["method"].eq("Seasonal")
        ].sort_values("level")

        ax.plot(
            data["nominal_coverage_percent"],
            data["empirical_coverage_percent"],
            marker="o",
            label=f"{horizon}h"
        )

    ax.set_xlabel("Nominal coverage (%)")
    ax.set_ylabel("Empirical coverage (%)")

    ax.set_title(
        f"{target.replace('_', ' ').title()} "
        "— Interval Reliability"
    )

    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR
        / f"uncertainty_{target}_reliability.png",
        dpi=300
    )

    plt.close(fig)

    figure_count += 1

    # --------------------------------------------------------
    # Figure 2: Interval width versus forecast horizon
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(10, 6))

    for level in LEVELS:

        data = subset[
            np.isclose(subset["level"], level)
            & subset["method"].eq("Seasonal")
        ].sort_values("horizon_hours")

        ax.plot(
            data["horizon_hours"],
            data["mean_interval_width"],
            marker="o",
            label=f"{level * 100:.0f}%"
        )

    ax.set_xscale("log")
    ax.set_xticks(HORIZONS)

    ax.set_xticklabels([
        "1h", "6h", "24h", "7d", "30d"
    ])

    ax.set_xlabel("Forecast horizon")

    ax.set_ylabel(
        f"Mean interval width ({UNITS[target]})"
    )

    ax.set_title(
        f"{target.replace('_', ' ').title()} "
        "— Forecast Uncertainty"
    )

    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR
        / f"uncertainty_{target}_width.png",
        dpi=300
    )

    plt.close(fig)

    figure_count += 1

    # --------------------------------------------------------
    # Figure 3: Global vs seasonal interval score
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(10, 6))

    for method in METHODS:

        data = subset[
            np.isclose(subset["level"], 0.90)
            & subset["method"].eq(method)
        ].sort_values("horizon_hours")

        ax.plot(
            data["horizon_hours"],
            data["mean_interval_score"],
            marker="o",
            label=method
        )

    ax.set_xscale("log")
    ax.set_xticks(HORIZONS)

    ax.set_xticklabels([
        "1h", "6h", "24h", "7d", "30d"
    ])

    ax.set_xlabel("Forecast horizon")
    ax.set_ylabel("Mean interval score")

    ax.set_title(
        f"{target.replace('_', ' ').title()} "
        "— Calibration Comparison"
    )

    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR
        / f"uncertainty_{target}_comparison.png",
        dpi=300
    )

    plt.close(fig)

    figure_count += 1

    # --------------------------------------------------------
    # Figure 4: Example 24-hour forecasts
    # --------------------------------------------------------

    example = predictions.loc[
        predictions["target"].eq(target)
        & predictions["horizon_hours"].eq(24)
        & predictions["method"].eq("Seasonal")
        & np.isclose(predictions["level"], 0.90)
    ].sort_values(
        "target_timestamp"
    ).head(168)

    fig, ax = plt.subplots(figsize=(14, 6))

    ax.fill_between(
        example["target_timestamp"],
        example["lower"],
        example["upper"],
        alpha=0.25,
        label="90% prediction interval"
    )

    ax.plot(
        example["target_timestamp"],
        example["actual"],
        color="black",
        linewidth=1.5,
        label="Reference"
    )

    ax.plot(
        example["target_timestamp"],
        example["prediction"],
        linewidth=1.5,
        label="Forecast"
    )

    ax.set_ylabel(UNITS[target])

    ax.set_title(
        f"{target.replace('_', ' ').title()} "
        "— 24-hour Forecast with Uncertainty"
    )

    ax.grid(alpha=0.25)
    ax.legend()

    fig.autofmt_xdate()
    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR
        / f"uncertainty_{target}_forecast_example.png",
        dpi=300
    )

    plt.close(fig)

    figure_count += 1

# ============================================================
# METADATA
# ============================================================

metadata = {
    "methodology": "Empirical residual quantile intervals",
    "calibration_split": "validation",
    "evaluation_split": "test",
    "calibration_methods": METHODS,
    "nominal_coverage_levels": LEVELS,
    "timezone": TIMEZONE,
    "maximum_hourly_energy_kwh": MAX_ENERGY,
    "calibration_records": len(calibration),
    "performance_records": len(performance),
    "seasonal_records": len(seasonal),
    "prediction_rows": len(predictions),
    "scientific_figures": figure_count,
    "limitations": [
        "Residuals are temporally dependent",
        "No formal finite-sample coverage guarantee",
        "Validation data also used for model selection",
        "Intervals assume reasonably stable residual distributions",
        "Seasonal calibration may have fewer extreme observations",
        "Pointwise intervals are not simultaneous trajectory intervals",
        "Meteorological targets are model-derived",
        "Turbine production is hypothetical"
    ]
}

with open(
    RESULT_DIR / "forecast_uncertainty_metadata.json",
    "w"
) as f:

    json.dump(metadata, f, indent=4)

print("\n" + "=" * 75)
print("FORECAST UNCERTAINTY ANALYSIS COMPLETED")
print("=" * 75)

print("Calibration records:", len(calibration))
print("Performance records:", len(performance))
print("Seasonal records:", len(seasonal))
print("Prediction rows:", len(predictions))
print("Scientific figures:", figure_count)

print(
    "Runtime (seconds):",
    round(time.perf_counter() - START, 2)
)
