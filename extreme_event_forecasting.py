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
    confusion_matrix
)

START = time.perf_counter()

RESULT_DIR = Path("results")
FIGURE_DIR = Path("figures")

FIGURE_DIR.mkdir(exist_ok=True)

TARGETS = {
    "wind_speed": "nasa_wind_speed_100m",
    "power_density": "nasa_wind_power_density_100m",
    "energy": "low_wind_energy_kwh"
}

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

PERCENTILES = [0.90, 0.95, 0.99]

print("=" * 75)
print("EXTREME WIND AND ENERGY FORECASTING")
print("=" * 75)

# ============================================================
# LOAD TRAINING DATA
# ============================================================

training = pd.read_parquet(
    "data/processed/ml/sailung_temporal_features.parquet",
    columns=["split"] + list(TARGETS.values())
)

training = training[
    training["split"].eq("train")
].copy()

print("Training observations:", len(training))

# ============================================================
# TRAINING-ONLY EVENT THRESHOLDS
# ============================================================

thresholds = {}
threshold_records = []

for target, column in TARGETS.items():

    values = training[column].to_numpy(
        dtype=float
    )

    thresholds[target] = {}

    for percentile in PERCENTILES:

        threshold = float(
            np.quantile(values, percentile)
        )

        label = f"P{int(percentile * 100)}"

        thresholds[target][label] = threshold

        threshold_records.append({
            "target": target,
            "threshold_name": label,
            "percentile": percentile,
            "threshold": threshold,
            "unit": UNITS[target]
        })

threshold_df = pd.DataFrame(
    threshold_records
)

threshold_df.to_csv(
    RESULT_DIR / "extreme_event_thresholds.csv",
    index=False
)

print("\nTRAINING-DEFINED EVENT THRESHOLDS")

print(
    threshold_df.round(4)
    .to_string(index=False)
)

# ============================================================
# LOAD TEST PREDICTIONS
# ============================================================

df = pd.read_parquet(
    RESULT_DIR / "final_aligned_predictions.parquet"
)

df = df[
    df["split"].eq("test")
].copy()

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
    validate="many_to_one"
)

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

print("\nTest prediction rows:", len(df))

# ============================================================
# EVENT DETECTION METRICS
# ============================================================

def safe_divide(numerator, denominator):

    return (
        numerator / denominator
        if denominator > 0
        else np.nan
    )


def event_metrics(actual, predicted, threshold):

    actual_event = actual >= threshold
    predicted_event = predicted >= threshold

    tn, fp, fn, tp = confusion_matrix(
        actual_event,
        predicted_event,
        labels=[False, True]
    ).ravel()

    precision = safe_divide(tp, tp + fp)

    recall = safe_divide(tp, tp + fn)

    f1 = safe_divide(
        2 * tp,
        2 * tp + fp + fn
    )

    return {
        "observations": len(actual),
        "threshold": threshold,
        "actual_events": int(tp + fn),
        "predicted_events": int(tp + fp),
        "true_positive": int(tp),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_negative": int(tn),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_alarm_ratio": safe_divide(
            fp, tp + fp
        ),
        "false_positive_rate": safe_divide(
            fp, fp + tn
        ),
        "critical_success_index": safe_divide(
            tp, tp + fp + fn
        ),
        "frequency_bias": safe_divide(
            tp + fp, tp + fn
        )
    }

# ============================================================
# EVENT AND INTENSITY ANALYSIS
# ============================================================

event_records = []
intensity_records = []
decile_records = []

for key, group in df.groupby([
    "target",
    "horizon_hours"
]):

    target, horizon = key

    actual = group["actual"].to_numpy(
        dtype=float
    )

    # Descriptive test intensity bins.
    # These are not used to select models or event thresholds.

    deciles = pd.qcut(
        group["actual"],
        q=10,
        duplicates="drop"
    )

    for model in ALL_MODELS:

        predicted = group[model].to_numpy(
            dtype=float
        )

        # Extreme event detection

        for label, threshold in thresholds[target].items():

            metrics = event_metrics(
                actual,
                predicted,
                threshold
            )

            metrics.update({
                "target": target,
                "horizon_hours": horizon,
                "model": model,
                "threshold_name": label
            })

            event_records.append(metrics)

            # Error conditional on actual high-resource events

            mask = actual >= threshold

            if mask.any():

                a = actual[mask]
                p = predicted[mask]

                intensity_records.append({
                    "target": target,
                    "horizon_hours": horizon,
                    "model": model,
                    "threshold_name": label,
                    "observations": len(a),
                    "actual_mean": np.mean(a),
                    "predicted_mean": np.mean(p),
                    "mae": mean_absolute_error(a, p),
                    "rmse": np.sqrt(
                        mean_squared_error(a, p)
                    ),
                    "bias": np.mean(p - a),
                    "relative_bias_percent": (
                        100 * np.mean(p - a)
                        / np.mean(a)
                    )
                })

        # Resource intensity deciles

        for index, interval in enumerate(
            deciles.cat.categories,
            start=1
        ):

            mask = deciles.eq(interval).to_numpy()

            a = actual[mask]
            p = predicted[mask]

            decile_records.append({
                "target": target,
                "horizon_hours": horizon,
                "model": model,
                "intensity_bin": index,
                "bin_lower": interval.left,
                "bin_upper": interval.right,
                "observations": len(a),
                "actual_mean": np.mean(a),
                "predicted_mean": np.mean(p),
                "mae": mean_absolute_error(a, p),
                "rmse": np.sqrt(
                    mean_squared_error(a, p)
                ),
                "bias": np.mean(p - a)
            })

events = pd.DataFrame(event_records)

intensity = pd.DataFrame(
    intensity_records
)

decile_results = pd.DataFrame(
    decile_records
)

events.to_csv(
    RESULT_DIR / "extreme_event_detection.csv",
    index=False
)

intensity.to_csv(
    RESULT_DIR / "extreme_event_intensity_errors.csv",
    index=False
)

decile_results.to_csv(
    RESULT_DIR / "extreme_event_decile_errors.csv",
    index=False
)

# ============================================================
# SELECTED MODEL SUMMARY
# ============================================================

selected = events[
    events["model"].eq("Practical_Selected")
].copy()

selected.to_csv(
    RESULT_DIR / "extreme_event_selected_models.csv",
    index=False
)

print("\n" + "=" * 75)
print("P95 EVENT DETECTION: SELECTED MODELS")
print("=" * 75)

print(
    selected.loc[
        selected["threshold_name"].eq("P95"),
        [
            "target",
            "horizon_hours",
            "actual_events",
            "predicted_events",
            "precision",
            "recall",
            "f1",
            "frequency_bias"
        ]
    ].round(4).to_string(index=False)
)

print("\n" + "=" * 75)
print("P99 EXTREME EVENT INTENSITY ERRORS")
print("=" * 75)

print(
    intensity.loc[
        intensity["model"].eq("Practical_Selected")
        & intensity["threshold_name"].eq("P99"),
        [
            "target",
            "horizon_hours",
            "observations",
            "actual_mean",
            "predicted_mean",
            "rmse",
            "relative_bias_percent"
        ]
    ].round(4).to_string(index=False)
)

# ============================================================
# SCIENTIFIC FIGURES
# ============================================================

figure_count = 0

for target in TARGETS:

    # Event detection performance

    subset = events[
        events["target"].eq(target)
        & events["threshold_name"].eq("P95")
    ]

    for metric in ["precision", "recall", "f1"]:

        fig, ax = plt.subplots(figsize=(10, 6))

        for model in MODELS:

            data = subset[
                subset["model"].eq(model)
            ].sort_values("horizon_hours")

            ax.plot(
                data["horizon_hours"],
                data[metric],
                marker="o",
                label=model.replace("_", " ")
            )

        ax.set_xscale("log")
        ax.set_xticks(HORIZONS)

        ax.set_xticklabels([
            "1h", "6h", "24h", "7d", "30d"
        ])

        ax.set_ylim(-0.02, 1.05)
        ax.set_xlabel("Forecast horizon")
        ax.set_ylabel(metric.capitalize())

        ax.set_title(
            f"P95 event detection: "
            f"{target.replace('_', ' ').title()}"
        )

        ax.grid(alpha=0.25)
        ax.legend()

        fig.tight_layout()

        fig.savefig(
            FIGURE_DIR
            / f"extreme_{target}_{metric}.png",
            dpi=300
        )

        plt.close(fig)

        figure_count += 1

    # Extreme event intensity bias

    subset = intensity[
        intensity["target"].eq(target)
        & intensity["model"].eq("Practical_Selected")
    ]

    fig, ax = plt.subplots(figsize=(10, 6))

    for label in ["P90", "P95", "P99"]:

        data = subset[
            subset["threshold_name"].eq(label)
        ].sort_values("horizon_hours")

        ax.plot(
            data["horizon_hours"],
            data["relative_bias_percent"],
            marker="o",
            label=label
        )

    ax.axhline(0, linestyle="--", color="black")

    ax.set_xscale("log")
    ax.set_xticks(HORIZONS)

    ax.set_xticklabels([
        "1h", "6h", "24h", "7d", "30d"
    ])

    ax.set_ylabel("Relative bias (%)")
    ax.set_xlabel("Forecast horizon")

    ax.set_title(
        f"High-resource forecast bias: "
        f"{target.replace('_', ' ').title()}"
    )

    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR
        / f"extreme_{target}_intensity_bias.png",
        dpi=300
    )

    plt.close(fig)

    figure_count += 1

    # Intensity-dependent prediction bias

    subset = decile_results[
        decile_results["target"].eq(target)
        & decile_results["horizon_hours"].eq(24)
    ]

    fig, ax = plt.subplots(figsize=(10, 6))

    actual_data = subset[
        subset["model"].eq("Selected_Baseline")
    ]

    ax.plot(
        actual_data["intensity_bin"],
        actual_data["actual_mean"],
        color="black",
        linewidth=3,
        marker="o",
        label="Reference"
    )

    for model in MODELS:

        data = subset[
            subset["model"].eq(model)
        ]

        ax.plot(
            data["intensity_bin"],
            data["predicted_mean"],
            marker="o",
            label=model.replace("_", " ")
        )

    ax.set_xlabel("Increasing resource intensity bin")
    ax.set_ylabel(UNITS[target])

    ax.set_title(
        f"24-hour intensity response: "
        f"{target.replace('_', ' ').title()}"
    )

    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR
        / f"extreme_{target}_intensity_response.png",
        dpi=300
    )

    plt.close(fig)

    figure_count += 1

# ============================================================
# METADATA
# ============================================================

metadata = {
    "threshold_source": "Training period only",
    "percentiles": PERCENTILES,
    "thresholds": thresholds,
    "evaluation_split": "test",
    "forecast_horizons_hours": HORIZONS,
    "models": ALL_MODELS,
    "event_records": len(events),
    "intensity_records": len(intensity),
    "decile_records": len(decile_results),
    "scientific_figures": figure_count,
    "limitations": [
        "Percentile events are statistical high-resource events",
        "Not meteorological hazard thresholds",
        "No measured turbine generation",
        "Test intensity bins are descriptive only",
        "Repeated values can reduce the number of decile bins",
        "Undefined event metrics are retained as NaN"
    ]
}

with open(
    RESULT_DIR / "extreme_event_metadata.json",
    "w"
) as f:

    json.dump(metadata, f, indent=4)

print("\n" + "=" * 75)
print("EXTREME EVENT FORECASTING COMPLETED")
print("=" * 75)

print("Test prediction rows:", len(df))
print("Event detection records:", len(events))
print("Intensity error records:", len(intensity))
print("Intensity bin records:", len(decile_results))
print("Scientific figures:", figure_count)

print(
    "Runtime (seconds):",
    round(time.perf_counter() - START, 2)
)
