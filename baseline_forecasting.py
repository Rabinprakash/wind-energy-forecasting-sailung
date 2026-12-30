"""
Statistical Baseline Forecasting
Wind Energy Forecasting in Sailung, Nepal

Author: Rabin Prakash Dahal
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ============================================================
# CONFIGURATION
# ============================================================

DATA = Path(
    "data/processed/ml/sailung_temporal_features.parquet"
)

CONFIG = Path(
    "data/processed/ml/temporal_feature_config.json"
)

RESULTS = Path("results")
FIGURES = Path("figures")
MODELS = Path("models/temporal")

for directory in [RESULTS, FIGURES, MODELS]:
    directory.mkdir(parents=True, exist_ok=True)

config = json.loads(CONFIG.read_text())

HORIZONS = config["forecast_horizons_hours"]
TARGETS = config["target_variables"]
TIMEZONE = config["timezone"]

BASELINES = [
    "Persistence",
    "Daily_Seasonal_Persistence",
    "Weekly_Seasonal_Persistence",
    "Global_Climatology",
    "Hourly_Climatology",
    "Monthly_Hourly_Climatology"
]

UNITS = {
    "wind_speed": "m/s",
    "power_density": "W/m²",
    "energy": "kWh"
}

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "font.size": 11
})

print("=" * 75)
print("STATISTICAL BASELINE FORECASTING")
print("=" * 75)

# ============================================================
# LOAD REQUIRED COLUMNS ONLY
# ============================================================

columns = [
    "timestamp_utc",
    "split",
    *TARGETS.values()
]

for horizon in HORIZONS:

    columns.extend([
        f"target_timestamp_{horizon}h",
        f"valid_forecast_{horizon}h"
    ])

    for target in TARGETS:

        columns.append(
            f"target_{target}_{horizon}h"
        )

columns = list(dict.fromkeys(columns))

df = pd.read_parquet(
    DATA,
    columns=columns
)

df["timestamp_utc"] = pd.to_datetime(
    df["timestamp_utc"],
    utc=True
)

df = df.sort_values(
    "timestamp_utc"
).reset_index(drop=True)

if df["timestamp_utc"].duplicated().any():
    raise ValueError("Duplicate timestamps")

if not (
    df["timestamp_utc"].diff().dropna()
    == pd.Timedelta(hours=1)
).all():
    raise ValueError("Non-continuous hourly dataset")

print("Dataset shape:", df.shape)
print("Observations:", len(df))

# ============================================================
# LOCAL TIME FEATURES
# ============================================================

local_time = df[
    "timestamp_utc"
].dt.tz_convert(TIMEZONE)

df["local_hour"] = local_time.dt.hour
df["local_month"] = local_time.dt.month

train = df.loc[
    df["split"] == "train"
].copy()

if train.empty:
    raise ValueError("Training dataset is empty")

print("Training observations:", len(train))

# ============================================================
# CLIMATOLOGY TABLES
# ============================================================

climatology = {}

for target, source in TARGETS.items():

    global_mean = float(
        train[source].mean()
    )

    hourly = train.groupby(
        "local_hour"
    )[source].mean()

    monthly_hourly = train.groupby(
        ["local_month", "local_hour"]
    )[source].mean()

    climatology[target] = {
        "global": global_mean,
        "hourly": hourly,
        "monthly_hourly": monthly_hourly
    }

    print(
        f"{target:20s} "
        f"Training mean={global_mean:.4f}"
    )

    hourly.to_csv(
        MODELS / f"{target}_hourly_climatology.csv"
    )

    monthly_hourly.to_csv(
        MODELS / f"{target}_monthly_hourly_climatology.csv"
    )

# ============================================================
# EVALUATION FUNCTION
# ============================================================

def evaluate(actual, predicted):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    if not (
        np.isfinite(actual).all()
        and np.isfinite(predicted).all()
    ):
        raise ValueError("Non-finite evaluation values")

    mae = mean_absolute_error(
        actual,
        predicted
    )

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    r2 = r2_score(
        actual,
        predicted
    )

    bias = np.mean(
        predicted - actual
    )

    mean_actual = np.mean(actual)

    correlation = (
        np.corrcoef(actual, predicted)[0, 1]
        if (
            np.std(actual) > 0
            and np.std(predicted) > 0
        )
        else np.nan
    )

    return {
        "observations": len(actual),
        "mae": float(mae),
        "rmse": float(rmse),
        "r2": float(r2),
        "bias": float(bias),
        "pearson_r": float(correlation),
        "nrmse_percent": (
            float(100 * rmse / mean_actual)
            if mean_actual > 0
            else np.nan
        )
    }

# ============================================================
# GENERATE BASELINE FORECASTS
# ============================================================

records = []
prediction_frames = []

for target, source in TARGETS.items():

    print("\n" + "=" * 75)
    print("TARGET:", target)
    print("=" * 75)

    for horizon in HORIZONS:

        print(f"\nFORECAST HORIZON: {horizon} HOURS")

        target_column = (
            f"target_{target}_{horizon}h"
        )

        target_time_column = (
            f"target_timestamp_{horizon}h"
        )

        valid_column = (
            f"valid_forecast_{horizon}h"
        )

        target_time = pd.to_datetime(
            df[target_time_column],
            utc=True
        )

        target_local = target_time.dt.tz_convert(
            TIMEZONE
        )

        target_hour = target_local.dt.hour
        target_month = target_local.dt.month

        # ====================================================
        # PERSISTENCE
        # ====================================================

        persistence = df[source].to_numpy(
            dtype=float
        )

        # ====================================================
        # DAILY AND WEEKLY SEASONAL PERSISTENCE
        # ====================================================

        daily_lag = (
            int(np.ceil(horizon / 24)) * 24
            - horizon
        )

        weekly_lag = (
            int(np.ceil(horizon / 168)) * 168
            - horizon
        )

        if daily_lag < 0 or weekly_lag < 0:
            raise ValueError("Future observation leakage")

        daily_persistence = df[source].shift(
            daily_lag
        ).to_numpy(dtype=float)

        weekly_persistence = df[source].shift(
            weekly_lag
        ).to_numpy(dtype=float)

        # ====================================================
        # GLOBAL CLIMATOLOGY
        # ====================================================

        global_prediction = np.full(
            len(df),
            climatology[target]["global"]
        )

        # ====================================================
        # HOURLY CLIMATOLOGY
        # ====================================================

        hourly_prediction = target_hour.map(
            climatology[target]["hourly"]
        ).fillna(
            climatology[target]["global"]
        ).to_numpy(dtype=float)

        # ====================================================
        # MONTHLY-HOURLY CLIMATOLOGY
        # ====================================================

        monthly_hourly_prediction = np.array([
            climatology[target]["monthly_hourly"].get(
                (month, hour),
                climatology[target]["global"]
            )
            for month, hour in zip(
                target_month,
                target_hour
            )
        ], dtype=float)

        predictions = {
            "Persistence": persistence,

            "Daily_Seasonal_Persistence":
                daily_persistence,

            "Weekly_Seasonal_Persistence":
                weekly_persistence,

            "Global_Climatology":
                global_prediction,

            "Hourly_Climatology":
                hourly_prediction,

            "Monthly_Hourly_Climatology":
                monthly_hourly_prediction
        }

        # ====================================================
        # VALIDATION AND TEST EVALUATION
        # ====================================================

        for split in ["validation", "test"]:

            valid = (
                (df["split"] == split)
                & df[valid_column]
                & df[target_column].notna()
            ).to_numpy()

            # Evaluate all baselines on identical rows.
            for prediction in predictions.values():

                valid &= np.isfinite(prediction)

            if not valid.any():
                raise ValueError("Empty evaluation split")

            actual = df.loc[
                valid,
                target_column
            ].to_numpy(dtype=float)

            persistence_rmse = evaluate(
                actual,
                persistence[valid]
            )["rmse"]

            output = pd.DataFrame({
                "forecast_origin": df.loc[
                    valid, "timestamp_utc"
                ].to_numpy(),

                "target_timestamp": target_time[
                    valid
                ].to_numpy(),

                "split": split,
                "target": target,
                "horizon_hours": horizon,
                "actual": actual
            })

            for model_name, prediction in predictions.items():

                estimated = np.maximum(
                    prediction[valid],
                    0
                )

                result = evaluate(
                    actual,
                    estimated
                )

                skill = (
                    100 * (
                        1 - result["rmse"]
                        / persistence_rmse
                    )
                    if persistence_rmse > 0
                    else np.nan
                )

                records.append({
                    "target": target,
                    "horizon_hours": horizon,
                    "split": split,
                    "model": model_name,
                    **result,
                    "rmse_skill_percent": skill
                })

                output[model_name] = estimated

                print(
                    f"{split:12s} "
                    f"{model_name:30s} "
                    f"MAE={result['mae']:.4f} "
                    f"RMSE={result['rmse']:.4f} "
                    f"R²={result['r2']:.4f}"
                )

            prediction_frames.append(output)

# ============================================================
# SAVE ALL RESULTS
# ============================================================

summary = pd.DataFrame(records)

summary = summary.sort_values([
    "target",
    "horizon_hours",
    "split",
    "rmse"
])

summary.to_csv(
    RESULTS / "baseline_forecasting_metrics.csv",
    index=False
)

all_predictions = pd.concat(
    prediction_frames,
    ignore_index=True
)

all_predictions.to_parquet(
    RESULTS / "baseline_forecasting_predictions.parquet",
    index=False,
    compression="snappy"
)

# ============================================================
# SELECT BEST BASELINES USING VALIDATION ONLY
# ============================================================

validation = summary.loc[
    summary["split"] == "validation"
].copy()

best_validation = validation.loc[
    validation.groupby(
        ["target", "horizon_hours"]
    )["rmse"].idxmin()
].copy()

best_validation = best_validation[[
    "target",
    "horizon_hours",
    "model",
    "mae",
    "rmse",
    "r2"
]].rename(columns={
    "mae": "validation_mae",
    "rmse": "validation_rmse",
    "r2": "validation_r2"
})

test = summary.loc[
    summary["split"] == "test"
].copy()

selected_test = best_validation.merge(
    test,
    on=[
        "target",
        "horizon_hours",
        "model"
    ],
    validate="one_to_one"
)

selected_test.to_csv(
    RESULTS / "selected_baseline_test_performance.csv",
    index=False
)

print("\n" + "=" * 75)
print("VALIDATION-SELECTED BASELINE TEST PERFORMANCE")
print("=" * 75)

print(
    selected_test[[
        "target",
        "horizon_hours",
        "model",
        "validation_rmse",
        "mae",
        "rmse",
        "r2",
        "rmse_skill_percent"
    ]].round(4).to_string(index=False)
)

# ============================================================
# FIGURE GENERATION
# ============================================================

figure_count = 0


def save_figure(fig, filename):

    global figure_count

    fig.tight_layout()

    fig.savefig(
        FIGURES / filename,
        bbox_inches="tight"
    )

    plt.close(fig)

    figure_count += 1

    print("[FIGURE]", filename)


for target in TARGETS:

    unit = UNITS[target]

    subset = test.loc[
        test["target"] == target
    ]

    # ========================================================
    # RMSE VS FORECAST HORIZON
    # ========================================================

    fig, ax = plt.subplots(figsize=(12, 7))

    for model_name in BASELINES:

        model_data = subset.loc[
            subset["model"] == model_name
        ].sort_values("horizon_hours")

        ax.plot(
            model_data["horizon_hours"],
            model_data["rmse"],
            marker="o",
            label=model_name.replace("_", " ")
        )

    ax.set_xscale("log")
    ax.set_xticks(HORIZONS)
    ax.set_xticklabels(HORIZONS)

    ax.set_xlabel("Forecast horizon (hours)")
    ax.set_ylabel(f"RMSE ({unit})")
    ax.set_title(
        f"Baseline Forecasting Error — {target}"
    )

    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)

    save_figure(
        fig,
        f"baseline_{target}_rmse.png"
    )

    # ========================================================
    # R² VS FORECAST HORIZON
    # ========================================================

    fig, ax = plt.subplots(figsize=(12, 7))

    for model_name in BASELINES:

        model_data = subset.loc[
            subset["model"] == model_name
        ].sort_values("horizon_hours")

        ax.plot(
            model_data["horizon_hours"],
            model_data["r2"],
            marker="o",
            label=model_name.replace("_", " ")
        )

    ax.axhline(
        0,
        color="black",
        linewidth=1
    )

    ax.set_xscale("log")
    ax.set_xticks(HORIZONS)
    ax.set_xticklabels(HORIZONS)

    ax.set_xlabel("Forecast horizon (hours)")
    ax.set_ylabel("R²")
    ax.set_title(
        f"Baseline Forecasting Skill — {target}"
    )

    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)

    save_figure(
        fig,
        f"baseline_{target}_r2.png"
    )

    # ========================================================
    # ONE-WEEK FORECAST VISUALIZATION
    # ========================================================

    sample = all_predictions.loc[
        (all_predictions["target"] == target)
        & (all_predictions["split"] == "test")
        & (all_predictions["horizon_hours"] == 24)
    ].sort_values(
        "target_timestamp"
    ).head(168)

    fig, ax = plt.subplots(figsize=(14, 6))

    ax.plot(
        sample["target_timestamp"],
        sample["actual"],
        color="black",
        linewidth=1.8,
        label="Reference"
    )

    ax.plot(
        sample["target_timestamp"],
        sample["Persistence"],
        alpha=0.8,
        label="Persistence"
    )

    ax.plot(
        sample["target_timestamp"],
        sample["Monthly_Hourly_Climatology"],
        alpha=0.8,
        label="Monthly-hourly climatology"
    )

    ax.set_xlabel("Target timestamp (UTC)")
    ax.set_ylabel(f"{target} ({unit})")
    ax.set_title(
        f"24-Hour-Ahead Baseline Forecast — {target}"
    )

    ax.legend()
    ax.grid(alpha=0.2)

    fig.autofmt_xdate()

    save_figure(
        fig,
        f"baseline_{target}_forecast_example.png"
    )

# ============================================================
# METADATA
# ============================================================

metadata = {
    "models": BASELINES,
    "targets": TARGETS,
    "forecast_horizons_hours": HORIZONS,
    "training_observations": len(train),
    "climatology_training_period_only": True,
    "global_climatology": {
        target: climatology[target]["global"]
        for target in TARGETS
    },
    "model_selection": "Validation RMSE",
    "evaluation": "Chronological held-out test period",
    "limitations": [
        "Historical meteorological availability assumed",
        "NASA-derived reference targets",
        "Hypothetical turbine energy generation",
        "No future numerical weather predictions",
        "Forecasts are point predictions at specified horizons",
        "Long-horizon predictions are statistical outlooks",
        "No cumulative multi-hour energy forecast in this phase"
    ]
}

with open(
    MODELS / "baseline_forecasting_metadata.json",
    "w"
) as f:

    json.dump(metadata, f, indent=4)

print("\n" + "=" * 75)
print("BASELINE FORECASTING COMPLETED")
print("=" * 75)

print("Baseline models:", len(BASELINES))
print("Forecast horizons:", len(HORIZONS))
print("Prediction targets:", len(TARGETS))
print("Evaluation records:", len(summary))
print("Prediction rows:", len(all_predictions))
print("Scientific figures:", figure_count)

print("Results:", RESULTS.resolve())
print("Models:", MODELS.resolve())
print("Figures:", FIGURES.resolve())
