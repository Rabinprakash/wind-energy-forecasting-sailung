"""
Physics-Informed Random Forest Forecasting
Wind Energy Forecasting in Sailung, Nepal

Author: Rabin Prakash Dahal
"""

from pathlib import Path
import json
import time
import gc

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.ensemble import RandomForestRegressor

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
MODELS = Path("models/temporal/random_forest")

for directory in [RESULTS, FIGURES, MODELS]:
    directory.mkdir(parents=True, exist_ok=True)

config = json.loads(CONFIG.read_text())

FEATURES = config["features"]
TARGETS = config["target_variables"]
HORIZONS = config["forecast_horizons_hours"]

TIMEZONE = config["timezone"]

N_FEATURES = 60
N_JOBS = 6
RANDOM_STATE = 42

PARAMETERS = {
    "n_estimators": 150,
    "max_depth": 18,
    "min_samples_leaf": 5,
    "max_features": 0.5,
    "max_samples": 0.8,
    "bootstrap": True,
    "n_jobs": N_JOBS,
    "random_state": RANDOM_STATE
}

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
print("PHYSICS-INFORMED RANDOM FOREST FORECASTING")
print("=" * 75)

# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_parquet(DATA)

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
    raise ValueError("Invalid hourly timeline")

if not np.isfinite(
    df[FEATURES].to_numpy()
).all():
    raise ValueError("Non-finite model inputs")

print("Dataset shape:", df.shape)
print("Available input features:", len(FEATURES))

# ============================================================
# LOAD BASELINE RESULTS
# ============================================================

baseline_metrics = pd.read_csv(
    RESULTS / "baseline_forecasting_metrics.csv"
)

selected_baselines = pd.read_csv(
    RESULTS / "selected_baseline_test_performance.csv"
)

baseline_predictions = pd.read_parquet(
    RESULTS / "baseline_forecasting_predictions.parquet"
)

for column in [
    "forecast_origin",
    "target_timestamp"
]:

    baseline_predictions[column] = pd.to_datetime(
        baseline_predictions[column],
        utc=True
    )

# ============================================================
# EVALUATION FUNCTION
# ============================================================

def evaluate(actual, predicted):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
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

        "mae": float(
            mean_absolute_error(actual, predicted)
        ),

        "rmse": float(rmse),

        "r2": float(
            r2_score(actual, predicted)
        ),

        "bias": float(
            np.mean(predicted - actual)
        ),

        "pearson_r": float(correlation),

        "nrmse_percent": (
            float(100 * rmse / mean_actual)
            if mean_actual > 0
            else np.nan
        )
    }

# ============================================================
# TARGET-TIME CALENDAR FEATURES
# ============================================================

def create_horizon_features(horizon):

    X = df[FEATURES].copy()

    future_time = (
        df["timestamp_utc"]
        + pd.Timedelta(hours=horizon)
    ).dt.tz_convert(TIMEZONE)

    hour = (
        future_time.dt.hour
        + future_time.dt.minute / 60
    )

    day = (
        future_time.dt.dayofyear - 1
        + hour / 24
    )

    days_in_year = np.where(
        future_time.dt.is_leap_year,
        366,
        365
    )

    X["target_hour_sin"] = np.sin(
        2 * np.pi * hour / 24
    )

    X["target_hour_cos"] = np.cos(
        2 * np.pi * hour / 24
    )

    X["target_annual_sin"] = np.sin(
        2 * np.pi * day / days_in_year
    )

    X["target_annual_cos"] = np.cos(
        2 * np.pi * day / days_in_year
    )

    X["target_month_sin"] = np.sin(
        2 * np.pi * (future_time.dt.month - 1) / 12
    )

    X["target_month_cos"] = np.cos(
        2 * np.pi * (future_time.dt.month - 1) / 12
    )

    return X.astype("float32")


CALENDAR_FEATURES = [
    "target_hour_sin",
    "target_hour_cos",
    "target_annual_sin",
    "target_annual_cos",
    "target_month_sin",
    "target_month_cos"
]

# ============================================================
# TRAINING-ONLY FEATURE SELECTION
# ============================================================

def select_features(X_train, y_train, source):

    # Correlation-based screening.
    # Only training observations are used.

    correlations = (
        X_train.corrwith(y_train)
        .abs()
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0)
        .sort_values(ascending=False)
    )

    mandatory = [
        source,
        *CALENDAR_FEATURES
    ]

    selected = list(dict.fromkeys(mandatory))

    for feature in correlations.index:

        if feature not in selected:
            selected.append(feature)

        if len(selected) >= N_FEATURES:
            break

    return selected, correlations

# ============================================================
# MATCH BASELINE EVALUATION ROWS
# ============================================================

def get_baseline(target, horizon, split):

    subset = baseline_predictions.loc[
        (baseline_predictions["target"] == target)
        & (
            baseline_predictions["horizon_hours"]
            == horizon
        )
        & (baseline_predictions["split"] == split)
    ].copy()

    if subset.empty:
        raise ValueError("Missing baseline predictions")

    if subset["forecast_origin"].duplicated().any():
        raise ValueError("Duplicate baseline origins")

    return subset

# ============================================================
# TRAIN MODELS
# ============================================================

records = []
prediction_frames = []
importance_records = []
selection_records = []

total_start = time.perf_counter()

for horizon in HORIZONS:

    print("\n" + "=" * 75)
    print("FORECAST HORIZON:", horizon, "HOURS")
    print("=" * 75)

    X = create_horizon_features(horizon)

    for target, source in TARGETS.items():

        start = time.perf_counter()

        print("\nTARGET:", target)

        target_column = (
            f"target_{target}_{horizon}h"
        )

        valid_column = (
            f"valid_forecast_{horizon}h"
        )

        target_time_column = (
            f"target_timestamp_{horizon}h"
        )

        y = df[target_column]

        valid = (
            df[valid_column]
            & y.notna()
            & np.isfinite(y)
        )

        train_mask = (
            valid
            & (df["split"] == "train")
        )

        X_train = X.loc[train_mask]
        y_train = y.loc[train_mask]

        if X_train.empty:
            raise ValueError("Empty training set")

        # ====================================================
        # FEATURE SELECTION
        # ====================================================

        selected, correlations = select_features(
            X_train,
            y_train,
            source
        )

        for rank, feature in enumerate(
            selected,
            start=1
        ):

            selection_records.append({
                "target": target,
                "horizon_hours": horizon,
                "selection_order": rank,
                "feature": feature,
                "absolute_training_correlation": float(
                    correlations.get(feature, 0)
                )
            })

        print("Training observations:", len(X_train))
        print("Selected features:", len(selected))

        print("\nTop training correlations:")

        print(
            correlations.head(10)
            .round(4)
            .to_string()
        )

        # ====================================================
        # FIT RANDOM FOREST
        # ====================================================

        model = RandomForestRegressor(
            **PARAMETERS
        )

        model.fit(
            X_train[selected],
            y_train
        )

        training_seconds = (
            time.perf_counter() - start
        )

        print(
            f"\nTraining completed in "
            f"{training_seconds:.2f} seconds"
        )

        # ====================================================
        # FEATURE IMPORTANCE
        # ====================================================

        importance = pd.DataFrame({
            "feature": selected,
            "importance": model.feature_importances_
        }).sort_values(
            "importance",
            ascending=False
        )

        importance["target"] = target
        importance["horizon_hours"] = horizon

        importance_records.append(importance)

        print("\nTop Random Forest feature importances:")

        print(
            importance[[
                "feature",
                "importance"
            ]].head(10).round(4).to_string(index=False)
        )

        # ====================================================
        # VALIDATION AND TEST
        # ====================================================

        best_baseline_row = selected_baselines.loc[
            (selected_baselines["target"] == target)
            & (
                selected_baselines["horizon_hours"]
                == horizon
            )
        ]

        if len(best_baseline_row) != 1:
            raise ValueError("Invalid baseline selection")

        best_baseline = best_baseline_row[
            "model"
        ].iloc[0]

        for split in ["validation", "test"]:

            mask = (
                valid
                & (df["split"] == split)
            )

            prediction = model.predict(
                X.loc[mask, selected]
            )

            prediction = np.maximum(
                prediction,
                0
            )

            output = pd.DataFrame({
                "forecast_origin": df.loc[
                    mask, "timestamp_utc"
                ].to_numpy(),

                "target_timestamp": pd.to_datetime(
                    df.loc[mask, target_time_column],
                    utc=True
                ).to_numpy(),

                "actual": y.loc[mask].to_numpy(),

                "Random_Forest": prediction
            })

            baseline = get_baseline(
                target,
                horizon,
                split
            )

            baseline_columns = list(dict.fromkeys([
                "forecast_origin",
                "target_timestamp",
                "actual",
                "Persistence",
                best_baseline
            ]))

            output = output.merge(
                baseline[baseline_columns],
                on=[
                    "forecast_origin",
                    "target_timestamp"
                ],
                how="inner",
                suffixes=("", "_baseline"),
                validate="one_to_one"
            )

            if len(output) != len(baseline):
                raise ValueError(
                    "Baseline evaluation alignment failed"
                )

            if not np.allclose(
                output["actual"],
                output["actual_baseline"]
            ):
                raise ValueError(
                    "Baseline reference targets differ"
                )

            actual = output["actual"].to_numpy()

            predicted = output[
                "Random_Forest"
            ].to_numpy()

            result = evaluate(
                actual,
                predicted
            )

            persistence_rmse = evaluate(
                actual,
                output["Persistence"]
            )["rmse"]

            baseline_rmse = evaluate(
                actual,
                output[best_baseline]
            )["rmse"]

            persistence_skill = (
                100 * (
                    1 - result["rmse"]
                    / persistence_rmse
                )
                if persistence_rmse > 0
                else np.nan
            )

            baseline_skill = (
                100 * (
                    1 - result["rmse"]
                    / baseline_rmse
                )
                if baseline_rmse > 0
                else np.nan
            )

            records.append({
                "target": target,
                "horizon_hours": horizon,
                "split": split,
                "model": "Random_Forest",
                "selected_features": len(selected),
                "training_observations": len(X_train),
                "training_seconds": training_seconds,
                "best_baseline": best_baseline,
                "baseline_rmse": baseline_rmse,
                **result,
                "persistence_skill_percent":
                    persistence_skill,
                "baseline_skill_percent":
                    baseline_skill
            })

            output["target"] = target
            output["horizon_hours"] = horizon
            output["split"] = split

            output["Selected_Baseline"] = output[
                best_baseline
            ]

            prediction_frames.append(
                output[[
                    "forecast_origin",
                    "target_timestamp",
                    "target",
                    "horizon_hours",
                    "split",
                    "actual",
                    "Random_Forest",
                    "Persistence",
                    "Selected_Baseline"
                ]]
            )

            print(
                f"\n{split.upper()} PERFORMANCE"
            )

            print(f"MAE: {result['mae']:.4f}")
            print(f"RMSE: {result['rmse']:.4f}")
            print(f"R²: {result['r2']:.4f}")

            print(
                f"Skill vs persistence: "
                f"{persistence_skill:.2f}%"
            )

            print(
                f"Skill vs selected baseline: "
                f"{baseline_skill:.2f}%"
            )

        # ====================================================
        # SAVE MODEL
        # ====================================================

        model_path = (
            MODELS
            / f"rf_{target}_{horizon}h.joblib"
        )

        joblib.dump(
            {
                "model": model,
                "features": selected,
                "target": target,
                "horizon_hours": horizon,
                "parameters": PARAMETERS
            },
            model_path,
            compress=3
        )

        print("[MODEL]", model_path.name)

        # Save intermediate results.

        pd.DataFrame(records).to_csv(
            RESULTS / "random_forest_metrics.csv",
            index=False
        )

        del model
        del X_train
        del y_train

        gc.collect()

    del X
    gc.collect()

# ============================================================
# SAVE RESULTS
# ============================================================

summary = pd.DataFrame(records)

summary.to_csv(
    RESULTS / "random_forest_metrics.csv",
    index=False
)

predictions = pd.concat(
    prediction_frames,
    ignore_index=True
)

predictions.to_parquet(
    RESULTS / "random_forest_predictions.parquet",
    index=False,
    compression="snappy"
)

importance = pd.concat(
    importance_records,
    ignore_index=True
)

importance.to_csv(
    RESULTS / "random_forest_feature_importance.csv",
    index=False
)

pd.DataFrame(selection_records).to_csv(
    RESULTS / "random_forest_selected_features.csv",
    index=False
)

test = summary.loc[
    summary["split"] == "test"
].copy()

test.to_csv(
    RESULTS / "random_forest_test_performance.csv",
    index=False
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
    ].sort_values("horizon_hours")

    # ========================================================
    # RMSE COMPARISON
    # ========================================================

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.plot(
        subset["horizon_hours"],
        subset["rmse"],
        marker="o",
        linewidth=2,
        label="Random Forest"
    )

    ax.plot(
        subset["horizon_hours"],
        subset["baseline_rmse"],
        marker="s",
        linestyle="--",
        label="Selected baseline"
    )

    ax.set_xscale("log")
    ax.set_xticks(HORIZONS)
    ax.set_xticklabels(HORIZONS)

    ax.set_xlabel("Forecast horizon (hours)")
    ax.set_ylabel(f"RMSE ({unit})")
    ax.set_title(f"Random Forest RMSE — {target}")

    ax.legend()
    ax.grid(alpha=0.25)

    save_figure(
        fig,
        f"rf_{target}_rmse.png"
    )

    # ========================================================
    # FORECAST SKILL
    # ========================================================

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.bar(
        subset["horizon_hours"].astype(str),
        subset["baseline_skill_percent"]
    )

    ax.axhline(0, color="black")

    ax.set_xlabel("Forecast horizon (hours)")
    ax.set_ylabel("RMSE improvement (%)")
    ax.set_title(
        f"Random Forest Skill vs Baseline — {target}"
    )

    ax.grid(axis="y", alpha=0.25)

    save_figure(
        fig,
        f"rf_{target}_skill.png"
    )

    # ========================================================
    # R² COMPARISON
    # ========================================================

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(
        subset["horizon_hours"],
        subset["r2"],
        marker="o"
    )

    ax.axhline(0, color="black")

    ax.set_xscale("log")
    ax.set_xticks(HORIZONS)
    ax.set_xticklabels(HORIZONS)

    ax.set_xlabel("Forecast horizon (hours)")
    ax.set_ylabel("R²")
    ax.set_title(f"Random Forest R² — {target}")
    ax.grid(alpha=0.25)

    save_figure(
        fig,
        f"rf_{target}_r2.png"
    )

    # ========================================================
    # FEATURE IMPORTANCE AT 24 HOURS
    # ========================================================

    selected_importance = importance.loc[
        (importance["target"] == target)
        & (importance["horizon_hours"] == 24)
    ].nlargest(
        15,
        "importance"
    ).sort_values("importance")

    fig, ax = plt.subplots(figsize=(12, 8))

    ax.barh(
        selected_importance["feature"],
        selected_importance["importance"]
    )

    ax.set_xlabel("Impurity-based importance")
    ax.set_title(
        f"Random Forest Feature Importance — "
        f"{target}, 24 h"
    )

    save_figure(
        fig,
        f"rf_{target}_importance_24h.png"
    )

    # ========================================================
    # FORECAST EXAMPLE
    # ========================================================

    sample = predictions.loc[
        (predictions["target"] == target)
        & (predictions["split"] == "test")
        & (predictions["horizon_hours"] == 24)
    ].sort_values(
        "target_timestamp"
    ).head(168)

    fig, ax = plt.subplots(figsize=(14, 6))

    ax.plot(
        sample["target_timestamp"],
        sample["actual"],
        color="black",
        label="Reference"
    )

    ax.plot(
        sample["target_timestamp"],
        sample["Random_Forest"],
        label="Random Forest"
    )

    ax.plot(
        sample["target_timestamp"],
        sample["Selected_Baseline"],
        linestyle="--",
        label="Selected baseline"
    )

    ax.set_xlabel("Target timestamp (UTC)")
    ax.set_ylabel(f"{target} ({unit})")
    ax.set_title(
        f"24-Hour-Ahead Random Forest — {target}"
    )

    ax.legend()
    ax.grid(alpha=0.2)

    fig.autofmt_xdate()

    save_figure(
        fig,
        f"rf_{target}_forecast_example.png"
    )

    # ========================================================
    # OBSERVED VS PREDICTED
    # ========================================================

    subset_predictions = predictions.loc[
        (predictions["target"] == target)
        & (predictions["split"] == "test")
        & (predictions["horizon_hours"] == 24)
    ]

    actual = subset_predictions["actual"]
    predicted = subset_predictions["Random_Forest"]

    maximum = max(
        actual.max(),
        predicted.max()
    )

    fig, ax = plt.subplots(figsize=(8, 7))

    hb = ax.hexbin(
        actual,
        predicted,
        gridsize=55,
        mincnt=1,
        bins="log"
    )

    ax.plot(
        [0, maximum],
        [0, maximum],
        "k--"
    )

    fig.colorbar(
        hb,
        ax=ax,
        label="Count"
    )

    ax.set_xlabel(f"Reference ({unit})")
    ax.set_ylabel(f"Predicted ({unit})")
    ax.set_title(
        f"Random Forest Agreement — {target}, 24 h"
    )

    save_figure(
        fig,
        f"rf_{target}_agreement_24h.png"
    )

# ============================================================
# METADATA
# ============================================================

elapsed = time.perf_counter() - total_start

metadata = {
    "model": "Random Forest",
    "parameters": PARAMETERS,
    "selected_features_per_model": N_FEATURES,
    "original_features": len(FEATURES),
    "calendar_features": CALENDAR_FEATURES,
    "forecast_horizons_hours": HORIZONS,
    "targets": TARGETS,
    "feature_selection": (
        "Training-only absolute Pearson correlation "
        "with mandatory current target and calendar features"
    ),
    "training_runtime_seconds": elapsed,
    "limitations": [
        "Fixed exploratory hyperparameters",
        "Correlation screening may miss nonlinear predictors",
        "Impurity importance is not causal importance",
        "Correlated predictors may share importance",
        "No future meteorological observations used",
        "Historical reanalysis availability assumed",
        "Energy output is simulated rather than measured",
        "Long horizons are statistical point forecasts"
    ]
}

with open(
    MODELS / "random_forest_metadata.json",
    "w"
) as f:

    json.dump(metadata, f, indent=4)

# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("RANDOM FOREST TEST PERFORMANCE")
print("=" * 75)

print(
    test[[
        "target",
        "horizon_hours",
        "mae",
        "rmse",
        "r2",
        "baseline_rmse",
        "baseline_skill_percent",
        "training_seconds"
    ]].round(4).to_string(index=False)
)

print("\n" + "=" * 75)
print("RANDOM FOREST FORECASTING COMPLETED")
print("=" * 75)

print("Trained models:", len(TARGETS) * len(HORIZONS))
print("Evaluation records:", len(summary))
print("Prediction rows:", len(predictions))
print("Scientific figures:", figure_count)

print(
    "Total runtime (minutes):",
    round(elapsed / 60, 2)
)

print("Models:", MODELS.resolve())
print("Results:", RESULTS.resolve())
print("Figures:", FIGURES.resolve())
