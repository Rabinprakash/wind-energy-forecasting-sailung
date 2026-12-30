"""
Spatial Model Interpretation and Robustness Analysis
Sailung, Dolakha, Nepal

Author: Rabin Prakash Dahal
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.base import clone
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from pyproj import Transformer

# ============================================================
# CONFIGURATION
# ============================================================

RESULTS = Path("results")
FIGURES = Path("figures")
MODELS = Path("models/spatial")

DATA = Path(
    "data/processed/dem/sailung_wind_terrain.parquet"
)

FEATURES = [
    "elevation_m",
    "slope_deg",
    "aspect_sin",
    "aspect_cos",
    "aspect_concentration",
    "tri_m",
    "tpi_330m",
    "tpi_990m",
    "local_relief_990m",
    "gentle_slope_fraction"
]

TARGET_MODELS = {
    "wind_speed_100m": "XGBoost",
    "power_density_100m": "Random_Forest"
}

BLOCK_SIZES = [2500, 5000, 10000]

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "font.size": 11
})

print("=" * 75)
print("SPATIAL MODEL INTERPRETATION")
print("=" * 75)

# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_parquet(DATA)

df = df.replace(
    [np.inf, -np.inf],
    np.nan
)

df["aspect_sin"] = np.sin(
    np.radians(df["aspect_deg"])
)

df["aspect_cos"] = np.cos(
    np.radians(df["aspect_deg"])
)

df = df.dropna(
    subset=[
        "latitude",
        "longitude",
        *TARGET_MODELS
    ]
).reset_index(drop=True)

oof = pd.read_parquet(
    RESULTS / "spatial_ml_oof_predictions.parquet"
)

if df.duplicated(
    ["latitude", "longitude"]
).any():
    raise ValueError("Duplicate spatial coordinates")

df = df.merge(
    oof,
    on=["latitude", "longitude"],
    how="left",
    validate="one_to_one"
)

X = df[FEATURES].copy()

print("Integrated observations:", len(df))

# ============================================================
# METRICS
# ============================================================

def metrics(actual, predicted):

    return {
        "mae": float(
            mean_absolute_error(actual, predicted)
        ),
        "rmse": float(
            np.sqrt(
                mean_squared_error(actual, predicted)
            )
        ),
        "r2": float(
            r2_score(actual, predicted)
        ) if len(actual) > 1 else np.nan,
        "bias": float(
            np.mean(predicted - actual)
        )
    }

# ============================================================
# RESOURCE INTENSITY ERROR ANALYSIS
# ============================================================

intensity_records = []
threshold_records = []

for target, model_name in TARGET_MODELS.items():

    actual = df[f"{target}_actual"].to_numpy()
    predicted = df[
        f"{target}_{model_name}"
    ].to_numpy()

    if not (
        np.isfinite(actual).all()
        and np.isfinite(predicted).all()
    ):
        raise ValueError("Incomplete OOF predictions")

    if not np.allclose(actual, df[target]):
        raise ValueError("Reference values do not match")

    quantile_groups = pd.qcut(
        actual,
        q=10,
        labels=False,
        duplicates="drop"
    )

    for group in np.unique(quantile_groups):

        mask = quantile_groups == group

        intensity_records.append({
            "target": target,
            "model": model_name,
            "decile": int(group + 1),
            "pixels": int(mask.sum()),
            "actual_mean": actual[mask].mean(),
            "predicted_mean": predicted[mask].mean(),
            "actual_min": actual[mask].min(),
            "actual_max": actual[mask].max(),
            **metrics(
                actual[mask],
                predicted[mask]
            )
        })

    thresholds = (
        [3, 4, 5]
        if target == "wind_speed_100m"
        else [50, 100, 150]
    )

    for threshold in thresholds:

        observed = actual >= threshold
        estimated = predicted >= threshold

        tp = int(np.sum(observed & estimated))
        fp = int(np.sum(~observed & estimated))
        fn = int(np.sum(observed & ~estimated))

        precision = (
            tp / (tp + fp)
            if tp + fp > 0 else np.nan
        )

        recall = (
            tp / (tp + fn)
            if tp + fn > 0 else np.nan
        )

        threshold_records.append({
            "target": target,
            "threshold": threshold,
            "reference_pixels": int(observed.sum()),
            "predicted_pixels": int(estimated.sum()),
            "true_positive": tp,
            "false_positive": fp,
            "false_negative": fn,
            "precision": precision,
            "recall": recall
        })

intensity = pd.DataFrame(intensity_records)
thresholds = pd.DataFrame(threshold_records)

intensity.to_csv(
    RESULTS / "spatial_ml_intensity_errors.csv",
    index=False
)

thresholds.to_csv(
    RESULTS / "spatial_ml_threshold_detection.csv",
    index=False
)

print("\nRESOURCE INTENSITY ERRORS")
print(intensity.round(4).to_string(index=False))

print("\nHIGH RESOURCE DETECTION")
print(thresholds.round(4).to_string(index=False))

# ============================================================
# METRIC COORDINATES
# ============================================================

transformer = Transformer.from_crs(
    "EPSG:4326",
    "EPSG:32645",
    always_xy=True
)

easting, northing = transformer.transform(
    df["longitude"].to_numpy(),
    df["latitude"].to_numpy()
)


def create_groups(block_size):

    bx = np.floor(
        (easting - easting.min()) / block_size
    ).astype(int)

    by = np.floor(
        (northing - northing.min()) / block_size
    ).astype(int)

    return np.array([
        f"{x}_{y}"
        for x, y in zip(bx, by)
    ])


def spatial_evaluation(
    model, features, target, groups
):

    y = df[target].to_numpy(dtype=float)

    cv = GroupKFold(n_splits=5)

    predictions = np.full(
        len(df), np.nan
    )

    for train_idx, test_idx in cv.split(
        features,
        groups=groups
    ):

        estimator = clone(model)

        estimator.fit(
            features.iloc[train_idx],
            y[train_idx]
        )

        predictions[test_idx] = np.maximum(
            estimator.predict(
                features.iloc[test_idx]
            ),
            0
        )

    if not np.isfinite(predictions).all():
        raise ValueError("Incomplete predictions")

    return metrics(y, predictions)

# ============================================================
# FEATURE ABLATION EXPERIMENTS
# ============================================================

FEATURE_SETS = {
    "All terrain features": FEATURES,

    "Elevation only": [
        "elevation_m"
    ],

    "TPI 990m only": [
        "tpi_990m"
    ],

    "Both TPI features": [
        "tpi_330m",
        "tpi_990m"
    ],

    "Without TPI 990m": [
        f for f in FEATURES
        if f != "tpi_990m"
    ],

    "Without both TPI features": [
        f for f in FEATURES
        if f not in [
            "tpi_330m",
            "tpi_990m"
        ]
    ]
}

ablation_records = []
block_records = []

for target, model_name in TARGET_MODELS.items():

    model = joblib.load(
        MODELS / f"{target}_best_model.joblib"
    )

    groups = create_groups(5000)

    print("\n" + "=" * 75)
    print("FEATURE ABLATION:", target)
    print("=" * 75)

    for name, selected_features in FEATURE_SETS.items():

        result = spatial_evaluation(
            model,
            X[selected_features],
            target,
            groups
        )

        ablation_records.append({
            "target": target,
            "model": model_name,
            "feature_set": name,
            "number_of_features": len(
                selected_features
            ),
            **result
        })

        print(
            f"{name:30s} "
            f"RMSE={result['rmse']:.4f} "
            f"R²={result['r2']:.4f}"
        )

    # ========================================================
    # SPATIAL BLOCK SIZE SENSITIVITY
    # ========================================================

    print("\nBLOCK SIZE SENSITIVITY:", target)

    for block_size in BLOCK_SIZES:

        groups = create_groups(block_size)

        result = spatial_evaluation(
            model,
            X,
            target,
            groups
        )

        block_records.append({
            "target": target,
            "model": model_name,
            "block_size_km": block_size / 1000,
            "number_of_blocks": len(
                np.unique(groups)
            ),
            **result
        })

        print(
            f"Block={block_size / 1000:.1f} km "
            f"Groups={len(np.unique(groups))} "
            f"RMSE={result['rmse']:.4f} "
            f"R²={result['r2']:.4f}"
        )

ablation = pd.DataFrame(ablation_records)
block_results = pd.DataFrame(block_records)

ablation.to_csv(
    RESULTS / "spatial_ml_feature_ablation.csv",
    index=False
)

block_results.to_csv(
    RESULTS / "spatial_ml_block_sensitivity.csv",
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


for target in TARGET_MODELS:

    unit = (
        "m/s"
        if target == "wind_speed_100m"
        else "W/m²"
    )

    # Prediction bias across resource intensity.

    subset = intensity[
        intensity["target"] == target
    ]

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(
        subset["decile"],
        subset["actual_mean"],
        marker="o",
        label="GWA reference"
    )

    ax.plot(
        subset["decile"],
        subset["predicted_mean"],
        marker="s",
        label="Out-of-fold prediction"
    )

    ax.set_xlabel("Resource intensity decile")
    ax.set_ylabel(f"Mean resource ({unit})")
    ax.set_title("Prediction by Resource Intensity")
    ax.set_xticks(range(1, 11))
    ax.legend()
    ax.grid(alpha=0.25)

    save_figure(
        fig,
        f"spatial_{target}_intensity.png"
    )

    # Systematic bias.

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.bar(
        subset["decile"],
        subset["bias"]
    )

    ax.axhline(0, color="black")

    ax.set_xlabel("Resource intensity decile")
    ax.set_ylabel(f"Prediction bias ({unit})")
    ax.set_title("Resource-Dependent Prediction Bias")

    save_figure(
        fig,
        f"spatial_{target}_intensity_bias.png"
    )

    # Feature ablation.

    subset = ablation[
        ablation["target"] == target
    ].sort_values("rmse")

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.barh(
        subset["feature_set"],
        subset["rmse"]
    )

    ax.invert_yaxis()
    ax.set_xlabel(f"Spatial CV RMSE ({unit})")
    ax.set_title("Terrain Feature Ablation")
    ax.grid(axis="x", alpha=0.2)

    save_figure(
        fig,
        f"spatial_{target}_ablation.png"
    )

    # Geographical validation sensitivity.

    subset = block_results[
        block_results["target"] == target
    ]

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(
        subset["block_size_km"],
        subset["r2"],
        marker="o",
        linewidth=2
    )

    ax.set_xlabel("Spatial block size (km)")
    ax.set_ylabel("Out-of-fold R²")
    ax.set_title("Spatial Validation Sensitivity")
    ax.grid(alpha=0.25)

    save_figure(
        fig,
        f"spatial_{target}_block_sensitivity.png"
    )

# ============================================================
# METADATA
# ============================================================

metadata = {
    "observations": len(df),
    "selected_models": TARGET_MODELS,
    "feature_sets": FEATURE_SETS,
    "block_sizes_m": BLOCK_SIZES,
    "validation_folds": 5,
    "limitations": [
        "GWA estimates are reference targets",
        "No independent measured wind observations",
        "Fixed model hyperparameters",
        "No spatial buffer between blocks",
        "Block sensitivity is exploratory",
        "Permutation importance is not causal importance"
    ]
}

with open(
    RESULTS / "spatial_interpretation_metadata.json",
    "w"
) as f:

    json.dump(metadata, f, indent=4)

print("\n" + "=" * 75)
print("FEATURE ABLATION SUMMARY")
print("=" * 75)

print(ablation.round(4).to_string(index=False))

print("\nSPATIAL BLOCK SENSITIVITY SUMMARY")
print(block_results.round(4).to_string(index=False))

print("\n" + "=" * 75)
print("SPATIAL INTERPRETATION COMPLETED")
print("=" * 75)

print("Scientific figures:", figure_count)
print("Results:", RESULTS.resolve())
print("Figures:", FIGURES.resolve())
