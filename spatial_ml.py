"""
Terrain-Based Spatial Wind Resource Prediction
Sailung, Dolakha, Nepal

Author: Rabin Prakash Dahal

Models:
    Mean Baseline
    Linear Regression
    Ridge Regression
    Random Forest
    XGBoost
"""

from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from pyproj import Transformer

from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.inspection import permutation_importance

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from xgboost import XGBRegressor

# ============================================================
# CONFIGURATION
# ============================================================

DATA = Path(
    "data/processed/dem/sailung_wind_terrain.parquet"
)

RESULTS = Path("results")
FIGURES = Path("figures")
MODELS = Path("models/spatial")

for directory in [RESULTS, FIGURES, MODELS]:
    directory.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
N_JOBS = 4
N_SPLITS = 5
BLOCK_SIZE_M = 5000

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "font.size": 11
})

print("=" * 75)
print("SPATIAL MACHINE LEARNING")
print("=" * 75)

# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_parquet(DATA)

print("Original dataset:", df.shape)

df = df.replace(
    [np.inf, -np.inf],
    np.nan
)

# ============================================================
# FEATURE ENGINEERING
# ============================================================

aspect_rad = np.radians(df["aspect_deg"])

df["aspect_sin"] = np.sin(aspect_rad)
df["aspect_cos"] = np.cos(aspect_rad)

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

TARGETS = {
    "wind_speed_100m": "Wind speed (m/s)",
    "power_density_100m": "Power density (W/m²)"
}

required = FEATURES + list(TARGETS)

missing = set(required) - set(df.columns)

if missing:
    raise ValueError(f"Missing columns: {missing}")

df = df.dropna(
    subset=list(TARGETS) + ["latitude", "longitude"]
).reset_index(drop=True)

X = df[FEATURES].copy()

print("\nINPUT FEATURES")

for feature in FEATURES:
    print(feature)

print("\nMissing feature values:")
print(X.isna().sum())

# ============================================================
# SPATIAL BLOCK GENERATION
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

df["easting_m"] = easting
df["northing_m"] = northing

df["block_x"] = np.floor(
    (easting - easting.min()) / BLOCK_SIZE_M
).astype(int)

df["block_y"] = np.floor(
    (northing - northing.min()) / BLOCK_SIZE_M
).astype(int)

df["spatial_block"] = (
    df["block_x"].astype(str)
    + "_"
    + df["block_y"].astype(str)
)

groups = df["spatial_block"].to_numpy()

print("\nSPATIAL CROSS-VALIDATION")
print("Block size:", BLOCK_SIZE_M, "m")
print("Number of blocks:", len(np.unique(groups)))
print("Number of folds:", N_SPLITS)

if len(np.unique(groups)) < N_SPLITS:
    raise ValueError("Insufficient spatial blocks.")

cv = GroupKFold(n_splits=N_SPLITS)

splits = list(cv.split(X, groups=groups))

df["validation_fold"] = -1

for fold, (train_idx, test_idx) in enumerate(
    splits, start=1
):

    train_groups = set(groups[train_idx])
    test_groups = set(groups[test_idx])

    if train_groups.intersection(test_groups):
        raise ValueError("Spatial group leakage detected.")

    df.loc[test_idx, "validation_fold"] = fold

    print(
        f"Fold {fold}: "
        f"Train={len(train_idx)}, "
        f"Validation={len(test_idx)}, "
        f"Validation blocks={len(test_groups)}"
    )

if (df["validation_fold"] < 1).any():
    raise ValueError("Incomplete fold assignment.")

# ============================================================
# MODEL DEFINITIONS
# ============================================================

def make_pipeline(model, scale=False):

    steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if scale:
        steps.append(
            ("scaler", StandardScaler())
        )

    steps.append(("model", model))

    return Pipeline(steps)


model_templates = {

    "Mean_Baseline": make_pipeline(
        DummyRegressor(strategy="mean")
    ),

    "Linear_Regression": make_pipeline(
        LinearRegression(),
        scale=True
    ),

    "Ridge_Regression": make_pipeline(
        Ridge(alpha=10.0),
        scale=True
    ),

    "Random_Forest": make_pipeline(
        RandomForestRegressor(
            n_estimators=250,
            max_depth=15,
            min_samples_leaf=5,
            max_features=0.8,
            random_state=RANDOM_STATE,
            n_jobs=N_JOBS
        )
    ),

    "XGBoost": make_pipeline(
        XGBRegressor(
            n_estimators=400,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            objective="reg:squarederror",
            tree_method="hist",
            random_state=RANDOM_STATE,
            n_jobs=N_JOBS,
            verbosity=0
        )
    )
}

# ============================================================
# EVALUATION FUNCTION
# ============================================================

def evaluate(y_true, y_pred):

    mae = mean_absolute_error(
        y_true, y_pred
    )

    rmse = np.sqrt(
        mean_squared_error(y_true, y_pred)
    )

    r2 = r2_score(
        y_true, y_pred
    )

    mean_target = np.mean(y_true)

    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "r2": float(r2),
        "bias": float(
            np.mean(y_pred - y_true)
        ),
        "nrmse_percent": float(
            100 * rmse / mean_target
        ) if mean_target > 0 else np.nan
    }

# ============================================================
# SPATIAL CROSS-VALIDATION
# ============================================================

fold_records = []
summary_records = []
importance_records = []

oof = df[[
    "latitude",
    "longitude",
    "spatial_block",
    "validation_fold"
]].copy()

for target, target_label in TARGETS.items():

    y = df[target].to_numpy(dtype=float)

    oof[f"{target}_actual"] = y

    print("\n" + "=" * 75)
    print("TARGET:", target)
    print("=" * 75)

    for model_name, template in model_templates.items():

        print("\nMODEL:", model_name)

        predictions = np.full(
            len(df), np.nan
        )

        start = time.perf_counter()

        for fold, (train_idx, test_idx) in enumerate(
            splits, start=1
        ):

            model = clone(template)

            X_train = X.iloc[train_idx]
            X_test = X.iloc[test_idx]

            y_train = y[train_idx]
            y_test = y[test_idx]

            model.fit(X_train, y_train)

            pred = model.predict(X_test)

            # Wind speed and power density cannot be negative.
            pred = np.maximum(pred, 0)

            predictions[test_idx] = pred

            metrics = evaluate(y_test, pred)

            fold_records.append({
                "target": target,
                "model": model_name,
                "fold": fold,
                "training_pixels": len(train_idx),
                "validation_pixels": len(test_idx),
                **metrics
            })

            print(
                f"Fold {fold}: "
                f"MAE={metrics['mae']:.4f}, "
                f"RMSE={metrics['rmse']:.4f}, "
                f"R²={metrics['r2']:.4f}"
            )

            # Feature importance on held-out spatial blocks.
            if model_name in [
                "Random_Forest",
                "XGBoost"
            ]:

                def clipped_mae_score(estimator, features, labels):
                    prediction = np.maximum(
                        estimator.predict(features), 0
                    )
                    return -mean_absolute_error(
                        labels, prediction
                    )

                importance = permutation_importance(
                    model,
                    X_test,
                    y_test,
                    scoring=clipped_mae_score,
                    n_repeats=3,
                    random_state=RANDOM_STATE + fold,
                    n_jobs=1
                )

                for feature, mean_imp, std_imp in zip(
                    FEATURES,
                    importance.importances_mean,
                    importance.importances_std
                ):

                    importance_records.append({
                        "target": target,
                        "model": model_name,
                        "fold": fold,
                        "feature": feature,
                        "importance_mean": mean_imp,
                        "importance_std": std_imp
                    })

        if not np.isfinite(predictions).all():
            raise ValueError(
                f"Incomplete predictions: {model_name}"
            )

        metrics = evaluate(y, predictions)

        elapsed = time.perf_counter() - start

        summary_records.append({
            "target": target,
            "model": model_name,
            "validation_pixels": len(y),
            "runtime_seconds": elapsed,
            **metrics
        })

        oof[
            f"{target}_{model_name}"
        ] = predictions

        print(
            f"Overall: "
            f"MAE={metrics['mae']:.4f}, "
            f"RMSE={metrics['rmse']:.4f}, "
            f"R²={metrics['r2']:.4f}"
        )

        print(f"Runtime: {elapsed:.2f} seconds")

# ============================================================
# MODEL COMPARISON
# ============================================================

summary = pd.DataFrame(summary_records)
fold_results = pd.DataFrame(fold_records)

fold_variability = fold_results.groupby(
    ["target", "model"]
).agg(
    fold_rmse_mean=("rmse", "mean"),
    fold_rmse_std=("rmse", "std"),
    fold_r2_mean=("r2", "mean"),
    fold_r2_std=("r2", "std")
).reset_index()

summary = summary.merge(
    fold_variability,
    on=["target", "model"]
)

summary["rmse_skill_percent"] = np.nan

for target in TARGETS:

    baseline_rmse = summary.loc[
        (summary["target"] == target)
        & (summary["model"] == "Mean_Baseline"),
        "rmse"
    ].iloc[0]

    mask = summary["target"] == target

    summary.loc[mask, "rmse_skill_percent"] = (
        100 * (
            1 - summary.loc[mask, "rmse"]
            / baseline_rmse
        )
    )

summary = summary.sort_values(
    ["target", "rmse"]
)

summary.to_csv(
    RESULTS / "spatial_ml_model_comparison.csv",
    index=False
)

fold_results.to_csv(
    RESULTS / "spatial_ml_fold_metrics.csv",
    index=False
)

oof.to_parquet(
    RESULTS / "spatial_ml_oof_predictions.parquet",
    index=False
)

print("\n" + "=" * 75)
print("SPATIAL MODEL COMPARISON")
print("=" * 75)

print(
    summary[[
        "target",
        "model",
        "mae",
        "rmse",
        "r2",
        "bias",
        "rmse_skill_percent",
        "fold_rmse_std"
    ]].round(4).to_string(index=False)
)

# ============================================================
# PERMUTATION FEATURE IMPORTANCE
# ============================================================

importance_df = pd.DataFrame(
    importance_records
)

importance_df.to_csv(
    RESULTS / "spatial_ml_permutation_importance_folds.csv",
    index=False
)

importance_summary = importance_df.groupby(
    ["target", "model", "feature"]
).agg(
    mean_importance=("importance_mean", "mean"),
    fold_std=("importance_mean", "std")
).reset_index()

importance_summary = importance_summary.sort_values(
    ["target", "model", "mean_importance"],
    ascending=[True, True, False]
)

importance_summary.to_csv(
    RESULTS / "spatial_ml_feature_importance.csv",
    index=False
)

print("\nPERMUTATION FEATURE IMPORTANCE")

print(
    importance_summary.round(4).to_string(index=False)
)

# ============================================================
# REFIT BEST MODELS ON ALL AVAILABLE DATA
# ============================================================

best_models = {}

for target in TARGETS:

    best_row = summary.loc[
        summary["target"] == target
    ].iloc[0]

    best_name = best_row["model"]

    best_model = clone(
        model_templates[best_name]
    )

    best_model.fit(
        X,
        df[target].to_numpy()
    )

    output = MODELS / f"{target}_best_model.joblib"

    joblib.dump(best_model, output)

    best_models[target] = {
        "model": best_name,
        "spatial_cv_rmse": float(best_row["rmse"]),
        "spatial_cv_r2": float(best_row["r2"]),
        "model_path": str(output)
    }

    print("\nBEST MODEL:", target)
    print(best_name)
    print("Saved:", output)

# ============================================================
# FIGURE FUNCTIONS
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


# ============================================================
# SPATIAL CROSS-VALIDATION MAP
# ============================================================

fig, ax = plt.subplots(figsize=(12, 8))

im = ax.scatter(
    df["longitude"],
    df["latitude"],
    c=df["validation_fold"],
    cmap="tab10",
    vmin=0.5,
    vmax=N_SPLITS + 0.5,
    marker="s",
    s=9
)

ax.set_xlabel("Longitude (°E)")
ax.set_ylabel("Latitude (°N)")
ax.set_title("Spatial Block Cross-Validation")

ax.set_aspect(
    1 / np.cos(np.radians(df["latitude"].mean()))
)

fig.colorbar(
    im,
    ax=ax,
    ticks=np.arange(1, N_SPLITS + 1),
    label="Validation fold"
)

save_figure(
    fig,
    "spatial_ml_validation_blocks.png"
)

# ============================================================
# MODEL PERFORMANCE FIGURES
# ============================================================

for target, target_label in TARGETS.items():

    subset = summary[
        summary["target"] == target
    ].sort_values("rmse")

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.barh(
        subset["model"],
        subset["rmse"]
    )

    ax.invert_yaxis()
    ax.set_xlabel(f"RMSE — {target_label}")
    ax.set_title("Spatial Cross-Validation: Model Comparison")
    ax.grid(axis="x", alpha=0.2)

    save_figure(
        fig,
        f"spatial_ml_{target}_rmse.png"
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.barh(
        subset["model"],
        subset["r2"]
    )

    ax.invert_yaxis()
    ax.set_xlabel("Out-of-fold R²")
    ax.set_title("Spatial Prediction Performance")
    ax.axvline(0, color="black", linewidth=1)

    save_figure(
        fig,
        f"spatial_ml_{target}_r2.png"
    )

# ============================================================
# BEST MODEL PREDICTION FIGURES
# ============================================================

for target, target_label in TARGETS.items():

    model_name = best_models[target]["model"]

    actual = oof[
        f"{target}_actual"
    ].to_numpy()

    predicted = oof[
        f"{target}_{model_name}"
    ].to_numpy()

    residual = predicted - actual

    # Predicted versus actual GWA values.

    fig, ax = plt.subplots(figsize=(8, 7))

    im = ax.hexbin(
        actual,
        predicted,
        gridsize=45,
        mincnt=1,
        bins="log",
        cmap="viridis"
    )

    lower = min(actual.min(), predicted.min())
    upper = max(actual.max(), predicted.max())

    ax.plot(
        [lower, upper],
        [lower, upper],
        "--",
        color="red",
        label="Perfect agreement"
    )

    ax.set_xlabel(f"GWA reference: {target_label}")
    ax.set_ylabel(f"Predicted: {target_label}")
    ax.set_title(f"Spatial Prediction — {model_name}")
    ax.legend()

    fig.colorbar(im, ax=ax, label="Pixel count")

    save_figure(
        fig,
        f"spatial_ml_{target}_agreement.png"
    )

    # Out-of-fold spatial prediction map.

    fig, ax = plt.subplots(figsize=(12, 8))

    im = ax.scatter(
        df["longitude"],
        df["latitude"],
        c=predicted,
        cmap="turbo",
        marker="s",
        s=9,
        vmin=0,
        vmax=max(actual.max(), predicted.max())
    )

    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_title(
        f"Out-of-Fold Spatial Prediction — {model_name}"
    )

    ax.set_aspect(
        1 / np.cos(np.radians(df["latitude"].mean()))
    )

    fig.colorbar(
        im, ax=ax,
        label=target_label
    )

    save_figure(
        fig,
        f"spatial_ml_{target}_prediction_map.png"
    )

    # Spatial residual map.

    limit = np.percentile(
        np.abs(residual), 98
    )

    limit = max(limit, 1e-8)

    fig, ax = plt.subplots(figsize=(12, 8))

    im = ax.scatter(
        df["longitude"],
        df["latitude"],
        c=residual,
        cmap="coolwarm",
        marker="s",
        s=9,
        vmin=-limit,
        vmax=limit
    )

    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_title("Spatial Prediction Residuals")

    ax.set_aspect(
        1 / np.cos(np.radians(df["latitude"].mean()))
    )

    fig.colorbar(
        im,
        ax=ax,
        label=f"Predicted − reference: {target_label}",
        extend="both"
    )

    save_figure(
        fig,
        f"spatial_ml_{target}_residual_map.png"
    )

# ============================================================
# FEATURE IMPORTANCE FIGURES
# ============================================================

for target in TARGETS:

    for model_name in [
        "Random_Forest",
        "XGBoost"
    ]:

        subset = importance_summary.loc[
            (importance_summary["target"] == target)
            & (importance_summary["model"] == model_name)
        ].sort_values("mean_importance")

        fig, ax = plt.subplots(figsize=(10, 7))

        ax.barh(
            subset["feature"],
            subset["mean_importance"],
            xerr=subset["fold_std"],
            capsize=3
        )

        ax.axvline(0, color="black", linewidth=1)

        ax.set_xlabel(
            "Increase in validation MAE after permutation"
        )

        ax.set_title(
            f"Terrain Feature Importance — {model_name}"
        )

        ax.grid(axis="x", alpha=0.2)

        save_figure(
            fig,
            f"spatial_ml_{target}_{model_name}_importance.png"
        )

# ============================================================
# SAVE SPATIAL BLOCK ASSIGNMENTS
# ============================================================

df[[
    "latitude",
    "longitude",
    "easting_m",
    "northing_m",
    "spatial_block",
    "validation_fold"
]].to_csv(
    RESULTS / "spatial_ml_block_assignments.csv",
    index=False
)

# ============================================================
# METADATA
# ============================================================

metadata = {
    "project": "Sailung Spatial Wind Resource Prediction",
    "observations": len(df),
    "features": FEATURES,
    "targets": list(TARGETS),
    "models": list(model_templates),
    "random_state": RANDOM_STATE,
    "validation": {
        "method": "GroupKFold",
        "folds": N_SPLITS,
        "block_size_m": BLOCK_SIZE_M,
        "spatial_blocks": int(len(np.unique(groups))),
        "coordinate_system": "EPSG:32645"
    },
    "best_models": best_models,
    "limitations": [
        "Targets are GWA climatological model estimates",
        "No independent measured wind observations",
        "Adjacent spatial blocks may remain correlated",
        "No spatial buffer between training and validation",
        "Model selection uses the same cross-validation results",
        "Hyperparameters are fixed preliminary choices",
        "Negative predictions clipped to zero",
        "No extrapolation validation outside study region"
    ]
}

with open(
    RESULTS / "spatial_ml_metadata.json", "w"
) as f:

    json.dump(metadata, f, indent=4)

print("\n" + "=" * 75)
print("SPATIAL MACHINE LEARNING COMPLETED")
print("=" * 75)

print("Observations:", len(df))
print("Input features:", len(FEATURES))
print("Prediction targets:", len(TARGETS))
print("Models per target:", len(model_templates))
print("Spatial folds:", N_SPLITS)
print("Scientific figures:", figure_count)

print("\nBEST MODELS")

for target, information in best_models.items():

    print(
        target,
        information["model"],
        f"RMSE={information['spatial_cv_rmse']:.4f}",
        f"R²={information['spatial_cv_r2']:.4f}"
    )

print("\nResults:", RESULTS.resolve())
print("Models:", MODELS.resolve())
print("Figures:", FIGURES.resolve())
