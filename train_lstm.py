import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["OMP_NUM_THREADS"] = "6"

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import tensorflow as tf
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42

tf.keras.utils.set_random_seed(SEED)
tf.config.threading.set_intra_op_parallelism_threads(6)
tf.config.threading.set_inter_op_parallelism_threads(2)

parser = argparse.ArgumentParser()

parser.add_argument(
    "--horizons",
    nargs="+",
    type=int,
    default=[1, 6, 24, 168, 720]
)

parser.add_argument(
    "--epochs",
    type=int,
    default=30
)

args = parser.parse_args()

LOOKBACK = 48
BATCH_SIZE = 512
EPOCHS = args.epochs
PATIENCE = 5

HORIZONS = args.horizons

DATA_PATH = Path(
    "data/processed/ml/sailung_temporal_features.parquet"
)

CONFIG_PATH = Path(
    "data/processed/ml/temporal_feature_config.json"
)

RESULT_DIR = Path("results")
FIGURE_DIR = Path("figures")
MODEL_DIR = Path("models/temporal/lstm")

for directory in [RESULT_DIR, FIGURE_DIR, MODEL_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

TARGETS = {
    "wind_speed": "nasa_wind_speed_100m",
    "power_density": "nasa_wind_power_density_100m",
    "energy": "low_wind_energy_kwh"
}

TARGET_NAMES = list(TARGETS.keys())

FEATURES = [
    "nasa_wind_speed_10m",
    "nasa_wind_speed_50m",
    "nasa_wind_speed_100m",
    "nasa_temperature_c",
    "nasa_pressure_pa",
    "nasa_relative_humidity",
    "nasa_air_density_moist",
    "nasa_wind_power_density_100m",
    "nasa_wind_shear_alpha",
    "nasa_solar_irradiance_wm2",
    "nasa_precipitation_mm",
    "era5_wind_speed_10m",
    "era5_wind_speed_100m",
    "era5_temperature_c",
    "era5_pressure_pa",
    "era5_air_density_moist",
    "era5_boundary_layer_height_m",
    "era5_wind_gust_10m",
    "low_wind_energy_kwh",
    "wind_direction_sin",
    "wind_direction_cos",
    "hour_sin",
    "hour_cos",
    "nasa_density_equivalent_speed"
]

CALENDAR_FEATURES = [
    "target_hour_sin",
    "target_hour_cos",
    "target_annual_sin",
    "target_annual_cos",
    "target_month_sin",
    "target_month_cos"
]

# ============================================================
# LOAD DATA
# ============================================================

total_start = time.perf_counter()

print("=" * 75)
print("PHYSICS-INFORMED MULTI-OUTPUT LSTM FORECASTING")
print("=" * 75)

with open(CONFIG_PATH) as f:
    config = json.load(f)

df = pd.read_parquet(DATA_PATH)

if "timestamp_utc" in df.columns:
    df["timestamp_utc"] = pd.to_datetime(
        df["timestamp_utc"], utc=True
    )

elif isinstance(df.index, pd.DatetimeIndex):
    df["timestamp_utc"] = pd.to_datetime(
        df.index, utc=True
    )

else:
    raise ValueError("UTC timestamp column not found")

df = df.sort_values("timestamp_utc").reset_index(drop=True)

missing_features = [
    feature for feature in FEATURES
    if feature not in df.columns
]

if missing_features:
    raise ValueError(
        f"Missing features: {missing_features}"
    )

time_difference = df["timestamp_utc"].diff().dropna()

if not time_difference.eq(pd.Timedelta(hours=1)).all():
    raise ValueError("Dataset is not continuous hourly data")

print("Dataset shape:", df.shape)
print("Sequence features:", len(FEATURES))
print("Lookback hours:", LOOKBACK)
print("Forecast horizons:", HORIZONS)
print("Batch size:", BATCH_SIZE)
print("Maximum epochs:", EPOCHS)

# ============================================================
# LOAD BASELINE RESULTS
# ============================================================

baseline = pd.read_parquet(
    RESULT_DIR / "baseline_forecasting_predictions.parquet"
)

baseline["forecast_origin"] = pd.to_datetime(
    baseline["forecast_origin"], utc=True
)

baseline["target_timestamp"] = pd.to_datetime(
    baseline["target_timestamp"], utc=True
)

selected_baselines = pd.read_csv(
    RESULT_DIR / "selected_baseline_test_performance.csv"
)

baseline_lookup = {
    (row.target, int(row.horizon_hours)): row.model
    for row in selected_baselines.itertuples()
}

# ============================================================
# TRAINING-ONLY FEATURE SCALING
# ============================================================

X_raw = df[FEATURES].to_numpy(dtype=np.float32)

if not np.isfinite(X_raw).all():
    raise ValueError("Non-finite input features detected")

train_rows = df["split"].eq("train").to_numpy()

feature_scaler = StandardScaler()

feature_scaler.fit(X_raw[train_rows])

X = feature_scaler.transform(X_raw).astype(np.float32)

joblib.dump(
    feature_scaler,
    MODEL_DIR / "feature_scaler.joblib"
)

print("Feature scaling completed")

# ============================================================
# TARGET-TIME CALENDAR FEATURES
# ============================================================

def create_calendar(horizon):

    timestamps = (
        df["timestamp_utc"]
        + pd.Timedelta(hours=horizon)
    ).dt.tz_convert(
        config.get("timezone", "Asia/Kathmandu")
    )

    hour = (
        timestamps.dt.hour.to_numpy()
        + timestamps.dt.minute.to_numpy() / 60.0
    )

    days_in_year = np.where(
        timestamps.dt.is_leap_year,
        366.0,
        365.0
    )

    annual_phase = (
        timestamps.dt.dayofyear.to_numpy()
        - 1
        + hour / 24.0
    ) / days_in_year

    month_phase = (
        timestamps.dt.month.to_numpy() - 1
    ) / 12.0

    calendar = np.column_stack([
        np.sin(2 * np.pi * hour / 24),
        np.cos(2 * np.pi * hour / 24),
        np.sin(2 * np.pi * annual_phase),
        np.cos(2 * np.pi * annual_phase),
        np.sin(2 * np.pi * month_phase),
        np.cos(2 * np.pi * month_phase)
    ])

    return calendar.astype(np.float32)

# ============================================================
# MEMORY-EFFICIENT SEQUENCE GENERATOR
# ============================================================

class WeatherSequence(tf.keras.utils.Sequence):

    def __init__(
        self,
        features,
        calendar,
        targets,
        indices,
        batch_size=BATCH_SIZE,
        shuffle=False
    ):

        self.features = features
        self.calendar = calendar
        self.targets = targets

        self.indices = np.asarray(
            indices, dtype=np.int64
        ).copy()

        self.batch_size = batch_size
        self.shuffle = shuffle

        self.offsets = np.arange(
            -LOOKBACK + 1, 1
        )

        self.rng = np.random.default_rng(SEED)

        self.on_epoch_end()

    def __len__(self):

        return int(
            np.ceil(len(self.indices) / self.batch_size)
        )

    def __getitem__(self, batch_index):

        batch_indices = self.indices[
            batch_index * self.batch_size:
            (batch_index + 1) * self.batch_size
        ]

        sequence_indices = (
            batch_indices[:, None]
            + self.offsets[None, :]
        )

        X_sequence = self.features[sequence_indices]

        X_calendar = self.calendar[batch_indices]

        y_batch = self.targets[batch_indices]

        return (
            {
                "weather_sequence": X_sequence,
                "target_calendar": X_calendar
            },
            y_batch
        )

    def on_epoch_end(self):

        if self.shuffle:
            self.rng.shuffle(self.indices)

# ============================================================
# MODEL ARCHITECTURE
# ============================================================

def build_model():

    sequence_input = tf.keras.Input(
        shape=(LOOKBACK, len(FEATURES)),
        name="weather_sequence"
    )

    calendar_input = tf.keras.Input(
        shape=(len(CALENDAR_FEATURES),),
        name="target_calendar"
    )

    x = tf.keras.layers.LSTM(
        32,
        return_sequences=True
    )(sequence_input)

    x = tf.keras.layers.Dropout(0.2)(x)

    x = tf.keras.layers.LSTM(16)(x)

    x = tf.keras.layers.Concatenate()([
        x,
        calendar_input
    ])

    x = tf.keras.layers.Dense(
        32,
        activation="relu"
    )(x)

    output = tf.keras.layers.Dense(
        len(TARGET_NAMES),
        name="forecast"
    )(x)

    model = tf.keras.Model(
        inputs=[sequence_input, calendar_input],
        outputs=output
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.001
        ),
        loss="mse",
        metrics=["mae"]
    )

    return model

# ============================================================
# EVALUATION METRICS
# ============================================================

def calculate_metrics(actual, predicted):

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    r2 = r2_score(actual, predicted)

    bias = np.mean(predicted - actual)

    if np.std(actual) > 0 and np.std(predicted) > 0:

        correlation = np.corrcoef(
            actual, predicted
        )[0, 1]

    else:
        correlation = np.nan

    return {
        "observations": len(actual),
        "mae": float(mae),
        "rmse": float(rmse),
        "r2": float(r2),
        "bias": float(bias),
        "pearson_r": float(correlation),
        "nrmse_percent": (
            float(100 * rmse / np.mean(actual))
            if np.mean(actual) > 0
            else np.nan
        )
    }

# ============================================================
# TRAIN MODELS
# ============================================================

all_metrics = []
all_predictions = []
all_histories = []

sequence_available = (
    np.arange(len(df)) >= LOOKBACK - 1
)

for horizon in HORIZONS:

    print("\n" + "=" * 75)
    print(f"FORECAST HORIZON: {horizon} HOURS")
    print("=" * 75)

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED)

    horizon_start = time.perf_counter()

    target_columns = [
        f"target_{target}_{horizon}h"
        for target in TARGET_NAMES
    ]

    y_raw = df[target_columns].to_numpy(
        dtype=np.float32
    )

    calendar = create_calendar(horizon)

    valid = (
        df[f"valid_forecast_{horizon}h"]
        .fillna(False)
        .to_numpy(dtype=bool)
        & np.isfinite(y_raw).all(axis=1)
        & sequence_available
    )

    indices = {}

    for split in ["train", "validation", "test"]:

        indices[split] = np.flatnonzero(
            valid
            & df["split"].eq(split).to_numpy()
        )

        print(
            f"{split.capitalize()} observations:",
            len(indices[split])
        )

        if len(indices[split]) == 0:
            raise ValueError(
                f"No observations for {split}"
            )

    # Fit target scaler on training observations only

    target_scaler = StandardScaler()

    target_scaler.fit(
        y_raw[indices["train"]]
    )

    y = target_scaler.transform(
        y_raw
    ).astype(np.float32)

    joblib.dump(
        target_scaler,
        MODEL_DIR / f"target_scaler_{horizon}h.joblib"
    )

    train_generator = WeatherSequence(
        X,
        calendar,
        y,
        indices["train"],
        shuffle=True
    )

    validation_generator = WeatherSequence(
        X,
        calendar,
        y,
        indices["validation"],
        shuffle=False
    )

    model = build_model()

    if horizon == HORIZONS[0]:
        model.summary()

    model_path = (
        MODEL_DIR / f"lstm_{horizon}h.keras"
    )

    callbacks = [

        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=PATIENCE,
            restore_best_weights=True
        ),

        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-5,
            verbose=1
        ),

        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(model_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=1
        ),

        tf.keras.callbacks.TerminateOnNaN(),

        tf.keras.callbacks.CSVLogger(
            str(
                MODEL_DIR
                / f"training_log_{horizon}h.csv"
            )
        )
    ]

    history = model.fit(
        train_generator,
        validation_data=validation_generator,
        epochs=EPOCHS,
        callbacks=callbacks,
        workers=1,
        use_multiprocessing=False,
        max_queue_size=2,
        verbose=2
    )

    training_seconds = (
        time.perf_counter() - horizon_start
    )

    model = tf.keras.models.load_model(model_path)

    print(
        f"Training completed in "
        f"{training_seconds / 60:.2f} minutes"
    )

    # ========================================================
    # SAVE TRAINING HISTORY
    # ========================================================

    history_df = pd.DataFrame(history.history)

    history_df["epoch"] = (
        np.arange(len(history_df)) + 1
    )

    history_df["horizon_hours"] = horizon

    all_histories.append(history_df)

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        history_df["epoch"],
        history_df["loss"],
        label="Training"
    )

    ax.plot(
        history_df["epoch"],
        history_df["val_loss"],
        label="Validation"
    )

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Standardized MSE")
    ax.set_title(f"LSTM learning curves: {horizon} h")
    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / f"lstm_learning_curve_{horizon}h.png",
        dpi=300
    )

    plt.close(fig)

    # ========================================================
    # VALIDATION AND TEST EVALUATION
    # ========================================================

    for split in ["validation", "test"]:

        split_indices = indices[split]

        generator = WeatherSequence(
            X,
            calendar,
            y,
            split_indices,
            shuffle=False
        )

        predicted_scaled = model.predict(
            generator,
            verbose=0,
            workers=1,
            max_queue_size=2
        )

        predicted = target_scaler.inverse_transform(
            predicted_scaled
        )

        predicted = np.maximum(predicted, 0)

        if not np.isfinite(predicted).all():
            raise ValueError(
                "Non-finite predictions detected"
            )

        origins = df.loc[
            split_indices,
            "timestamp_utc"
        ].reset_index(drop=True)

        timestamps = (
            origins + pd.Timedelta(hours=horizon)
        )

        print("\n" + split.upper() + " PERFORMANCE")

        for j, target in enumerate(TARGET_NAMES):

            actual = y_raw[split_indices, j]

            prediction_df = pd.DataFrame({
                "forecast_origin": origins,
                "target_timestamp": timestamps,
                "actual": actual,
                "LSTM": predicted[:, j]
            })

            baseline_name = baseline_lookup[
                (target, horizon)
            ]

            baseline_columns = list(dict.fromkeys([
                "forecast_origin",
                "target_timestamp",
                "actual",
                "Persistence",
                baseline_name
            ]))

            reference = baseline.loc[
                baseline["target"].eq(target)
                & baseline["horizon_hours"].eq(horizon)
                & baseline["split"].eq(split),
                baseline_columns
            ].copy()

            reference["Selected_Baseline"] = (
                reference[baseline_name]
            )

            reference = reference.rename(
                columns={"actual": "baseline_actual"}
            )

            reference = reference[[
                "forecast_origin",
                "target_timestamp",
                "baseline_actual",
                "Persistence",
                "Selected_Baseline"
            ]]

            merged = prediction_df.merge(
                reference,
                on=[
                    "forecast_origin",
                    "target_timestamp"
                ],
                how="inner",
                validate="one_to_one"
            )

            if (
                len(merged) != len(reference)
                or len(merged) != len(prediction_df)
            ):

                raise ValueError(
                    "Forecast origins do not match "
                    f"the baseline: {target}, "
                    f"{horizon}h, {split}"
                )

            if not np.allclose(
                merged["actual"],
                merged["baseline_actual"],
                rtol=1e-5,
                atol=1e-5
            ):

                raise ValueError(
                    "Actual target values do not match"
                )

            metrics = calculate_metrics(
                merged["actual"],
                merged["LSTM"]
            )

            baseline_rmse = np.sqrt(
                mean_squared_error(
                    merged["actual"],
                    merged["Selected_Baseline"]
                )
            )

            persistence_rmse = np.sqrt(
                mean_squared_error(
                    merged["actual"],
                    merged["Persistence"]
                )
            )

            metrics.update({
                "target": target,
                "horizon_hours": horizon,
                "split": split,
                "model": "LSTM",
                "training_observations": len(
                    indices["train"]
                ),
                "training_seconds": training_seconds,
                "epochs_trained": len(history_df),
                "best_baseline": baseline_name,
                "baseline_rmse": baseline_rmse,
                "baseline_skill_percent": 100 * (
                    1 - metrics["rmse"] / baseline_rmse
                ),
                "persistence_skill_percent": 100 * (
                    1 - metrics["rmse"] / persistence_rmse
                )
            })

            all_metrics.append(metrics)

            merged["target"] = target
            merged["horizon_hours"] = horizon
            merged["split"] = split

            merged = merged.drop(
                columns="baseline_actual"
            )

            all_predictions.append(merged)

            print(
                f"{target:15s} "
                f"MAE={metrics['mae']:.4f}  "
                f"RMSE={metrics['rmse']:.4f}  "
                f"R²={metrics['r2']:.4f}  "
                f"Skill={metrics['baseline_skill_percent']:.2f}%"
            )

    # Save intermediate results after every horizon

    suffix = "_".join(map(str, HORIZONS))

    pd.DataFrame(all_metrics).to_csv(
        RESULT_DIR / f"lstm_metrics_{suffix}.csv",
        index=False
    )

    pd.concat(
        all_predictions,
        ignore_index=True
    ).to_parquet(
        RESULT_DIR / f"lstm_predictions_{suffix}.parquet",
        index=False
    )

    pd.concat(
        all_histories,
        ignore_index=True
    ).to_csv(
        RESULT_DIR / f"lstm_history_{suffix}.csv",
        index=False
    )

    print(f"[MODEL] {model_path}")

# ============================================================
# FINAL RESULTS
# ============================================================

metrics_df = pd.DataFrame(all_metrics)

predictions_df = pd.concat(
    all_predictions,
    ignore_index=True
)

history_df = pd.concat(
    all_histories,
    ignore_index=True
)

test_df = metrics_df[
    metrics_df["split"].eq("test")
].copy()

full_run = sorted(set(HORIZONS)) == [
    1, 6, 24, 168, 720
]

if full_run:

    metrics_df.to_csv(
        RESULT_DIR / "lstm_metrics.csv",
        index=False
    )

    test_df.to_csv(
        RESULT_DIR / "lstm_test_performance.csv",
        index=False
    )

    predictions_df.to_parquet(
        RESULT_DIR / "lstm_predictions.parquet",
        index=False
    )

    history_df.to_csv(
        RESULT_DIR / "lstm_training_history.csv",
        index=False
    )

# ============================================================
# SCIENTIFIC FIGURES
# ============================================================

UNITS = {
    "wind_speed": "m/s",
    "power_density": "W/m²",
    "energy": "kWh"
}

for target in TARGET_NAMES:

    subset = test_df[
        test_df["target"].eq(target)
    ].sort_values("horizon_hours")

    for metric in [
        "rmse",
        "r2",
        "baseline_skill_percent"
    ]:

        fig, ax = plt.subplots(figsize=(9, 5))

        ax.plot(
            subset["horizon_hours"],
            subset[metric],
            marker="o",
            label="LSTM"
        )

        if metric == "rmse":

            ax.plot(
                subset["horizon_hours"],
                subset["baseline_rmse"],
                marker="s",
                linestyle="--",
                label="Selected baseline"
            )

            ax.set_ylabel(
                f"RMSE ({UNITS[target]})"
            )

        elif metric == "baseline_skill_percent":

            ax.axhline(
                0,
                linestyle="--",
                color="black",
                linewidth=1
            )

            ax.set_ylabel("Baseline skill (%)")

        else:

            ax.set_ylabel("R²")

        ax.set_xscale("log")
        ax.set_xticks(subset["horizon_hours"])

        ax.set_xticklabels(
            subset["horizon_hours"].astype(str)
        )

        ax.set_xlabel("Forecast horizon (hours)")

        ax.set_title(
            f"LSTM: {target.replace('_', ' ').title()}"
        )

        ax.grid(alpha=0.3)
        ax.legend()

        fig.tight_layout()

        fig.savefig(
            FIGURE_DIR
            / f"lstm_{target}_{metric}_{suffix}.png",
            dpi=300
        )

        plt.close(fig)

# ============================================================
# METADATA
# ============================================================

metadata = {
    "model": "Multi-output LSTM",
    "features": FEATURES,
    "calendar_features": CALENDAR_FEATURES,
    "targets": TARGETS,
    "target_order": TARGET_NAMES,
    "lookback_hours": LOOKBACK,
    "horizons_hours": HORIZONS,
    "batch_size": BATCH_SIZE,
    "maximum_epochs": EPOCHS,
    "early_stopping_patience": PATIENCE,
    "random_seed": SEED,
    "device": "CPU",
    "tensorflow_version": tf.__version__,
    "feature_scaling": "Training data only",
    "target_scaling": "Training data only per horizon",
    "architecture": {
        "lstm_units": [32, 16],
        "dropout": 0.2,
        "dense_units": 32,
        "output_units": 3
    },
    "limitations": [
        "Retrospective meteorological inputs",
        "No operational numerical weather forecasts",
        "Model-derived wind speed and power density",
        "Hypothetical turbine energy production",
        "Long-horizon point predictions are statistical estimates"
    ]
}

with open(
    MODEL_DIR / f"lstm_metadata_{suffix}.json",
    "w"
) as f:

    json.dump(metadata, f, indent=4)

print("\n" + "=" * 75)
print("LSTM TEST PERFORMANCE")
print("=" * 75)

print(
    test_df[[
        "target",
        "horizon_hours",
        "mae",
        "rmse",
        "r2",
        "baseline_rmse",
        "baseline_skill_percent",
        "epochs_trained"
    ]].round(4).to_string(index=False)
)

print("\n" + "=" * 75)
print("LSTM FORECASTING COMPLETED")
print("=" * 75)

print("Trained models:", len(HORIZONS))
print("Evaluation records:", len(metrics_df))
print("Prediction rows:", len(predictions_df))

print(
    "Total runtime (minutes):",
    round(
        (time.perf_counter() - total_start) / 60,
        2
    )
)

print("Models:", MODEL_DIR.resolve())
print("Results:", RESULT_DIR.resolve())
print("Figures:", FIGURE_DIR.resolve())
