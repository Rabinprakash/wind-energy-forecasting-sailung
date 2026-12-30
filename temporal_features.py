"""
Physics-Informed Temporal Feature Engineering
Wind Energy Forecasting in Sailung, Nepal

Author: Rabin Prakash Dahal
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd

# ============================================================
# CONFIGURATION
# ============================================================

PROCESSED = Path("data/processed")
OUTPUT = PROCESSED / "ml"
RESULTS = Path("results")

OUTPUT.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

LAGS = [1, 2, 3, 6, 12, 24, 48, 72, 168]

WINDOWS = [3, 6, 12, 24, 48, 72, 168]

HORIZONS = [1, 6, 24, 168, 720]

TIMEZONE = "Asia/Kathmandu"

print("=" * 75)
print("PHYSICS-INFORMED TEMPORAL FEATURE ENGINEERING")
print("=" * 75)

# ============================================================
# LOAD AND VALIDATE DATA
# ============================================================

def load_hourly(path):

    df = pd.read_csv(path)

    df["timestamp_utc"] = pd.to_datetime(
        df["timestamp_utc"],
        utc=True
    )

    df = df.sort_values(
        "timestamp_utc"
    ).reset_index(drop=True)

    if df["timestamp_utc"].duplicated().any():
        raise ValueError(f"Duplicate timestamps: {path}")

    expected = pd.date_range(
        start="2006-01-01",
        end="2025-12-31 23:00:00",
        freq="h",
        tz="UTC"
    )

    actual = pd.DatetimeIndex(df["timestamp_utc"])

    if not actual.equals(expected):
        raise ValueError(f"Invalid hourly timeline: {path}")

    print("[OK]", path.name, df.shape)

    return df


nasa = load_hourly(
    PROCESSED / "sailung_wind_physics.csv"
)

era5 = load_hourly(
    PROCESSED / "era5_sailung_processed.csv"
)

energy = load_hourly(
    PROCESSED / "sailung_wind_energy.csv"
)

# ============================================================
# SELECT NASA POWER FEATURES
# ============================================================

NASA_COLUMNS = [
    "wind_speed_10m",
    "wind_speed_50m",
    "wind_speed_100m",
    "temperature_c",
    "pressure_pa",
    "relative_humidity",
    "specific_humidity_gkg",
    "air_density_moist",
    "wind_power_density_100m",
    "wind_shear_alpha",
    "wind_direction_50m",
    "precipitation_mm",
    "solar_irradiance_wm2"
]

ERA5_COLUMNS = [
    "wind_speed_10m",
    "wind_speed_100m",
    "temperature_c",
    "pressure_pa",
    "relative_humidity",
    "specific_humidity_gkg",
    "air_density_moist",
    "wind_power_density_100m",
    "boundary_layer_height_m",
    "wind_gust_10m"
]

ENERGY_COLUMNS = {
    "conventional_1mw_variable_shear_power_kw":
        "conventional_power_kw",

    "low_wind_1mw_variable_shear_power_kw":
        "low_wind_power_kw",

    "low_wind_1mw_variable_shear_energy_kwh":
        "low_wind_energy_kwh"
}


def select_columns(df, columns, prefix):

    missing = set(columns) - set(df.columns)

    if missing:
        raise ValueError(
            f"{prefix} missing columns: {missing}"
        )

    selected = df[
        ["timestamp_utc"] + columns
    ].copy()

    selected = selected.rename(
        columns={
            c: f"{prefix}_{c}"
            for c in columns
        }
    )

    return selected


nasa_selected = select_columns(
    nasa,
    NASA_COLUMNS,
    "nasa"
)

era5_selected = select_columns(
    era5,
    ERA5_COLUMNS,
    "era5"
)

energy_selected = energy[
    ["timestamp_utc"] + list(ENERGY_COLUMNS)
].rename(columns=ENERGY_COLUMNS)

df = nasa_selected.merge(
    era5_selected,
    on="timestamp_utc",
    validate="one_to_one"
)

df = df.merge(
    energy_selected,
    on="timestamp_utc",
    validate="one_to_one"
)

if len(df) != 175320:
    raise ValueError("Unexpected merged dataset length")

print("\nMerged dataset:", df.shape)

# ============================================================
# TIME FEATURES
# ============================================================

local_time = df[
    "timestamp_utc"
].dt.tz_convert(TIMEZONE)

hour = (
    local_time.dt.hour
    + local_time.dt.minute / 60
)

day_of_year = (
    local_time.dt.dayofyear - 1
    + hour / 24
)

days_in_year = np.where(
    local_time.dt.is_leap_year,
    366,
    365
)

df["hour_sin"] = np.sin(
    2 * np.pi * hour / 24
)

df["hour_cos"] = np.cos(
    2 * np.pi * hour / 24
)

df["annual_sin"] = np.sin(
    2 * np.pi * day_of_year / days_in_year
)

df["annual_cos"] = np.cos(
    2 * np.pi * day_of_year / days_in_year
)

df["month_sin"] = np.sin(
    2 * np.pi * (local_time.dt.month - 1) / 12
)

df["month_cos"] = np.cos(
    2 * np.pi * (local_time.dt.month - 1) / 12
)

# ============================================================
# WIND DIRECTION FEATURES
# ============================================================

direction = np.radians(
    df["nasa_wind_direction_50m"]
)

df["wind_direction_sin"] = np.sin(direction)
df["wind_direction_cos"] = np.cos(direction)

df = df.drop(
    columns=["nasa_wind_direction_50m"]
)

# ============================================================
# PHYSICS-INFORMED FEATURES
# ============================================================

RHO_REF = 1.225

df["nasa_density_ratio"] = (
    df["nasa_air_density_moist"] / RHO_REF
)

df["era5_density_ratio"] = (
    df["era5_air_density_moist"] / RHO_REF
)

df["nasa_density_equivalent_speed"] = (
    df["nasa_wind_speed_100m"]
    * df["nasa_density_ratio"]**(1 / 3)
)

df["era5_density_equivalent_speed"] = (
    df["era5_wind_speed_100m"]
    * df["era5_density_ratio"]**(1 / 3)
)

df["nasa_vertical_wind_difference"] = (
    df["nasa_wind_speed_100m"]
    - df["nasa_wind_speed_10m"]
)

df["era5_vertical_wind_difference"] = (
    df["era5_wind_speed_100m"]
    - df["era5_wind_speed_10m"]
)

# ============================================================
# CROSS-DATASET DIFFERENCES
# ============================================================

for variable in [
    "wind_speed_10m",
    "wind_speed_100m",
    "temperature_c",
    "pressure_pa",
    "air_density_moist",
    "wind_power_density_100m"
]:

    df[f"difference_{variable}"] = (
        df[f"nasa_{variable}"]
        - df[f"era5_{variable}"]
    )

# ============================================================
# LAG FEATURES
# ============================================================

LAG_VARIABLES = [
    "nasa_wind_speed_10m",
    "nasa_wind_speed_50m",
    "nasa_wind_speed_100m",
    "era5_wind_speed_100m",
    "nasa_wind_power_density_100m",
    "era5_wind_power_density_100m",
    "nasa_temperature_c",
    "nasa_pressure_pa",
    "nasa_relative_humidity",
    "nasa_air_density_moist",
    "nasa_solar_irradiance_wm2",
    "era5_boundary_layer_height_m",
    "low_wind_energy_kwh",
    "wind_direction_sin",
    "wind_direction_cos"
]

engineered = {}

for variable in LAG_VARIABLES:

    for lag in LAGS:

        engineered[
            f"{variable}_lag_{lag}h"
        ] = df[variable].shift(lag)

print("Lag features:", len(engineered))

# ============================================================
# ROLLING STATISTICS
# ============================================================

ROLLING_VARIABLES = [
    "nasa_wind_speed_100m",
    "era5_wind_speed_100m",
    "nasa_wind_power_density_100m",
    "nasa_temperature_c",
    "nasa_pressure_pa",
    "nasa_air_density_moist",
    "low_wind_energy_kwh"
]

rolling_count = 0

for variable in ROLLING_VARIABLES:

    for window in WINDOWS:

        # Includes current and previous observations only.

        rolling = df[variable].rolling(
            window=window,
            min_periods=window
        )

        engineered[
            f"{variable}_mean_{window}h"
        ] = rolling.mean()

        engineered[
            f"{variable}_std_{window}h"
        ] = rolling.std()

        engineered[
            f"{variable}_min_{window}h"
        ] = rolling.min()

        engineered[
            f"{variable}_max_{window}h"
        ] = rolling.max()

        rolling_count += 4

print("Rolling features:", rolling_count)

# ============================================================
# ATMOSPHERIC TRENDS
# ============================================================

TREND_VARIABLES = [
    "nasa_wind_speed_100m",
    "era5_wind_speed_100m",
    "nasa_pressure_pa",
    "nasa_temperature_c",
    "nasa_air_density_moist"
]

for variable in TREND_VARIABLES:

    for period in [1, 3, 6, 12, 24]:

        engineered[
            f"{variable}_change_{period}h"
        ] = df[variable].diff(period)

# ============================================================
# WIND VARIABILITY PROXY
# ============================================================

for window in [6, 24, 72]:

    rolling = df[
        "nasa_wind_speed_100m"
    ].rolling(
        window,
        min_periods=window
    )

    mean = rolling.mean()
    std = rolling.std()

    engineered[
        f"wind_variability_ratio_{window}h"
    ] = std / mean.clip(lower=0.1)

# This is hourly wind variability, not measured
# engineering turbulence intensity.

df = pd.concat(
    [
        df,
        pd.DataFrame(engineered, index=df.index)
    ],
    axis=1
)

# ============================================================
# IDENTIFY MODEL INPUT FEATURES
# ============================================================

FEATURES = [
    column for column in df.columns
    if column != "timestamp_utc"
]

print("\nTotal input features:", len(FEATURES))

# ============================================================
# GENERATE FORECAST TARGETS
# ============================================================

TARGET_VARIABLES = {
    "wind_speed": "nasa_wind_speed_100m",
    "power_density": "nasa_wind_power_density_100m",
    "energy": "low_wind_energy_kwh"
}

targets = {}

for horizon in HORIZONS:

    targets[
        f"target_timestamp_{horizon}h"
    ] = df["timestamp_utc"].shift(-horizon)

    for name, column in TARGET_VARIABLES.items():

        targets[
            f"target_{name}_{horizon}h"
        ] = df[column].shift(-horizon)

df = pd.concat(
    [
        df,
        pd.DataFrame(targets, index=df.index)
    ],
    axis=1
)

# ============================================================
# CHRONOLOGICAL SPLITS
# ============================================================

VALIDATION_START = pd.Timestamp(
    "2022-01-01",
    tz="UTC"
)

TEST_START = pd.Timestamp(
    "2024-01-01",
    tz="UTC"
)

df["split"] = np.select(
    [
        df["timestamp_utc"] < VALIDATION_START,
        df["timestamp_utc"] < TEST_START
    ],
    [
        "train",
        "validation"
    ],
    default="test"
)

# ============================================================
# REMOVE INVALID FEATURE ROWS
# ============================================================

df[FEATURES] = df[FEATURES].replace(
    [np.inf, -np.inf],
    np.nan
)

missing_report = pd.DataFrame({
    "feature": FEATURES,
    "missing_values": df[FEATURES].isna().sum().values
})

missing_report.to_csv(
    RESULTS / "temporal_feature_missing_values.csv",
    index=False
)

before = len(df)

df = df.dropna(
    subset=FEATURES
).reset_index(drop=True)

print("\nFeature rows removed:", before - len(df))
print("Remaining observations:", len(df))

# ============================================================
# VALIDATE FORECAST BOUNDARIES
# ============================================================

split_records = []

for horizon in HORIZONS:

    target_time = df[
        f"target_timestamp_{horizon}h"
    ]

    valid_target = target_time.notna()

    same_split = (
        (
            (df["split"] == "train")
            & (target_time < VALIDATION_START)
        )
        |
        (
            (df["split"] == "validation")
            & (target_time >= VALIDATION_START)
            & (target_time < TEST_START)
        )
        |
        (
            (df["split"] == "test")
            & (target_time >= TEST_START)
        )
    )

    valid = valid_target & same_split

    df[f"valid_forecast_{horizon}h"] = valid

    expected_difference = pd.Timedelta(
        hours=horizon
    )

    actual_difference = (
        target_time[valid]
        - df.loc[valid, "timestamp_utc"]
    )

    if not (
        actual_difference == expected_difference
    ).all():
        raise ValueError("Forecast alignment failed")

    for split in [
        "train",
        "validation",
        "test"
    ]:

        mask = (
            (df["split"] == split)
            & valid
        )

        split_records.append({
            "horizon_hours": horizon,
            "split": split,
            "observations": int(mask.sum()),
            "first_origin": str(
                df.loc[mask, "timestamp_utc"].min()
            ),
            "last_origin": str(
                df.loc[mask, "timestamp_utc"].max()
            ),
            "first_target": str(
                target_time[mask].min()
            ),
            "last_target": str(
                target_time[mask].max()
            )
        })

split_summary = pd.DataFrame(split_records)

split_summary.to_csv(
    RESULTS / "temporal_ml_split_summary.csv",
    index=False
)

print("\nFORECAST SPLIT SUMMARY")

print(
    split_summary[[
        "horizon_hours",
        "split",
        "observations"
    ]].to_string(index=False)
)

# ============================================================
# FEATURE STATISTICS
# ============================================================

train = df.loc[
    df["split"] == "train",
    FEATURES
]

feature_statistics = train.describe().T

feature_statistics.to_csv(
    RESULTS / "temporal_training_feature_statistics.csv"
)

# ============================================================
# REDUCE MEMORY USAGE
# ============================================================

numeric_columns = FEATURES + [
    f"target_{name}_{horizon}h"
    for name in TARGET_VARIABLES
    for horizon in HORIZONS
]

df[numeric_columns] = df[
    numeric_columns
].astype("float32")

# ============================================================
# SAVE DATASET
# ============================================================

output_path = (
    OUTPUT / "sailung_temporal_features.parquet"
)

df.to_parquet(
    output_path,
    index=False,
    compression="snappy"
)

feature_config = {
    "features": FEATURES,
    "target_variables": TARGET_VARIABLES,
    "forecast_horizons_hours": HORIZONS,
    "lags_hours": LAGS,
    "rolling_windows_hours": WINDOWS,
    "validation_start": str(VALIDATION_START),
    "test_start": str(TEST_START),
    "timezone": TIMEZONE,
    "data_path": str(output_path),
    "observations": len(df),
    "number_of_features": len(FEATURES),
    "limitations": [
        "NASA and ERA5 are model-derived datasets",
        "Energy targets are hypothetical turbine output",
        "Historical reanalysis availability is assumed",
        "No future weather observations used as inputs",
        "No future numerical weather forecasts included",
        "Hourly variability is not measured turbulence intensity",
        "Long-horizon targets represent statistical outlooks",
        "Scaling must be fitted on training data only"
    ]
}

with open(
    OUTPUT / "temporal_feature_config.json",
    "w"
) as f:

    json.dump(feature_config, f, indent=4)

print("\n" + "=" * 75)
print("TEMPORAL FEATURE ENGINEERING COMPLETED")
print("=" * 75)

print("Dataset shape:", df.shape)
print("Input features:", len(FEATURES))
print("Forecast horizons:", HORIZONS)
print("Target variables:", len(TARGET_VARIABLES))

print(
    "Memory usage (MB):",
    round(
        df.memory_usage(deep=True).sum()
        / 1024**2,
        2
    )
)

print(
    "Saved file size (MB):",
    round(output_path.stat().st_size / 1024**2, 2)
)

print("Dataset:", output_path.resolve())
print("Results:", RESULTS.resolve())
