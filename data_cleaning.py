"""
Data Cleaning and Quality Control

Project: Wind Energy Forecasting and Resource Assessment
Location: Sailung, Dolakha, Nepal
Author: Rabin Prakash Dahal
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd


# ==================================================
# 1. CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
RESULTS_DIR = BASE_DIR / "results"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

with open(BASE_DIR / "config.json") as file:
    config = json.load(file)

START_YEAR = config["data"]["start_year"]
END_YEAR = config["data"]["end_year"]

TIMEZONE = config["location"]["timezone"]

INPUT_FILE = RAW_DIR / (
    f"sailung_hourly_{START_YEAR}_{END_YEAR}.csv"
)

OUTPUT_FILE = (
    PROCESSED_DIR / "sailung_cleaned.csv"
)


# ==================================================
# 2. LOAD RAW DATA
# ==================================================

df = pd.read_csv(
    INPUT_FILE,
    na_values=[-999, -999.0]
)

original_rows = len(df)

print("=" * 65)
print("SAILUNG WIND DATA QUALITY CONTROL")
print("=" * 65)

print(f"Original dataset: {df.shape}")

df["timestamp_utc"] = pd.to_datetime(
    df["timestamp_utc"],
    utc=True,
    errors="raise"
)

df = df.sort_values(
    "timestamp_utc"
).reset_index(drop=True)


# ==================================================
# 3. RENAME VARIABLES
# ==================================================

df = df.rename(columns={

    "WS10M": "wind_speed_10m",

    "WS50M": "wind_speed_50m",

    "WD10M": "wind_direction_10m",

    "WD50M": "wind_direction_50m",

    "T2M": "temperature_c",

    "PS": "pressure_kpa",

    "RH2M": "relative_humidity",

    "QV2M": "specific_humidity_gkg",

    "PRECTOTCORR": "precipitation_mm",

    "ALLSKY_SFC_SW_DWN": "solar_irradiance_wm2"

})

meteorological_columns = [

    "wind_speed_10m",
    "wind_speed_50m",
    "wind_direction_10m",
    "wind_direction_50m",
    "temperature_c",
    "pressure_kpa",
    "relative_humidity",
    "specific_humidity_gkg",
    "precipitation_mm",
    "solar_irradiance_wm2"

]

for column in meteorological_columns:

    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )


# ==================================================
# 4. TIMESTAMP VALIDATION
# ==================================================

duplicate_count = int(
    df["timestamp_utc"].duplicated().sum()
)

if duplicate_count > 0:

    raise ValueError(
        f"Found {duplicate_count} duplicate timestamps."
    )

expected_index = pd.date_range(

    start=f"{START_YEAR}-01-01 00:00",

    end=f"{END_YEAR}-12-31 23:00",

    freq="h",

    tz="UTC"

)

actual_index = pd.DatetimeIndex(
    df["timestamp_utc"]
)

missing_timestamps = expected_index.difference(
    actual_index
)

unexpected_timestamps = actual_index.difference(
    expected_index
)

if (
    len(missing_timestamps) > 0
    or len(unexpected_timestamps) > 0
):

    raise ValueError(
        "Dataset does not match the expected hourly grid."
    )

print(f"Expected records: {len(expected_index):,}")
print(f"Actual records: {len(df):,}")
print(f"Duplicate timestamps: {duplicate_count}")
print(f"Missing timestamps: {len(missing_timestamps)}")


# ==================================================
# 5. PHYSICAL QUALITY CONTROL
# ==================================================

# Broad screening limits, not local climate limits.

physical_limits = {

    "wind_speed_10m": (0, 100),

    "wind_speed_50m": (0, 100),

    "wind_direction_10m": (0, 360),

    "wind_direction_50m": (0, 360),

    "temperature_c": (-90, 60),

    "pressure_kpa": (30, 110),

    "relative_humidity": (0, 100),

    "specific_humidity_gkg": (0, 50),

    "precipitation_mm": (0, 500),

    "solar_irradiance_wm2": (0, 1500)

}

quality_report = []

for column, (lower, upper) in physical_limits.items():

    missing_before = int(
        df[column].isna().sum()
    )

    invalid = (
        (df[column] < lower)
        | (df[column] > upper)
        | np.isinf(df[column])
    )

    invalid_count = int(invalid.sum())

    df.loc[invalid, column] = np.nan

    quality_report.append({

        "variable": column,

        "minimum_allowed": lower,

        "maximum_allowed": upper,

        "original_missing": missing_before,

        "invalid_values": invalid_count,

        "final_missing": int(
            df[column].isna().sum()
        )

    })

quality_df = pd.DataFrame(quality_report)

quality_df.to_csv(

    RESULTS_DIR / "data_quality_report.csv",

    index=False

)

print("\nPHYSICAL QUALITY REPORT")

print(
    quality_df.to_string(index=False)
)

# Do not silently interpolate invalid observations.

df["quality_valid"] = (

    df[meteorological_columns]
    .notna()
    .all(axis=1)

)

invalid_rows = int(
    (~df["quality_valid"]).sum()
)


# ==================================================
# 6. UNIT CONVERSION
# ==================================================

df["temperature_k"] = (

    df["temperature_c"] + 273.15

)

df["pressure_pa"] = (

    df["pressure_kpa"] * 1000

)

df["specific_humidity_kgkg"] = (

    df["specific_humidity_gkg"] / 1000

)


# ==================================================
# 7. LOCAL TIME CONVERSION
# ==================================================

df["timestamp_local"] = (

    df["timestamp_utc"]
    .dt.tz_convert(TIMEZONE)

)

local_time = df["timestamp_local"]

df["year"] = local_time.dt.year
df["month"] = local_time.dt.month
df["day"] = local_time.dt.day
df["hour"] = local_time.dt.hour
df["minute"] = local_time.dt.minute

df["dayofyear"] = local_time.dt.dayofyear

df["dayofweek"] = local_time.dt.dayofweek

df["hour_decimal"] = (

    df["hour"] + df["minute"] / 60

)

df["local_date"] = local_time.dt.date


# ==================================================
# 8. SEASONAL CLASSIFICATION
# ==================================================

season_map = {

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

df["season"] = df["month"].map(
    season_map
)


# ==================================================
# 9. CYCLICAL TIME FEATURES
# ==================================================

hour_angle = (

    2 * np.pi * df["hour_decimal"] / 24

)

df["hour_sin"] = np.sin(hour_angle)
df["hour_cos"] = np.cos(hour_angle)

days_in_year = np.where(

    local_time.dt.is_leap_year,

    366,

    365

)

annual_angle = (

    2 * np.pi
    * (
        df["dayofyear"] - 1
        + df["hour_decimal"] / 24
    )
    / days_in_year

)

df["day_sin"] = np.sin(annual_angle)
df["day_cos"] = np.cos(annual_angle)

month_angle = (

    2 * np.pi * (df["month"] - 1) / 12

)

df["month_sin"] = np.sin(month_angle)
df["month_cos"] = np.cos(month_angle)


# ==================================================
# 10. CIRCULAR WIND DIRECTION FEATURES
# ==================================================

for height in [10, 50]:

    direction_column = (
        f"wind_direction_{height}m"
    )

    speed_column = (
        f"wind_speed_{height}m"
    )

    df[direction_column] = (

        df[direction_column] % 360

    )

    theta = np.deg2rad(
        df[direction_column]
    )

    df[f"direction_sin_{height}m"] = (
        np.sin(theta)
    )

    df[f"direction_cos_{height}m"] = (
        np.cos(theta)
    )

    # Meteorological convention:
    # direction describes where wind comes from.

    df[f"u_wind_{height}m"] = (

        -df[speed_column] * np.sin(theta)

    )

    df[f"v_wind_{height}m"] = (

        -df[speed_column] * np.cos(theta)

    )


# ==================================================
# 11. EXPORT CLEANED DATA
# ==================================================

df.to_csv(
    OUTPUT_FILE,
    index=False
)

metadata = {

    "location": config["location"],

    "source": "NASA POWER hourly data",

    "original_records": original_rows,

    "processed_records": len(df),

    "columns": len(df.columns),

    "duplicate_timestamps": duplicate_count,

    "missing_timestamps": len(missing_timestamps),

    "invalid_rows": invalid_rows,

    "valid_rows": int(
        df["quality_valid"].sum()
    ),

    "timezone": TIMEZONE,

    "first_timestamp_utc": str(
        df["timestamp_utc"].min()
    ),

    "last_timestamp_utc": str(
        df["timestamp_utc"].max()
    ),

    "first_timestamp_local": str(
        df["timestamp_local"].min()
    ),

    "last_timestamp_local": str(
        df["timestamp_local"].max()
    ),

    "missing_value_policy": (
        "Preserve missing observations; "
        "no automatic interpolation"
    )

}

with open(

    RESULTS_DIR / "cleaning_metadata.json",

    "w"

) as file:

    json.dump(metadata, file, indent=4)

print("\n" + "=" * 65)
print("DATA CLEANING COMPLETED")
print("=" * 65)

print(f"Final dataset shape: {df.shape}")
print(f"Valid rows: {df['quality_valid'].sum():,}")
print(f"Invalid rows: {invalid_rows:,}")

print(f"\nOutput file: {OUTPUT_FILE}")

print("\nLOCAL TIME EXAMPLE")

print(

    df[
        [
            "timestamp_utc",
            "timestamp_local",
            "hour_decimal",
            "season"
        ]
    ].head().to_string(index=False)

)

print("\nFIRST FIVE WIND VECTOR RECORDS")

print(

    df[
        [
            "wind_speed_50m",
            "wind_direction_50m",
            "u_wind_50m",
            "v_wind_50m"
        ]
    ].head().round(4).to_string(index=False)

)
