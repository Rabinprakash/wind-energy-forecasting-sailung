import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

START = time.perf_counter()

DATA = Path("data/processed")
RESULTS = Path("results")
OUTPUT = Path("dashboard_data")

OUTPUT.mkdir(exist_ok=True)

TIMEZONE = "Asia/Kathmandu"

print("=" * 75)
print("DASHBOARD DATA OPTIMIZATION")
print("=" * 75)


# ============================================================
# SAVE OPTIMIZED PARQUET FILES
# ============================================================

def save_parquet(df, filename):

    df = df.copy()

    for column in df.select_dtypes(
        include=["float64"]
    ).columns:

        df[column] = df[column].astype("float32")

    for column in df.select_dtypes(
        include=["object"]
    ).columns:

        if df[column].nunique() < 100:

            df[column] = df[column].astype("category")

    path = OUTPUT / filename

    df.to_parquet(
        path,
        index=False,
        compression="zstd"
    )

    size = path.stat().st_size / 1024**2

    print(
        f"[OK] {filename}: "
        f"{df.shape} | {size:.2f} MB"
    )


# ============================================================
# 1. GEOGRAPHIC WIND RESOURCE AND TERRAIN
# ============================================================

print("\n1. GEOGRAPHIC AND TERRAIN DATA")

spatial = pd.read_parquet(
    DATA / "dem/sailung_wind_terrain.parquet"
)

save_parquet(
    spatial,
    "spatial_resources.parquet"
)

del spatial


# ============================================================
# 2. HISTORICAL METEOROLOGY
# ============================================================

print("\n2. HISTORICAL METEOROLOGY")

historical_columns = [
    "timestamp_utc",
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
    "era5_wind_power_density_100m",
    "era5_boundary_layer_height_m",
    "era5_wind_gust_10m",
    "conventional_power_kw",
    "low_wind_power_kw",
    "low_wind_energy_kwh",
    "wind_direction_sin",
    "wind_direction_cos"
]

historical = pd.read_parquet(
    DATA / "ml/sailung_temporal_features.parquet"
)

if "timestamp_utc" not in historical.columns:

    if isinstance(historical.index, pd.DatetimeIndex):

        historical = historical.reset_index()

        historical = historical.rename(
            columns={
                historical.columns[0]: "timestamp_utc"
            }
        )

    elif "timestamp" in historical.columns:

        historical = historical.rename(
            columns={"timestamp": "timestamp_utc"}
        )

available_columns = [
    column for column in historical_columns
    if column in historical.columns
]

missing_columns = sorted(
    set(historical_columns)
    - set(available_columns)
)

if missing_columns:

    print(
        "[WARNING] Missing optional columns:",
        missing_columns
    )

historical = historical[
    available_columns
].copy()

if "timestamp_utc" not in historical.columns:

    raise ValueError("Missing historical timestamp")

historical["timestamp_utc"] = pd.to_datetime(
    historical["timestamp_utc"],
    utc=True
)

historical = historical.sort_values(
    "timestamp_utc"
)

# Reconstruct meteorological wind direction.

if {
    "wind_direction_sin",
    "wind_direction_cos"
}.issubset(historical.columns):

    historical["wind_direction_deg"] = (
        np.degrees(
            np.arctan2(
                historical["wind_direction_sin"],
                historical["wind_direction_cos"]
            )
        ) + 360
    ) % 360

save_parquet(
    historical,
    "historical_hourly.parquet"
)


# ============================================================
# 3. DAILY, MONTHLY AND ANNUAL DATA
# ============================================================

print("\n3. AGGREGATED HISTORICAL DATA")

historical = historical.set_index(
    "timestamp_utc"
)

# Wind direction is circular, so do not average degrees.

aggregation = {
    column: "mean"
    for column in historical.select_dtypes(
        include="number"
    ).columns
    if column != "wind_direction_deg"
}

for column in [
    "low_wind_energy_kwh",
    "nasa_precipitation_mm"
]:

    if column in aggregation:

        aggregation[column] = "sum"

for frequency, label in [
    ("D", "daily"),
    ("MS", "monthly"),
    ("YS", "annual")
]:

    aggregated = historical.resample(
        frequency
    ).agg(aggregation)

    aggregated["observed_hours"] = (
        historical.resample(frequency).size()
    )

    aggregated = aggregated.reset_index()

    save_parquet(
        aggregated,
        f"historical_{label}.parquet"
    )

del historical


# ============================================================
# 4. HISTORICAL FORECAST EXPLORER
# ============================================================

print("\n4. FORECAST EXPLORER DATA")

forecasts = pd.read_parquet(
    RESULTS / "final_aligned_predictions.parquet"
)

forecasts = forecasts[
    forecasts["split"].eq("test")
].copy()

forecast_columns = [
    "forecast_origin",
    "target_timestamp",
    "target",
    "horizon_hours",
    "actual",
    "Selected_Baseline",
    "Random_Forest",
    "XGBoost",
    "LSTM",
    "GRU"
]

forecasts = forecasts[
    forecast_columns
].copy()

forecasts["horizon_hours"] = (
    forecasts["horizon_hours"].astype("int16")
)

forecasts = forecasts.sort_values([
    "target",
    "horizon_hours",
    "target_timestamp"
])

save_parquet(
    forecasts,
    "historical_forecasts.parquet"
)

del forecasts


# ============================================================
# 5. PREDICTION INTERVALS
# ============================================================

print("\n5. FORECAST UNCERTAINTY DATA")

uncertainty = pd.read_parquet(
    RESULTS / "uncertainty_predictions.parquet"
)

# Retain the two most useful interval levels.
# All coverage levels remain available in summary tables.

uncertainty = uncertainty[
    np.isclose(uncertainty["level"], 0.90)
    | np.isclose(uncertainty["level"], 0.95)
].copy()

uncertainty = uncertainty[[
    "target_timestamp",
    "target",
    "horizon_hours",
    "selected_model",
    "actual",
    "prediction",
    "lower",
    "upper",
    "level",
    "method"
]]

uncertainty["horizon_hours"] = (
    uncertainty["horizon_hours"].astype("int16")
)

save_parquet(
    uncertainty,
    "forecast_intervals.parquet"
)

del uncertainty


# ============================================================
# 6. CUMULATIVE ENERGY WINDOWS
# ============================================================

print("\n6. CUMULATIVE ENERGY DATA")

cumulative = pd.read_parquet(
    RESULTS / "cumulative_energy_windows.parquet"
)

save_parquet(
    cumulative,
    "cumulative_energy_windows.parquet"
)

del cumulative


# ============================================================
# 7. SCIENTIFIC SUMMARY TABLES
# ============================================================

print("\n7. SCIENTIFIC SUMMARY TABLES")

summary_dir = OUTPUT / "summaries"

summary_dir.mkdir(exist_ok=True)

copied_tables = 0

for path in sorted(RESULTS.glob("*.csv")):

    # Exclude large intermediate CSV files.

    if path.stat().st_size > 5 * 1024**2:

        print(f"[SKIPPED LARGE CSV] {path.name}")
        continue

    shutil.copy2(
        path,
        summary_dir / path.name
    )

    copied_tables += 1

print("Summary CSV files copied:", copied_tables)


# ============================================================
# 8. SCIENTIFIC METADATA
# ============================================================

print("\n8. SCIENTIFIC METADATA")

metadata_dir = OUTPUT / "metadata"

metadata_dir.mkdir(exist_ok=True)

copied_metadata = 0

for path in sorted(RESULTS.glob("*.json")):

    shutil.copy2(
        path,
        metadata_dir / path.name
    )

    copied_metadata += 1

print("Metadata files copied:", copied_metadata)


# ============================================================
# 9. DASHBOARD PROJECT INFORMATION
# ============================================================

project = {
    "title": (
        "Physics-Informed Wind Energy Resource "
        "Assessment and Machine Learning Forecasting "
        "in Complex Mountainous Terrain"
    ),

    "subtitle": "A Case Study of Sailung, Nepal",

    "author": "Rabin Prakash Dahal",

    "location": {
        "name": "Sailung, Nepal",
        "summit_reference_latitude": 27.5616,
        "summit_reference_longitude": 85.9743,
        "nasa_latitude": 27.58296,
        "nasa_longitude": 86.06058,
        "era5_latitude": 27.50,
        "era5_longitude": 86.00
    },

    "historical_period": "2006-2025",

    "training_period": "2006-2021",

    "validation_period": "2022-2023",

    "test_period": "2024-2025",

    "timezone": TIMEZONE,

    "forecast_horizons_hours": [
        1, 6, 24, 168, 720
    ],

    "forecasting_models": [
        "Persistence",
        "Climatology",
        "Random Forest",
        "XGBoost",
        "LSTM",
        "GRU"
    ],

    "data_sources": [
        "NASA POWER",
        "ERA5 Reanalysis",
        "Global Wind Atlas",
        "Copernicus DEM GLO-30"
    ],

    "dashboard_type": (
        "Historical research and forecast evaluation"
    ),

    "live_forecasting": False,

    "measured_turbine_generation": False,

    "limitations": [
        "Meteorological data are model-derived",
        "Turbine energy production is hypothetical",
        "Complex terrain is imperfectly resolved",
        "Summit reference coordinates are provisional",
        "Long-range forecasts are climatological outlooks",
        "Prediction intervals are empirically calibrated",
        "Historical feature dataset excludes initial lag hours",
        "Aggregated forecasts are not single-origin trajectories"
    ]
}

with open(
    OUTPUT / "project_information.json",
    "w"
) as f:

    json.dump(project, f, indent=4)


# ============================================================
# 10. DEPLOYMENT FILE MANIFEST
# ============================================================

manifest_records = []

for path in sorted(OUTPUT.rglob("*")):

    if not path.is_file():

        continue

    if path.name == "deployment_manifest.csv":

        continue

    manifest_records.append({
        "file": str(path.relative_to(OUTPUT)),
        "size_bytes": path.stat().st_size,
        "size_mb": (
            path.stat().st_size / 1024**2
        )
    })

manifest = pd.DataFrame(
    manifest_records
)

manifest.to_csv(
    OUTPUT / "deployment_manifest.csv",
    index=False
)

total_size = manifest["size_mb"].sum()

print("\n" + "=" * 75)
print("DASHBOARD DEPLOYMENT SUMMARY")
print("=" * 75)

print(
    manifest.sort_values(
        "size_mb",
        ascending=False
    ).head(15).round(3).to_string(index=False)
)

print("\nTotal deployment files:", len(manifest))

print(
    "Total deployment size:",
    round(total_size, 2),
    "MB"
)

print(
    "Files exceeding 100 MB:",
    int((manifest["size_mb"] >= 100).sum())
)

print(
    "Runtime (seconds):",
    round(time.perf_counter() - START, 2)
)

print("=" * 75)
print("DASHBOARD DATA PREPARATION COMPLETED")
print("=" * 75)
