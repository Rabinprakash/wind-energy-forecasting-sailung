"""
ERA5 Atmospheric Physics and Wind Resource Analysis

Project: Wind Energy Forecasting and Resource Assessment
Location: Sailung, Dolakha, Nepal
Author: Rabin Prakash Dahal
Period: 2006-2025
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt


# ==================================================
# 1. CONFIGURATION
# ==================================================

BASE = Path(__file__).resolve().parent

RAW = BASE / "data" / "raw" / "era5"
PROCESSED = BASE / "data" / "processed"
RESULTS = BASE / "results"
FIGURES = BASE / "figures"

for folder in [PROCESSED, RESULTS, FIGURES]:
    folder.mkdir(parents=True, exist_ok=True)

START_YEAR = 2006
END_YEAR = 2025

SUMMIT_LAT = 27.5616
SUMMIT_LON = 85.9743

RD = 287.05
RV = 461.5
RHO_REF = 1.225
EPSILON = RD / RV

HOURS_PER_YEAR = 8766

MIN_SHEAR_SPEED = 0.5

TIMEZONE = "Asia/Kathmandu"

TURBINES = {
    "conventional_1mw": {
        "rated_power": 1000,
        "cut_in": 3.0,
        "rated_speed": 12.0,
        "cut_out": 25.0
    },
    "low_wind_1mw": {
        "rated_power": 1000,
        "cut_in": 2.0,
        "rated_speed": 8.0,
        "cut_out": 25.0
    }
}

AVAILABILITY = 0.97
ELECTRICAL_EFFICIENCY = 0.95

plt.rcParams.update({
    "figure.figsize": (10, 6),
    "font.size": 11,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.dpi": 120
})


# ==================================================
# 2. LOAD ERA5 DATA
# ==================================================

print("=" * 70)
print("ERA5 ATMOSPHERIC PHYSICS ANALYSIS")
print("=" * 70)

datasets = []

for year in range(START_YEAR, END_YEAR + 1):

    path = RAW / f"era5_sailung_{year}.nc"

    if not path.exists():
        raise FileNotFoundError(path)

    with xr.open_dataset(path, engine="netcdf4") as ds:
        datasets.append(ds.load())

    print(f"Loaded {year}")

era5 = xr.concat(
    datasets,
    dim="valid_time",
    join="exact"
).sortby("valid_time")

print("\nDATASET DIMENSIONS")
print(dict(era5.sizes))

df = era5.to_dataframe().reset_index()

era5.close()

df = df.rename(columns={
    "valid_time": "timestamp_utc",
    "latitude": "latitude",
    "longitude": "longitude"
})

df["timestamp_utc"] = pd.to_datetime(
    df["timestamp_utc"],
    utc=True
)

df = df.sort_values([
    "latitude",
    "longitude",
    "timestamp_utc"
]).reset_index(drop=True)

if df.duplicated([
    "timestamp_utc",
    "latitude",
    "longitude"
]).any():
    raise ValueError("Duplicate spatial timestamps.")

print(f"\nDataFrame shape: {df.shape}")


# ==================================================
# 3. IDENTIFY GRID POINTS
# ==================================================

latitudes = sorted(df["latitude"].unique())
longitudes = sorted(df["longitude"].unique())

grid_map = {}

for lat in latitudes:
    for lon in longitudes:

        grid_id = f"G{len(grid_map) + 1}"

        grid_map[(lat, lon)] = grid_id

df["grid_id"] = [
    grid_map[(lat, lon)]
    for lat, lon in zip(
        df["latitude"],
        df["longitude"]
    )
]

grid_table = df[
    ["grid_id", "latitude", "longitude"]
].drop_duplicates().copy()

# Haversine distance to proposed summit
lat1 = np.radians(SUMMIT_LAT)
lon1 = np.radians(SUMMIT_LON)

lat2 = np.radians(grid_table["latitude"])
lon2 = np.radians(grid_table["longitude"])

a = (
    np.sin((lat2 - lat1) / 2)**2
    + np.cos(lat1)
    * np.cos(lat2)
    * np.sin((lon2 - lon1) / 2)**2
)

grid_table["distance_to_summit_km"] = (
    6371 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
)

nearest_grid = grid_table.loc[
    grid_table["distance_to_summit_km"].idxmin(),
    "grid_id"
]

print("\nERA5 GRID POINTS")
print(grid_table.to_string(index=False))

print(f"\nNearest grid: {nearest_grid}")

grid_table.to_csv(
    RESULTS / "era5_grid_coordinates.csv",
    index=False
)


# ==================================================
# 4. TEMPORAL VALIDATION
# ==================================================

expected = pd.date_range(
    start=f"{START_YEAR}-01-01 00:00",
    end=f"{END_YEAR}-12-31 23:00",
    freq="h",
    tz="UTC"
)

for grid_id, group in df.groupby("grid_id"):

    actual = pd.DatetimeIndex(
        group["timestamp_utc"]
    )

    if not actual.equals(expected):
        raise ValueError(
            f"Incomplete timestamps: {grid_id}"
        )

print("\nTemporal validation: PASSED")

df["timestamp_local"] = (
    df["timestamp_utc"].dt.tz_convert(TIMEZONE)
)

df["year_utc"] = df["timestamp_utc"].dt.year
df["month"] = df["timestamp_local"].dt.month
df["hour"] = df["timestamp_local"].dt.hour
df["minute"] = df["timestamp_local"].dt.minute

df["hour_decimal"] = (
    df["hour"] + df["minute"] / 60
)

df["dayofyear"] = (
    df["timestamp_local"].dt.dayofyear
)

df["hour_sin"] = np.sin(
    2 * np.pi * df["hour_decimal"] / 24
)

df["hour_cos"] = np.cos(
    2 * np.pi * df["hour_decimal"] / 24
)

df["month_sin"] = np.sin(
    2 * np.pi * (df["month"] - 1) / 12
)

df["month_cos"] = np.cos(
    2 * np.pi * (df["month"] - 1) / 12
)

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

df["season"] = df["month"].map(season_map)


# ==================================================
# 5. WIND VELOCITY AND DIRECTION
# ==================================================

for height in [10, 100]:

    u = df[f"u{height}"].astype(float)
    v = df[f"v{height}"].astype(float)

    speed = np.hypot(u, v)

    direction = (
        270 - np.degrees(np.arctan2(v, u))
    ) % 360

    direction = direction.where(speed > 0)

    df[f"wind_speed_{height}m"] = speed
    df[f"wind_direction_{height}m"] = direction

    df[f"direction_sin_{height}m"] = np.sin(
        np.radians(direction)
    )

    df[f"direction_cos_{height}m"] = np.cos(
        np.radians(direction)
    )


# ==================================================
# 6. WIND SHEAR
# ==================================================

v10 = df["wind_speed_10m"]
v100 = df["wind_speed_100m"]

valid_shear = (
    (v10 >= MIN_SHEAR_SPEED)
    & (v100 >= MIN_SHEAR_SPEED)
)

df["wind_shear_alpha"] = np.nan

df.loc[valid_shear, "wind_shear_alpha"] = (
    np.log(
        v100[valid_shear] / v10[valid_shear]
    ) / np.log(100 / 10)
)

# Preserve raw shear for scientific analysis.
# Bounded shear is used only for extrapolation.

df["wind_shear_bounded"] = (
    df["wind_shear_alpha"]
    .clip(-0.3, 0.6)
    .fillna(0.14)
)

df["shear_fallback_used"] = ~valid_shear

df["shear_clipped"] = (
    (df["wind_shear_alpha"] < -0.3)
    | (df["wind_shear_alpha"] > 0.6)
)

for height in [50, 80, 120, 150]:

    df[f"wind_speed_{height}m"] = (
        v100
        * (height / 100)
        ** df["wind_shear_bounded"]
    )


# ==================================================
# 7. ATMOSPHERIC THERMODYNAMICS
# ==================================================

df["temperature_k"] = df["t2m"].astype(float)

df["temperature_c"] = (
    df["temperature_k"] - 273.15
)

df["dewpoint_c"] = (
    df["d2m"].astype(float) - 273.15
)

df["pressure_pa"] = df["sp"].astype(float)

df["pressure_kpa"] = (
    df["pressure_pa"] / 1000
)

df["msl_pressure_hpa"] = df["msl"] / 100


def saturation_vapor_pressure(temp_c):

    return 611.2 * np.exp(
        17.67 * temp_c / (temp_c + 243.5)
    )


e = saturation_vapor_pressure(
    df["dewpoint_c"]
)

es = saturation_vapor_pressure(
    df["temperature_c"]
)

p = df["pressure_pa"]
T = df["temperature_k"]

if ((T <= 0) | (p <= 0) | (e >= p)).any():
    raise ValueError("Invalid atmospheric state.")

df["vapor_pressure_pa"] = e

df["relative_humidity_raw"] = (
    100 * e / es
)

df["relative_humidity"] = (
    df["relative_humidity_raw"].clip(0, 100)
)

df["specific_humidity_kgkg"] = (
    EPSILON * e
    / (p - (1 - EPSILON) * e)
)

df["specific_humidity_gkg"] = (
    df["specific_humidity_kgkg"] * 1000
)

df["air_density_dry"] = p / (RD * T)

df["air_density_moist"] = (
    (p - e) / (RD * T)
    + e / (RV * T)
)

df["air_density_ratio"] = (
    df["air_density_moist"] / RHO_REF
)

df["density_reduction_percent"] = (
    100 * (1 - df["air_density_ratio"])
)


# ==================================================
# 8. WIND POWER DENSITY
# ==================================================

rho = df["air_density_moist"]

for height in [10, 50, 80, 100, 120, 150]:

    speed = df[f"wind_speed_{height}m"]

    df[f"wind_power_density_{height}m"] = (
        0.5 * rho * speed**3
    )

    df[f"density_equivalent_speed_{height}m"] = (
        speed * (rho / RHO_REF)**(1 / 3)
    )


# ==================================================
# 9. GUST AND ATMOSPHERIC INDICATORS
# ==================================================

df["wind_gust_10m"] = df["fg10"]

df["gust_factor_10m"] = (
    df["fg10"] / v10.where(v10 >= 0.5)
)

df["boundary_layer_height_m"] = df["blh"]

df["cloud_cover_fraction"] = df["tcc"]

# Retain original accumulated variables.
# The conversions below assume one-hour
# accumulation intervals for this ERA5 product.

df["solar_irradiance_wm2"] = (
    df["ssrd"] / 3600
)

df["direct_solar_irradiance_wm2"] = (
    df["fdir"] / 3600
)

df["latent_heat_flux_wm2"] = (
    df["slhf"] / 3600
)

df["sensible_heat_flux_wm2"] = (
    df["sshf"] / 3600
)

df["precipitation_mm"] = df["tp"] * 1000


# ==================================================
# 10. WIND TURBINE POWER MODEL
# ==================================================

def turbine_power(speed, density, turbine):

    rated = turbine["rated_power"]
    ci = turbine["cut_in"]
    vr = turbine["rated_speed"]
    co = turbine["cut_out"]

    equivalent_speed = (
        speed * (density / RHO_REF)**(1 / 3)
    )

    fraction = (
        (equivalent_speed**3 - ci**3)
        / (vr**3 - ci**3)
    )

    gross_power = rated * np.clip(
        fraction, 0, 1
    )

    gross_power = np.where(
        (speed < ci) | (speed >= co),
        0,
        gross_power
    )

    net_power = (
        gross_power
        * AVAILABILITY
        * ELECTRICAL_EFFICIENCY
    )

    return net_power


for turbine_id, turbine in TURBINES.items():

    power = turbine_power(
        df["wind_speed_100m"].values,
        rho.values,
        turbine
    )

    df[f"{turbine_id}_power_kw"] = power

    # One-hour interval:
    df[f"{turbine_id}_energy_kwh"] = power


# ==================================================
# 11. GRID RESOURCE SUMMARY
# ==================================================

def resource_summary(group):

    speed = group["wind_speed_100m"]
    density = group["air_density_moist"]

    wpd = group["wind_power_density_100m"]

    shear = group["wind_shear_alpha"]

    result = {
        "hours": len(group),
        "mean_wind_10m_ms":
            group["wind_speed_10m"].mean(),
        "mean_wind_100m_ms": speed.mean(),
        "median_wind_100m_ms": speed.median(),
        "std_wind_100m_ms": speed.std(),
        "p95_wind_100m_ms": speed.quantile(0.95),
        "p99_wind_100m_ms": speed.quantile(0.99),
        "maximum_wind_100m_ms": speed.max(),
        "mean_air_density_kgm3": density.mean(),
        "mean_shear_alpha": shear.mean(),
        "mean_wpd_100m_wm2": wpd.mean(),
        "above_3ms_percent":
            100 * (speed >= 3).mean(),
        "above_5ms_percent":
            100 * (speed >= 5).mean(),
        "maximum_gust_10m_ms":
            group["wind_gust_10m"].max(),
        "resource_energy_kwh_m2_year":
            wpd.mean() * HOURS_PER_YEAR / 1000
    }

    for turbine_id, turbine in TURBINES.items():

        power = group[f"{turbine_id}_power_kw"]

        result[f"{turbine_id}_aep_mwh"] = (
            power.mean() * HOURS_PER_YEAR / 1000
        )

        result[f"{turbine_id}_cf_percent"] = (
            100 * power.mean()
            / turbine["rated_power"]
        )

        result[f"{turbine_id}_generating_percent"] = (
            100 * (power > 0).mean()
        )

    return result


grid_results = []

for grid_id, group in df.groupby("grid_id"):

    summary = resource_summary(group)

    summary["grid_id"] = grid_id

    summary["latitude"] = (
        group["latitude"].iloc[0]
    )

    summary["longitude"] = (
        group["longitude"].iloc[0]
    )

    grid_results.append(summary)

grid_summary = pd.DataFrame(grid_results)

grid_summary.to_csv(
    RESULTS / "era5_grid_resource_summary.csv",
    index=False
)

display_columns = [
    "grid_id",
    "latitude",
    "longitude",
    "mean_wind_100m_ms",
    "mean_air_density_kgm3",
    "mean_wpd_100m_wm2",
    "conventional_1mw_aep_mwh",
    "low_wind_1mw_aep_mwh",
    "low_wind_1mw_cf_percent"
]

print("\nGRID RESOURCE SUMMARY")

print(
    grid_summary[display_columns]
    .round(4)
    .to_string(index=False)
)


# ==================================================
# 12. NEAREST GRID DATASET
# ==================================================

site = df[
    df["grid_id"] == nearest_grid
].copy()

site = site.sort_values(
    "timestamp_utc"
).reset_index(drop=True)

print("\n" + "=" * 70)
print("SAILUNG NEAREST GRID RESULTS")
print("=" * 70)

site_summary = resource_summary(site)

for name, value in site_summary.items():

    print(f"{name:42s}: {value:.4f}")


# ==================================================
# 13. MONTHLY AND SEASONAL ANALYSIS
# ==================================================

monthly = site.groupby("month").agg(
    mean_wind_10m_ms=("wind_speed_10m", "mean"),
    mean_wind_100m_ms=("wind_speed_100m", "mean"),
    mean_air_density=("air_density_moist", "mean"),
    mean_wpd_wm2=("wind_power_density_100m", "mean"),
    conventional_power_kw=(
        "conventional_1mw_power_kw", "mean"
    ),
    low_wind_power_kw=(
        "low_wind_1mw_power_kw", "mean"
    )
).reset_index()

monthly["low_wind_cf_percent"] = (
    monthly["low_wind_power_kw"] / 1000 * 100
)

monthly.to_csv(
    RESULTS / "era5_monthly_resource.csv",
    index=False
)

seasonal = site.groupby("season").agg(
    mean_wind_100m_ms=("wind_speed_100m", "mean"),
    mean_wpd_wm2=("wind_power_density_100m", "mean"),
    mean_air_density=("air_density_moist", "mean"),
    low_wind_power_kw=(
        "low_wind_1mw_power_kw", "mean"
    )
).reindex([
    "Winter",
    "Pre-monsoon",
    "Monsoon",
    "Post-monsoon"
]).reset_index()

seasonal.to_csv(
    RESULTS / "era5_seasonal_resource.csv",
    index=False
)

print("\nMONTHLY WIND RESOURCE")
print(monthly.round(3).to_string(index=False))

print("\nSEASONAL WIND RESOURCE")
print(seasonal.round(3).to_string(index=False))


# ==================================================
# 14. ANNUAL ENERGY PRODUCTION
# ==================================================

annual = site.groupby("year_utc").agg(
    hours=("wind_speed_100m", "size"),
    mean_wind_100m_ms=("wind_speed_100m", "mean"),
    mean_air_density=("air_density_moist", "mean"),
    mean_wpd_wm2=("wind_power_density_100m", "mean"),
    conventional_energy_kwh=(
        "conventional_1mw_energy_kwh", "sum"
    ),
    low_wind_energy_kwh=(
        "low_wind_1mw_energy_kwh", "sum"
    )
).reset_index()

annual["conventional_energy_mwh"] = (
    annual["conventional_energy_kwh"] / 1000
)

annual["low_wind_energy_mwh"] = (
    annual["low_wind_energy_kwh"] / 1000
)

annual["low_wind_cf_percent"] = (
    100 * annual["low_wind_energy_kwh"]
    / (1000 * annual["hours"])
)

annual.to_csv(
    RESULTS / "era5_annual_resource.csv",
    index=False
)

print("\nANNUAL RESOURCE SUMMARY")

print(
    annual[[
        "year_utc",
        "mean_wind_100m_ms",
        "mean_wpd_wm2",
        "conventional_energy_mwh",
        "low_wind_energy_mwh",
        "low_wind_cf_percent"
    ]].round(3).to_string(index=False)
)


# ==================================================
# 15. HUB HEIGHT SENSITIVITY
# ==================================================

height_results = []

for height in [10, 50, 80, 100, 120, 150]:

    speed = site[f"wind_speed_{height}m"]

    power_density = site[
        f"wind_power_density_{height}m"
    ]

    height_results.append({
        "height_m": height,
        "source": (
            "ERA5 direct"
            if height in [10, 100]
            else "Power-law estimate"
        ),
        "mean_wind_speed_ms": speed.mean(),
        "mean_wpd_wm2": power_density.mean(),
        "p95_wind_speed_ms": speed.quantile(0.95),
        "above_3ms_percent":
            100 * (speed >= 3).mean()
    })

height_summary = pd.DataFrame(height_results)

height_summary.to_csv(
    RESULTS / "era5_hub_height_summary.csv",
    index=False
)

print("\nHUB HEIGHT SUMMARY")

print(
    height_summary.round(3).to_string(index=False)
)


# ==================================================
# 16. SAVE PROCESSED DATA
# ==================================================

regional_path = (
    PROCESSED / "era5_sailung_regional.parquet"
)

site_path = (
    PROCESSED / "era5_sailung_processed.csv"
)

df.to_parquet(
    regional_path,
    index=False
)

site.to_csv(
    site_path,
    index=False
)

metadata = {
    "source": "ERA5 hourly time-series",
    "start_year": START_YEAR,
    "end_year": END_YEAR,
    "summit_coordinates_provisional": [
        SUMMIT_LAT,
        SUMMIT_LON
    ],
    "nearest_grid": nearest_grid,
    "regional_records": len(df),
    "site_records": len(site),
    "reference_air_density": RHO_REF,
    "turbines": TURBINES,
    "availability": AVAILABILITY,
    "electrical_efficiency": ELECTRICAL_EFFICIENCY,
    "limitations": [
        "ERA5 is modelled reanalysis, not local measurements.",
        "Coarse grid cannot resolve individual mountain ridges.",
        "Air density uses near-surface thermodynamic variables.",
        "Only 10m and 100m wind components are directly available.",
        "Other heights use bounded power-law estimates.",
        "Turbines are hypothetical reference configurations.",
        "Hourly accumulation interval requires metadata confirmation.",
        "No wake, icing or grid curtailment modelling."
    ]
}

with open(
    RESULTS / "era5_processing_metadata.json",
    "w"
) as file:

    json.dump(metadata, file, indent=4)


# ==================================================
# 17. FIGURES
# ==================================================

def save_figure(filename):

    plt.tight_layout()

    plt.savefig(
        FIGURES / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# Figure 1: Regional wind speed

plt.figure()

plt.bar(
    grid_summary["grid_id"],
    grid_summary["mean_wind_100m_ms"]
)

plt.xlabel("ERA5 grid point")
plt.ylabel("Mean wind speed (m/s)")
plt.title("Regional 100 m Wind Resource")

save_figure("era5_regional_wind_speed.png")


# Figure 2: Regional power density

plt.figure()

plt.bar(
    grid_summary["grid_id"],
    grid_summary["mean_wpd_100m_wm2"]
)

plt.xlabel("ERA5 grid point")
plt.ylabel("Wind power density (W/m²)")
plt.title("Regional Wind Power Density")

save_figure("era5_regional_power_density.png")


# Figure 3: Wind speed distribution

plt.figure()

plt.hist(
    site["wind_speed_10m"],
    bins=70,
    density=True,
    alpha=0.55,
    label="10 m"
)

plt.hist(
    site["wind_speed_100m"],
    bins=70,
    density=True,
    alpha=0.55,
    label="100 m"
)

plt.xlabel("Wind speed (m/s)")
plt.ylabel("Probability density")
plt.title("ERA5 Wind Speed Distribution")
plt.legend()

save_figure("era5_wind_speed_distribution.png")


# Figure 4: Monthly wind speed

plt.figure()

plt.plot(
    monthly["month"],
    monthly["mean_wind_10m_ms"],
    marker="o",
    label="10 m"
)

plt.plot(
    monthly["month"],
    monthly["mean_wind_100m_ms"],
    marker="s",
    label="100 m"
)

plt.xticks(range(1, 13))
plt.xlabel("Month")
plt.ylabel("Mean wind speed (m/s)")
plt.title("Monthly Wind Resource")
plt.legend()

save_figure("era5_monthly_wind_speed.png")


# Figure 5: Annual wind speed

plt.figure()

plt.plot(
    annual["year_utc"],
    annual["mean_wind_100m_ms"],
    marker="o"
)

plt.xlabel("Year")
plt.ylabel("Mean wind speed (m/s)")
plt.title("Annual ERA5 Wind Speed")

save_figure("era5_annual_wind_speed.png")


# Figure 6: Annual electricity production

plt.figure()

plt.plot(
    annual["year_utc"],
    annual["conventional_energy_mwh"],
    marker="o",
    label="Conventional 1 MW"
)

plt.plot(
    annual["year_utc"],
    annual["low_wind_energy_mwh"],
    marker="s",
    label="Low-wind 1 MW"
)

plt.xlabel("Year")
plt.ylabel("Electricity production (MWh)")
plt.title("ERA5 Annual Wind Energy Production")
plt.legend()

save_figure("era5_annual_turbine_energy.png")


# Figure 7: Air density distribution

plt.figure()

plt.hist(
    site["air_density_moist"],
    bins=60,
    density=True
)

plt.axvline(
    site["air_density_moist"].mean(),
    linestyle="--",
    label="ERA5 mean"
)

plt.axvline(
    RHO_REF,
    linestyle=":",
    label="Standard reference density"
)

plt.xlabel("Air density (kg/m³)")
plt.ylabel("Probability density")
plt.title("ERA5 Atmospheric Density")
plt.legend()

save_figure("era5_air_density_distribution.png")


# Figure 8: Wind shear distribution

plt.figure()

plt.hist(
    site["wind_shear_alpha"].dropna(),
    bins=100,
    density=True
)

plt.axvline(
    0.14,
    linestyle="--",
    label="Reference alpha = 0.14"
)

plt.xlabel("Wind shear exponent")
plt.ylabel("Probability density")
plt.title("ERA5 Vertical Wind Shear")
plt.legend()

save_figure("era5_wind_shear_distribution.png")


# Figure 9: Hub height profile

plt.figure()

plt.plot(
    height_summary["mean_wind_speed_ms"],
    height_summary["height_m"],
    marker="o"
)

plt.xlabel("Mean wind speed (m/s)")
plt.ylabel("Height above ground (m)")
plt.title("ERA5 Vertical Wind Profile")

save_figure("era5_hub_height_profile.png")


# Figure 10: Regional grid map

plt.figure(figsize=(9, 7))

scatter = plt.scatter(
    grid_summary["longitude"],
    grid_summary["latitude"],
    c=grid_summary["mean_wind_100m_ms"],
    s=350,
    cmap="viridis",
    edgecolors="black"
)

for _, row in grid_summary.iterrows():

    plt.annotate(
        row["grid_id"],
        (row["longitude"], row["latitude"]),
        xytext=(8, 8),
        textcoords="offset points"
    )

plt.scatter(
    SUMMIT_LON,
    SUMMIT_LAT,
    marker="*",
    s=250,
    color="red",
    label="Proposed Sailung summit"
)

plt.colorbar(
    scatter,
    label="Mean wind speed at 100 m (m/s)"
)

plt.xlabel("Longitude (°E)")
plt.ylabel("Latitude (°N)")
plt.title("ERA5 Regional Wind Resource Grid")
plt.legend()

save_figure("era5_regional_grid_map.png")


# Figure 11: Diurnal wind speed

diurnal = site.groupby("hour").agg(
    wind_10m=("wind_speed_10m", "mean"),
    wind_100m=("wind_speed_100m", "mean")
)

plt.figure()

plt.plot(
    diurnal.index + 0.75,
    diurnal["wind_10m"],
    marker="o",
    label="10 m"
)

plt.plot(
    diurnal.index + 0.75,
    diurnal["wind_100m"],
    marker="s",
    label="100 m"
)

plt.xlabel("Local time (Nepal)")
plt.ylabel("Mean wind speed (m/s)")
plt.title("Diurnal Wind Speed Variation")
plt.legend()

save_figure("era5_diurnal_wind_speed.png")


# Figure 12: Regional capacity factors

plt.figure()

x = np.arange(len(grid_summary))

plt.bar(
    x - 0.18,
    grid_summary["conventional_1mw_cf_percent"],
    width=0.36,
    label="Conventional 1 MW"
)

plt.bar(
    x + 0.18,
    grid_summary["low_wind_1mw_cf_percent"],
    width=0.36,
    label="Low-wind 1 MW"
)

plt.xticks(x, grid_summary["grid_id"])

plt.xlabel("ERA5 grid point")
plt.ylabel("Capacity factor (%)")
plt.title("Regional Turbine Capacity Factors")
plt.legend()

save_figure("era5_regional_capacity_factor.png")


# ==================================================
# 18. FINAL REPORT
# ==================================================

print("\n" + "=" * 70)
print("ERA5 PROCESSING COMPLETED")
print("=" * 70)

print(f"Regional dataset: {df.shape}")
print(f"Nearest grid dataset: {site.shape}")

print(f"Nearest grid: {nearest_grid}")

print(f"Regional file: {regional_path}")
print(f"Site file: {site_path}")

print(f"Results directory: {RESULTS}")
print(f"Figures directory: {FIGURES}")

print("\n12 scientific figures generated.")
