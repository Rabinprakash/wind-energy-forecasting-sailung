"""
Atmospheric Physics and Wind Resource Modelling

Location: Sailung, Dolakha, Nepal
Author: Rabin Prakash Dahal
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ==================================================
# 1. CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data" / "processed"
RESULTS_DIR = BASE_DIR / "results"
FIGURES_DIR = BASE_DIR / "figures"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

with open(BASE_DIR / "config.json") as file:
    config = json.load(file)

RD = config["physics"]["dry_air_gas_constant"]
RV = config["physics"]["water_vapor_gas_constant"]

DEFAULT_ALPHA = config["physics"][
    "default_wind_shear_exponent"
]

HUB_HEIGHTS = config["physics"]["hub_heights_m"]

RHO_REF = config["turbine"]["reference_air_density"]

CUT_IN = config["turbine"]["cut_in_speed_ms"]

MIN_SHEAR_SPEED = 0.5

ALPHA_MIN = -0.3
ALPHA_MAX = 0.6

REFERENCE_HEIGHT = 50

INPUT_FILE = DATA_DIR / "sailung_cleaned.csv"

OUTPUT_FILE = DATA_DIR / "sailung_wind_physics.csv"


# ==================================================
# 2. LOAD DATA
# ==================================================

df = pd.read_csv(INPUT_FILE)

df["timestamp_utc"] = pd.to_datetime(
    df["timestamp_utc"],
    utc=True
)

print("=" * 65)
print("ATMOSPHERIC PHYSICS AND WIND RESOURCE MODELLING")
print("=" * 65)

print(f"Input dataset: {df.shape}")


# ==================================================
# 3. ATMOSPHERIC AIR DENSITY
# ==================================================

pressure = df["pressure_pa"]

temperature = df["temperature_k"]

q = df["specific_humidity_kgkg"]

df["moist_air_gas_constant"] = (

    (1 - q) * RD + q * RV

)

df["air_density_dry"] = (

    pressure / (RD * temperature)

)

df["air_density_moist"] = (

    pressure
    / (
        df["moist_air_gas_constant"]
        * temperature
    )

)

df["air_density_ratio"] = (

    df["air_density_moist"] / RHO_REF

)

df["density_reduction_percent"] = (

    100 * (1 - df["air_density_ratio"])

)

df["virtual_temperature_k"] = (

    temperature
    * df["moist_air_gas_constant"]
    / RD

)


# ==================================================
# 4. WIND SHEAR EXPONENT
# ==================================================

v10 = df["wind_speed_10m"]

v50 = df["wind_speed_50m"]

valid_wind_pair = (

    v10.notna()
    & v50.notna()

)

valid_shear = (

    valid_wind_pair
    & (v10 >= MIN_SHEAR_SPEED)
    & (v50 >= MIN_SHEAR_SPEED)

)

df["wind_shear_raw"] = np.nan

df.loc[valid_shear, "wind_shear_raw"] = (

    np.log(
        v50[valid_shear] / v10[valid_shear]
    )
    / np.log(50 / 10)

)

df["shear_fallback_used"] = (

    valid_wind_pair & ~valid_shear

)

df["shear_clipped"] = (

    (df["wind_shear_raw"] < ALPHA_MIN)
    | (df["wind_shear_raw"] > ALPHA_MAX)

)

df["wind_shear_alpha"] = (

    df["wind_shear_raw"]
    .clip(ALPHA_MIN, ALPHA_MAX)

)

df.loc[

    df["shear_fallback_used"],

    "wind_shear_alpha"

] = DEFAULT_ALPHA


# ==================================================
# 5. WIND SPEED AT MULTIPLE HUB HEIGHTS
# ==================================================

for height in HUB_HEIGHTS:

    speed_column = f"wind_speed_{height}m"

    if height != REFERENCE_HEIGHT:

        df[speed_column] = (

            v50
            * (height / REFERENCE_HEIGHT)
            ** df["wind_shear_alpha"]

        )

    # Alternative constant-shear scenario.

    df[f"wind_speed_fixed_{height}m"] = (

        v50
        * (height / REFERENCE_HEIGHT)
        ** DEFAULT_ALPHA

    )


# ==================================================
# 6. WIND POWER DENSITY
# ==================================================

rho = df["air_density_moist"]

for height in HUB_HEIGHTS:

    speed = df[f"wind_speed_{height}m"]

    fixed_speed = df[
        f"wind_speed_fixed_{height}m"
    ]

    df[f"wind_power_density_{height}m"] = (

        0.5 * rho * speed ** 3

    )

    df[f"wind_power_density_fixed_{height}m"] = (

        0.5 * rho * fixed_speed ** 3

    )

    df[f"density_equivalent_speed_{height}m"] = (

        speed
        * (rho / RHO_REF) ** (1 / 3)

    )

df["wind_power_density_10m"] = (

    0.5 * rho * v10 ** 3

)


# ==================================================
# 7. HUB HEIGHT RESOURCE SUMMARY
# ==================================================

summary = []

for height in HUB_HEIGHTS:

    for scenario in [
        "Variable shear",
        "Fixed shear"
    ]:

        if scenario == "Variable shear":

            speed = df[
                f"wind_speed_{height}m"
            ]

            wpd = df[
                f"wind_power_density_{height}m"
            ]

        else:

            speed = df[
                f"wind_speed_fixed_{height}m"
            ]

            wpd = df[
                f"wind_power_density_fixed_{height}m"
            ]

        valid_speed = speed.dropna()

        summary.append({

            "hub_height_m": height,

            "scenario": scenario,

            "valid_hours": len(valid_speed),

            "mean_speed_ms": speed.mean(),

            "median_speed_ms": speed.median(),

            "std_speed_ms": speed.std(),

            "p95_speed_ms": speed.quantile(0.95),

            "p99_speed_ms": speed.quantile(0.99),

            "max_speed_ms": speed.max(),

            "mean_wpd_wm2": wpd.mean(),

            "hours_above_cut_in_percent": (

                100
                * (valid_speed >= CUT_IN).mean()

            ),

            "resource_energy_kwh_m2_year": (

                wpd.mean() * 8766 / 1000

            )

        })

summary_df = pd.DataFrame(summary)

summary_df.to_csv(

    RESULTS_DIR / "hub_height_summary.csv",

    index=False

)


# ==================================================
# 8. AIR DENSITY AND SHEAR STATISTICS
# ==================================================

physics_columns = [

    "air_density_dry",

    "air_density_moist",

    "air_density_ratio",

    "density_reduction_percent",

    "wind_shear_raw",

    "wind_shear_alpha"

]

physics_summary = (

    df[physics_columns]
    .describe(
        percentiles=[
            0.01, 0.05, 0.25,
            0.5, 0.75, 0.95, 0.99
        ]
    )
    .T

)

physics_summary.to_csv(

    RESULTS_DIR / "atmospheric_physics_summary.csv"

)

raw_shear = df["wind_shear_raw"].dropna()

metadata = {

    "records": len(df),

    "reference_height_m": REFERENCE_HEIGHT,

    "minimum_shear_speed_ms": MIN_SHEAR_SPEED,

    "alpha_min": ALPHA_MIN,

    "alpha_max": ALPHA_MAX,

    "fallback_alpha": DEFAULT_ALPHA,

    "valid_raw_shear_records": len(raw_shear),

    "fallback_records": int(
        df["shear_fallback_used"].sum()
    ),

    "clipped_records": int(
        df["shear_clipped"].sum()
    ),

    "negative_raw_shear_percent": float(

        100 * (raw_shear < 0).mean()

    ),

    "mean_moist_air_density": float(

        df["air_density_moist"].mean()

    ),

    "mean_density_reduction_percent": float(

        df["density_reduction_percent"].mean()

    ),

    "limitations": [

        "Regional gridded meteorological data",

        "No local mast or LiDAR measurements",

        "Surface air density used at all hub heights",

        "Power-law extrapolation is approximate",

        "Shear clipping and fallback are assumptions",

        "No terrain acceleration correction"

    ]

}

with open(

    RESULTS_DIR / "wind_physics_metadata.json",

    "w"

) as file:

    json.dump(metadata, file, indent=4)


# ==================================================
# 9. FIGURE SETTINGS
# ==================================================

plt.rcParams.update({

    "font.size": 11,

    "axes.titlesize": 14,

    "axes.labelsize": 12,

    "figure.dpi": 120,

    "savefig.dpi": 300,

    "axes.grid": True,

    "grid.alpha": 0.25

})


def save_figure(filename):

    plt.tight_layout()

    plt.savefig(

        FIGURES_DIR / filename,

        bbox_inches="tight"

    )

    plt.close()


# ==================================================
# 10. AIR DENSITY DISTRIBUTION
# ==================================================

plt.figure(figsize=(10, 6))

plt.hist(

    df["air_density_moist"].dropna(),

    bins=70,

    density=True,

    alpha=0.75,

    label="Moist-air density"

)

plt.axvline(

    df["air_density_moist"].mean(),

    linestyle="--",

    label="Mean air density"

)

plt.axvline(

    RHO_REF,

    linestyle=":",

    label="Standard sea-level density"

)

plt.xlabel("Air density (kg/m³)")
plt.ylabel("Probability density")
plt.title("Atmospheric Air Density — Sailung")
plt.legend()

save_figure("air_density_distribution.png")


# ==================================================
# 11. WIND SHEAR DISTRIBUTION
# ==================================================

plt.figure(figsize=(10, 6))

plt.hist(

    raw_shear,

    bins=100,

    density=True,

    alpha=0.6,

    label="Raw shear exponent"

)

plt.axvline(

    DEFAULT_ALPHA,

    linestyle="--",

    label="Fixed shear exponent"

)

plt.axvline(

    ALPHA_MIN,

    linestyle=":",

    label="Clipping limits"

)

plt.axvline(

    ALPHA_MAX,

    linestyle=":"

)

plt.xlabel("Wind shear exponent")
plt.ylabel("Probability density")
plt.title("Wind Shear Distribution — Sailung")
plt.legend()

save_figure("wind_shear_distribution.png")


# ==================================================
# 12. HUB HEIGHT WIND SPEED PROFILE
# ==================================================

plt.figure(figsize=(9, 6))

for scenario, group in summary_df.groupby(
    "scenario"
):

    group = group.sort_values("hub_height_m")

    plt.plot(

        group["mean_speed_ms"],

        group["hub_height_m"],

        marker="o",

        label=scenario

    )

plt.xlabel("Mean wind speed (m/s)")
plt.ylabel("Height above ground (m)")
plt.title("Vertical Wind Speed Profile")
plt.legend()

save_figure("hub_height_wind_profile.png")


# ==================================================
# 13. WIND POWER DENSITY VS HEIGHT
# ==================================================

plt.figure(figsize=(10, 6))

for scenario, group in summary_df.groupby(
    "scenario"
):

    group = group.sort_values("hub_height_m")

    plt.plot(

        group["hub_height_m"],

        group["mean_wpd_wm2"],

        marker="o",

        label=scenario

    )

plt.xlabel("Hub height (m)")
plt.ylabel("Mean wind power density (W/m²)")
plt.title("Wind Resource Sensitivity to Hub Height")
plt.legend()

save_figure("hub_height_power_density.png")


# ==================================================
# 14. MONTHLY WIND POWER DENSITY
# ==================================================

monthly = df.groupby("month")[

    "wind_power_density_100m"

].mean()

plt.figure(figsize=(11, 6))

plt.bar(

    monthly.index,

    monthly.values

)

plt.xticks(range(1, 13))

plt.xlabel("Month")
plt.ylabel("Mean wind power density (W/m²)")
plt.title("Monthly Wind Resource at 100 m")

save_figure("monthly_wind_power_density.png")


# ==================================================
# 15. DIURNAL WIND SPEED PROFILE
# ==================================================

hourly = df.groupby("hour")[

    [
        "wind_speed_10m",
        "wind_speed_50m",
        "wind_speed_100m",
        "wind_speed_150m"
    ]

].mean()

plt.figure(figsize=(11, 6))

for height in [10, 50, 100, 150]:

    plt.plot(

        hourly.index,

        hourly[f"wind_speed_{height}m"],

        marker="o",

        label=f"{height} m"

    )

plt.xticks(range(0, 24, 2))

plt.xlabel("Local hour (Nepal time)")
plt.ylabel("Mean wind speed (m/s)")
plt.title("Diurnal Wind Speed Variation")
plt.legend()

save_figure("diurnal_wind_speed.png")


# ==================================================
# 16. EXPORT PHYSICS DATASET
# ==================================================

df.to_csv(

    OUTPUT_FILE,

    index=False

)

print("\nATMOSPHERIC PHYSICS SUMMARY")

print(

    physics_summary[
        ["count", "mean", "std", "min", "50%", "max"]
    ].round(4).to_string()

)

print("\nHUB HEIGHT RESOURCE SUMMARY")

print(

    summary_df[
        [
            "hub_height_m",
            "scenario",
            "mean_speed_ms",
            "max_speed_ms",
            "mean_wpd_wm2",
            "hours_above_cut_in_percent"
        ]
    ].round(3).to_string(index=False)

)

print("\nWIND SHEAR DIAGNOSTICS")

print(
    f"Valid raw shear records: {len(raw_shear):,}"
)

print(
    f"Fallback records: "
    f"{metadata['fallback_records']:,}"
)

print(
    f"Clipped records: "
    f"{metadata['clipped_records']:,}"
)

print(
    f"Negative shear: "
    f"{metadata['negative_raw_shear_percent']:.2f}%"
)

print("\n" + "=" * 65)
print("WIND PHYSICS COMPLETED")
print("=" * 65)

print(f"Output dataset: {df.shape}")
print(f"Output file: {OUTPUT_FILE}")
print(f"Figures saved to: {FIGURES_DIR}")
