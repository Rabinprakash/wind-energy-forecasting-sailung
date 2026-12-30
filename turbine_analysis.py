"""
Wind Turbine Power and Energy Production Analysis

Project: Wind Energy Forecasting and Resource Assessment
Location: Sailung, Dolakha, Nepal
Author: Rabin Prakash Dahal
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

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

RHO_REF = config["turbine"]["reference_air_density"]

DEFAULT_ALPHA = config["physics"][
    "default_wind_shear_exponent"
]

INPUT_FILE = DATA_DIR / "sailung_wind_physics.csv"

OUTPUT_FILE = DATA_DIR / "sailung_wind_energy.csv"

HOURS_PER_YEAR = 8766

TURBINES = {

    "conventional_1mw": {
        "name": "Conventional 1 MW",
        "rated_power_kw": 1000,
        "hub_height_m": 100,
        "cut_in": 3.0,
        "rated_speed": 12.0,
        "cut_out": 25.0,
        "availability": 0.97,
        "electrical_loss": 0.05
    },

    "low_wind_1mw": {
        "name": "Low-wind 1 MW",
        "rated_power_kw": 1000,
        "hub_height_m": 100,
        "cut_in": 2.0,
        "rated_speed": 8.0,
        "cut_out": 25.0,
        "availability": 0.97,
        "electrical_loss": 0.05
    },

    "distributed_100kw": {
        "name": "Distributed 100 kW",
        "rated_power_kw": 100,
        "hub_height_m": 50,
        "cut_in": 2.5,
        "rated_speed": 10.0,
        "cut_out": 25.0,
        "availability": 0.97,
        "electrical_loss": 0.05
    },

    "micro_10kw": {
        "name": "Micro wind 10 kW",
        "rated_power_kw": 10,
        "hub_height_m": 20,
        "cut_in": 2.0,
        "rated_speed": 9.0,
        "cut_out": 25.0,
        "availability": 0.97,
        "electrical_loss": 0.05
    }

}

SCENARIOS = [
    "variable_shear",
    "fixed_shear"
]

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
# 2. LOAD DATA
# ==================================================

df = pd.read_csv(INPUT_FILE)

df["timestamp_utc"] = pd.to_datetime(
    df["timestamp_utc"],
    utc=True
)

df = df.sort_values(
    "timestamp_utc"
).reset_index(drop=True)

df["year_utc"] = df["timestamp_utc"].dt.year

rho = df["air_density_moist"].to_numpy(
    dtype=float
)

timestamps = pd.DatetimeIndex(
    df["timestamp_utc"]
)

expected = pd.date_range(
    timestamps.min(),
    timestamps.max(),
    freq="h",
    tz="UTC"
)

if not timestamps.equals(expected):
    raise ValueError(
        "Dataset must have continuous hourly timestamps."
    )

if not np.isfinite(rho).all() or (rho <= 0).any():
    raise ValueError("Invalid atmospheric density.")

print("=" * 70)
print("WIND TURBINE ENERGY PRODUCTION ANALYSIS")
print("=" * 70)

print(f"Dataset shape: {df.shape}")
print(f"Total hours: {len(df):,}")
print(f"Mean air density: {rho.mean():.4f} kg/m³")


# ==================================================
# 3. WIND SPEED AT SELECTED HEIGHT
# ==================================================

def hub_speed(height, scenario):

    if scenario == "variable_shear":

        if height == 50:
            speed = df["wind_speed_50m"]

        elif height == 10:
            speed = df["wind_speed_10m"]

        elif height < 50:

            # Interpolation between 10 m and 50 m
            # using the adjusted hourly shear.

            speed = (
                df["wind_speed_50m"]
                * (height / 50)
                ** df["wind_shear_alpha"]
            )

        else:

            speed = (
                df["wind_speed_50m"]
                * (height / 50)
                ** df["wind_shear_alpha"]
            )

    elif scenario == "fixed_shear":

        speed = (
            df["wind_speed_50m"]
            * (height / 50)
            ** DEFAULT_ALPHA
        )

    else:
        raise ValueError(
            f"Unknown shear scenario: {scenario}"
        )

    speed = np.asarray(speed, dtype=float)

    if not np.isfinite(speed).all():
        raise ValueError("Missing hub-height wind speed.")

    if (speed < 0).any():
        raise ValueError("Negative wind speed.")

    return speed


# ==================================================
# 4. TURBINE POWER CURVE
# ==================================================

def turbine_power(speed, density, turbine):

    speed = np.asarray(speed, dtype=float)

    density = np.broadcast_to(
        np.asarray(density, dtype=float),
        speed.shape
    )

    rated_power = turbine["rated_power_kw"]

    cut_in = turbine["cut_in"]
    rated_speed = turbine["rated_speed"]
    cut_out = turbine["cut_out"]

    if not 0 <= cut_in < rated_speed < cut_out:
        raise ValueError("Invalid turbine thresholds.")

    equivalent_speed = (
        speed * (density / RHO_REF) ** (1 / 3)
    )

    normalized_power = (
        equivalent_speed ** 3 - cut_in ** 3
    ) / (
        rated_speed ** 3 - cut_in ** 3
    )

    gross_power = (
        rated_power
        * np.clip(normalized_power, 0, 1)
    )

    # Physical operating limits use actual wind speed.

    outside_operating_range = (
        (speed < cut_in)
        | (speed >= cut_out)
    )

    gross_power[outside_operating_range] = 0

    net_power = (
        gross_power
        * turbine["availability"]
        * (1 - turbine["electrical_loss"])
    )

    return gross_power, net_power, equivalent_speed


# ==================================================
# 5. POWER CURVE VALIDATION
# ==================================================

for turbine in TURBINES.values():

    test_speed = np.array([
        0,
        turbine["cut_in"],
        turbine["rated_speed"],
        turbine["cut_out"]
    ])

    gross, net, _ = turbine_power(
        test_speed,
        RHO_REF,
        turbine
    )

    expected_power = np.array([
        0,
        0,
        turbine["rated_power_kw"],
        0
    ])

    np.testing.assert_allclose(
        gross,
        expected_power
    )

    assert np.all(net >= 0)
    assert np.all(net <= gross)

print("\nPower curve validation: PASSED")


# ==================================================
# 6. ENERGY PRODUCTION FOR EACH TURBINE
# ==================================================

summary_records = []
annual_records = []
monthly_records = []
seasonal_records = []

energy_data = pd.DataFrame({

    "timestamp_utc": df["timestamp_utc"],

    "timestamp_local": df["timestamp_local"],

    "year_utc": df["year_utc"],

    "month": df["month"],

    "hour": df["hour"],

    "season": df["season"],

    "air_density_moist": rho

})


def production_summary(power, gross, speed, turbine):

    rated = turbine["rated_power_kw"]

    hours = len(power)

    total_energy = power.sum()

    return {

        "hours": hours,

        "mean_wind_speed_ms": speed.mean(),

        "mean_gross_power_kw": gross.mean(),

        "mean_net_power_kw": power.mean(),

        "maximum_net_power_kw": power.max(),

        "gross_energy_kwh": gross.sum(),

        "net_energy_kwh": total_energy,

        "capacity_factor_percent": (
            100 * total_energy / (rated * hours)
        ),

        "full_load_hours": total_energy / rated,

        "above_cut_in_percent": (
            100 * (speed >= turbine["cut_in"]).mean()
        ),

        "generating_hours_percent": (
            100 * (power > 0).mean()
        ),

        "zero_power_hours_percent": (
            100 * (power == 0).mean()
        ),

        "rated_output_hours_percent": (
            100 * np.isclose(gross, rated).mean()
        ),

        "cut_out_hours": int(
            (speed >= turbine["cut_out"]).sum()
        )

    }


for turbine_id, turbine in TURBINES.items():

    for scenario in SCENARIOS:

        height = turbine["hub_height_m"]

        speed = hub_speed(
            height,
            scenario
        )

        gross, net, equivalent = turbine_power(
            speed,
            rho,
            turbine
        )

        rated = turbine["rated_power_kw"]

        prefix = f"{turbine_id}_{scenario}"

        energy_data[
            f"{prefix}_wind_speed_ms"
        ] = speed

        energy_data[
            f"{prefix}_power_kw"
        ] = net

        # Each observation represents one hour.

        energy_data[
            f"{prefix}_energy_kwh"
        ] = net

        summary = production_summary(
            net,
            gross,
            speed,
            turbine
        )

        summary.update({

            "turbine_id": turbine_id,

            "turbine": turbine["name"],

            "scenario": scenario,

            "rated_power_kw": rated,

            "hub_height_m": height,

            "annualized_energy_kwh": (
                net.mean() * HOURS_PER_YEAR
            ),

            "annualized_energy_mwh": (
                net.mean() * HOURS_PER_YEAR / 1000
            ),

            "annualized_full_load_hours": (
                net.mean()
                * HOURS_PER_YEAR
                / rated
            ),

            "specific_annual_yield_kwh_per_kw": (
                net.mean()
                * HOURS_PER_YEAR
                / rated
            )

        })

        summary_records.append(summary)

        temporary = pd.DataFrame({

            "year": df["year_utc"],

            "month": df["month"],

            "season": df["season"],

            "power": net,

            "gross": gross,

            "speed": speed

        })

        # ------------------------------------------
        # Annual production
        # ------------------------------------------

        for year, group in temporary.groupby("year"):

            result = production_summary(
                group["power"].to_numpy(),
                group["gross"].to_numpy(),
                group["speed"].to_numpy(),
                turbine
            )

            result.update({

                "year": int(year),

                "turbine_id": turbine_id,

                "turbine": turbine["name"],

                "scenario": scenario,

                "rated_power_kw": rated,

                "annual_energy_mwh": (
                    result["net_energy_kwh"] / 1000
                )

            })

            annual_records.append(result)

        # ------------------------------------------
        # Monthly climatology
        # ------------------------------------------

        for month, group in temporary.groupby("month"):

            result = production_summary(
                group["power"].to_numpy(),
                group["gross"].to_numpy(),
                group["speed"].to_numpy(),
                turbine
            )

            result.update({

                "month": int(month),

                "turbine_id": turbine_id,

                "turbine": turbine["name"],

                "scenario": scenario

            })

            monthly_records.append(result)

        # ------------------------------------------
        # Seasonal climatology
        # ------------------------------------------

        for season, group in temporary.groupby("season"):

            result = production_summary(
                group["power"].to_numpy(),
                group["gross"].to_numpy(),
                group["speed"].to_numpy(),
                turbine
            )

            result.update({

                "season": season,

                "turbine_id": turbine_id,

                "turbine": turbine["name"],

                "scenario": scenario

            })

            seasonal_records.append(result)


# ==================================================
# 7. EXPORT RESULTS
# ==================================================

summary_df = pd.DataFrame(summary_records)

annual_df = pd.DataFrame(annual_records)

monthly_df = pd.DataFrame(monthly_records)

seasonal_df = pd.DataFrame(seasonal_records)

summary_df.to_csv(
    RESULTS_DIR / "turbine_performance_summary.csv",
    index=False
)

annual_df.to_csv(
    RESULTS_DIR / "annual_turbine_energy.csv",
    index=False
)

monthly_df.to_csv(
    RESULTS_DIR / "monthly_turbine_energy.csv",
    index=False
)

seasonal_df.to_csv(
    RESULTS_DIR / "seasonal_turbine_energy.csv",
    index=False
)

energy_data.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\nTURBINE PERFORMANCE SUMMARY")

print(

    summary_df[
        [
            "turbine",
            "scenario",
            "hub_height_m",
            "annualized_energy_mwh",
            "capacity_factor_percent",
            "annualized_full_load_hours",
            "generating_hours_percent"
        ]
    ].round(3).to_string(index=False)

)


# ==================================================
# 8. HUB HEIGHT SENSITIVITY
# ==================================================

height_records = []

for turbine_id in [
    "conventional_1mw",
    "low_wind_1mw"
]:

    turbine = TURBINES[turbine_id]

    for scenario in SCENARIOS:

        for height in [50, 80, 100, 120, 150]:

            speed = hub_speed(
                height,
                scenario
            )

            gross, net, _ = turbine_power(
                speed,
                rho,
                turbine
            )

            height_records.append({

                "turbine_id": turbine_id,

                "turbine": turbine["name"],

                "scenario": scenario,

                "hub_height_m": height,

                "mean_wind_speed_ms": speed.mean(),

                "annualized_energy_mwh": (
                    net.mean()
                    * HOURS_PER_YEAR
                    / 1000
                ),

                "capacity_factor_percent": (
                    100
                    * net.mean()
                    / turbine["rated_power_kw"]
                )

            })

height_df = pd.DataFrame(height_records)

height_df.to_csv(
    RESULTS_DIR / "turbine_hub_height_sensitivity.csv",
    index=False
)


# ==================================================
# 9. AIR DENSITY SENSITIVITY
# ==================================================

density_records = []

for turbine_id, turbine in TURBINES.items():

    speed = hub_speed(
        turbine["hub_height_m"],
        "variable_shear"
    )

    _, net_local, _ = turbine_power(
        speed,
        rho,
        turbine
    )

    _, net_standard, _ = turbine_power(
        speed,
        RHO_REF,
        turbine
    )

    local_energy = (
        net_local.mean() * HOURS_PER_YEAR
    )

    standard_energy = (
        net_standard.mean() * HOURS_PER_YEAR
    )

    reduction = (
        100
        * (1 - local_energy / standard_energy)
        if standard_energy > 0
        else np.nan
    )

    density_records.append({

        "turbine_id": turbine_id,

        "turbine": turbine["name"],

        "local_density_aep_kwh": local_energy,

        "standard_density_aep_kwh": standard_energy,

        "energy_reduction_percent": reduction

    })

density_df = pd.DataFrame(density_records)

density_df.to_csv(
    RESULTS_DIR / "turbine_density_sensitivity.csv",
    index=False
)

print("\nAIR DENSITY SENSITIVITY")

print(
    density_df.round(3).to_string(index=False)
)


# ==================================================
# 10. WIND SPEED SENSITIVITY
# ==================================================

# Illustrative scenarios only.
# These multipliers are NOT terrain corrections.

sensitivity_records = []

for turbine_id in [
    "conventional_1mw",
    "low_wind_1mw"
]:

    turbine = TURBINES[turbine_id]

    base_speed = hub_speed(
        turbine["hub_height_m"],
        "variable_shear"
    )

    for factor in [
        0.8, 1.0, 1.2, 1.5, 2.0, 2.5, 3.0
    ]:

        speed = base_speed * factor

        _, net, _ = turbine_power(
            speed,
            rho,
            turbine
        )

        sensitivity_records.append({

            "turbine_id": turbine_id,

            "turbine": turbine["name"],

            "wind_speed_multiplier": factor,

            "mean_wind_speed_ms": speed.mean(),

            "annualized_energy_mwh": (
                net.mean()
                * HOURS_PER_YEAR
                / 1000
            ),

            "capacity_factor_percent": (
                100
                * net.mean()
                / turbine["rated_power_kw"]
            )

        })

sensitivity_df = pd.DataFrame(
    sensitivity_records
)

sensitivity_df.to_csv(
    RESULTS_DIR / "wind_speed_sensitivity.csv",
    index=False
)


# ==================================================
# 11. TURBINE POWER CURVES
# ==================================================

curve_speed = np.linspace(
    0, 30, 3001
)

plt.figure(figsize=(11, 6))

for turbine_id in [
    "conventional_1mw",
    "low_wind_1mw"
]:

    turbine = TURBINES[turbine_id]

    gross_standard, _, _ = turbine_power(
        curve_speed,
        RHO_REF,
        turbine
    )

    gross_local, _, _ = turbine_power(
        curve_speed,
        rho.mean(),
        turbine
    )

    line, = plt.plot(

        curve_speed,

        gross_standard,

        label=(
            f"{turbine['name']} — standard density"
        )

    )

    plt.plot(

        curve_speed,

        gross_local,

        linestyle="--",

        color=line.get_color(),

        label=(
            f"{turbine['name']} — local mean density"
        )

    )

plt.xlabel("Wind speed (m/s)")
plt.ylabel("Gross power (kW)")
plt.title("Density-Adjusted Wind Turbine Power Curves")
plt.legend()

save_figure("turbine_power_curves.png")


# ==================================================
# 12. CAPACITY FACTOR COMPARISON
# ==================================================

comparison = summary_df.pivot(

    index="turbine",

    columns="scenario",

    values="capacity_factor_percent"

)

comparison.plot(
    kind="bar",
    figsize=(11, 6)
)

plt.ylabel("Net capacity factor (%)")
plt.xlabel("Turbine scenario")
plt.title("Wind Turbine Capacity Factor Comparison")
plt.xticks(rotation=15)
plt.legend(title="Wind shear")

save_figure("turbine_capacity_factor.png")


# ==================================================
# 13. ANNUAL ENERGY PRODUCTION
# ==================================================

primary_annual = annual_df[

    (annual_df["scenario"] == "variable_shear")

    & annual_df["turbine_id"].isin([
        "conventional_1mw",
        "low_wind_1mw"
    ])

]

plt.figure(figsize=(12, 6))

for name, group in primary_annual.groupby("turbine"):

    plt.plot(

        group["year"],

        group["annual_energy_mwh"],

        marker="o",

        label=name

    )

plt.xlabel("Year (UTC)")
plt.ylabel("Annual net electricity (MWh)")
plt.title("Annual Wind Energy Production — 2006–2025")
plt.xticks(range(2006, 2026), rotation=45)
plt.legend()

save_figure("annual_turbine_energy.png")


# ==================================================
# 14. MONTHLY CAPACITY FACTOR
# ==================================================

primary_monthly = monthly_df[

    (monthly_df["scenario"] == "variable_shear")

    & monthly_df["turbine_id"].isin([
        "conventional_1mw",
        "low_wind_1mw"
    ])

]

plt.figure(figsize=(11, 6))

for name, group in primary_monthly.groupby("turbine"):

    plt.plot(

        group["month"],

        group["capacity_factor_percent"],

        marker="o",

        label=name

    )

plt.xticks(
    range(1, 13),
    [
        "Jan", "Feb", "Mar", "Apr",
        "May", "Jun", "Jul", "Aug",
        "Sep", "Oct", "Nov", "Dec"
    ]
)

plt.xlabel("Month")
plt.ylabel("Capacity factor (%)")
plt.title("Monthly Wind Turbine Performance")
plt.legend()

save_figure("monthly_turbine_capacity_factor.png")


# ==================================================
# 15. HUB HEIGHT SENSITIVITY FIGURE
# ==================================================

plt.figure(figsize=(11, 6))

for (name, scenario), group in height_df.groupby(
    ["turbine", "scenario"]
):

    plt.plot(

        group["hub_height_m"],

        group["annualized_energy_mwh"],

        marker="o",

        label=f"{name} — {scenario}"

    )

plt.xlabel("Hub height (m)")
plt.ylabel("Annualized net energy (MWh)")
plt.title("Turbine Energy Sensitivity to Hub Height")
plt.legend()

save_figure("turbine_hub_height_sensitivity.png")


# ==================================================
# 16. WIND SPEED SENSITIVITY FIGURE
# ==================================================

plt.figure(figsize=(11, 6))

for name, group in sensitivity_df.groupby("turbine"):

    plt.plot(

        group["mean_wind_speed_ms"],

        group["capacity_factor_percent"],

        marker="o",

        label=name

    )

plt.xlabel("Scenario mean wind speed (m/s)")
plt.ylabel("Capacity factor (%)")
plt.title("Capacity Factor Sensitivity to Wind Resource")
plt.legend()

save_figure("wind_speed_capacity_factor_sensitivity.png")


# ==================================================
# 17. POWER DURATION CURVE
# ==================================================

plt.figure(figsize=(11, 6))

for turbine_id in [
    "conventional_1mw",
    "low_wind_1mw"
]:

    column = (
        f"{turbine_id}_variable_shear_power_kw"
    )

    sorted_power = np.sort(
        energy_data[column].to_numpy()
    )[::-1]

    exceedance = (
        100
        * np.arange(1, len(sorted_power) + 1)
        / len(sorted_power)
    )

    plt.plot(

        exceedance,

        sorted_power,

        label=TURBINES[turbine_id]["name"]

    )

plt.xlabel("Percentage of hours exceeded (%)")
plt.ylabel("Net power (kW)")
plt.title("Wind Turbine Power Duration Curve")
plt.legend()

save_figure("turbine_power_duration_curve.png")


# ==================================================
# 18. DIURNAL POWER PRODUCTION
# ==================================================

plt.figure(figsize=(11, 6))

for turbine_id in [
    "conventional_1mw",
    "low_wind_1mw"
]:

    column = (
        f"{turbine_id}_variable_shear_power_kw"
    )

    hourly = energy_data.groupby("hour")[column].mean()

    plt.plot(

        hourly.index,

        hourly.values,

        marker="o",

        label=TURBINES[turbine_id]["name"]

    )

plt.xticks(range(0, 24, 2))

plt.xlabel("Local hour (Nepal time)")
plt.ylabel("Mean net power (kW)")
plt.title("Diurnal Wind Electricity Production")
plt.legend()

save_figure("diurnal_turbine_power.png")


# ==================================================
# 19. EXPORT TURBINE CONFIGURATION AND METADATA
# ==================================================

metadata = {

    "location": config["location"],

    "records": len(df),

    "reference_air_density": RHO_REF,

    "mean_local_air_density": float(rho.mean()),

    "annualization_hours": HOURS_PER_YEAR,

    "turbines": TURBINES,

    "shear_scenarios": SCENARIOS,

    "power_curve": "Simplified density-adjusted cubic",

    "annual_calendar": "UTC",

    "forecast_reference_target": (
        "low_wind_1mw_variable_shear_energy_kwh"
    ),

    "limitations": [

        "Hypothetical turbine configurations",

        "No manufacturer-certified power curves",

        "No measured turbine electricity production",

        "No validated rotor diameter or specific power",

        "Regional gridded meteorological data",

        "Approximate hub-height extrapolation",

        "Constant expected availability",

        "Constant assumed electrical losses",

        "No wake or icing losses",

        "No turbulence or gust-load modelling",

        "No grid curtailment",

        "Wind speed multipliers are sensitivity scenarios",

        "Not a commercial wind farm feasibility study"

    ]

}

with open(
    RESULTS_DIR / "turbine_analysis_metadata.json",
    "w"
) as file:

    json.dump(metadata, file, indent=4)


# ==================================================
# 20. FINAL SUMMARY
# ==================================================

primary = summary_df[
    summary_df["scenario"] == "variable_shear"
]

print("\n" + "=" * 70)
print("PRIMARY TURBINE SCENARIO RESULTS")
print("=" * 70)

print(

    primary[
        [
            "turbine",
            "annualized_energy_mwh",
            "capacity_factor_percent",
            "annualized_full_load_hours",
            "generating_hours_percent"
        ]
    ].round(4).to_string(index=False)

)

print("\nWIND SPEED SENSITIVITY")

print(

    sensitivity_df[
        [
            "turbine",
            "wind_speed_multiplier",
            "mean_wind_speed_ms",
            "annualized_energy_mwh",
            "capacity_factor_percent"
        ]
    ].round(3).to_string(index=False)

)

print("\n" + "=" * 70)
print("TURBINE ENERGY ANALYSIS COMPLETED")
print("=" * 70)

print(f"Energy dataset: {energy_data.shape}")
print(f"Output file: {OUTPUT_FILE}")
print(f"Results directory: {RESULTS_DIR}")
print(f"Figures directory: {FIGURES_DIR}")
