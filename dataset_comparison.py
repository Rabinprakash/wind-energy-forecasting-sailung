"""
NASA POWER vs ERA5 Comparative Wind Resource Analysis

Author: Rabin Prakash Dahal
Location: Sailung, Dolakha, Nepal
Period: 2006-2025
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import (
    pearsonr,
    spearmanr,
    ks_2samp,
    wasserstein_distance
)


# ==================================================
# 1. CONFIGURATION
# ==================================================

BASE = Path(__file__).resolve().parent

DATA = BASE / "data" / "processed"
RESULTS = BASE / "results"
FIGURES = BASE / "figures"

RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

HOURS_PER_YEAR = 8766

plt.rcParams.update({
    "figure.figsize": (11, 6),
    "font.size": 11,
    "axes.grid": True,
    "grid.alpha": 0.25
})

print("=" * 70)
print("NASA POWER VS ERA5 COMPARATIVE ANALYSIS")
print("=" * 70)


# ==================================================
# 2. LOAD DATASETS
# ==================================================

nasa = pd.read_csv(
    DATA / "sailung_wind_physics.csv"
)

era5 = pd.read_csv(
    DATA / "era5_sailung_processed.csv"
)

nasa_energy = pd.read_csv(
    DATA / "sailung_wind_energy.csv"
)

for frame in [nasa, era5, nasa_energy]:

    frame["timestamp_utc"] = pd.to_datetime(
        frame["timestamp_utc"],
        utc=True
    )

    if frame["timestamp_utc"].duplicated().any():
        raise ValueError("Duplicate timestamps.")

    frame.sort_values(
        "timestamp_utc",
        inplace=True
    )

print(f"NASA POWER shape: {nasa.shape}")
print(f"ERA5 shape: {era5.shape}")
print(f"NASA energy shape: {nasa_energy.shape}")


# ==================================================
# 3. SELECT COMPARABLE VARIABLES
# ==================================================

variables = [
    "wind_speed_10m",
    "wind_speed_100m",
    "temperature_c",
    "pressure_pa",
    "relative_humidity",
    "specific_humidity_gkg",
    "air_density_moist",
    "wind_power_density_100m"
]

nasa_columns = [
    "timestamp_utc",
    *variables
]

era5_columns = [
    "timestamp_utc",
    *variables,
    "conventional_1mw_power_kw",
    "low_wind_1mw_power_kw"
]

nasa = nasa[nasa_columns].copy()

era5 = era5[era5_columns].copy()

energy_columns = {
    "conventional_1mw_variable_shear_power_kw":
        "conventional_1mw_power_kw",

    "low_wind_1mw_variable_shear_power_kw":
        "low_wind_1mw_power_kw"
}

nasa_energy = nasa_energy[
    ["timestamp_utc", *energy_columns.keys()]
].rename(columns=energy_columns)

nasa = nasa.merge(
    nasa_energy,
    on="timestamp_utc",
    validate="one_to_one"
)

comparison = nasa.merge(
    era5,
    on="timestamp_utc",
    suffixes=("_nasa", "_era5"),
    validate="one_to_one"
)

comparison = comparison.sort_values(
    "timestamp_utc"
).reset_index(drop=True)

expected = pd.date_range(
    "2006-01-01 00:00",
    "2025-12-31 23:00",
    freq="h",
    tz="UTC"
)

if not pd.DatetimeIndex(
    comparison["timestamp_utc"]
).equals(expected):

    raise ValueError(
        "Datasets do not have complete matching timestamps."
    )

print(f"\nMatched records: {len(comparison):,}")
print("Timestamp alignment: PASSED")

comparison["timestamp_local"] = (
    comparison["timestamp_utc"]
    .dt.tz_convert("Asia/Kathmandu")
)

comparison["year"] = (
    comparison["timestamp_utc"].dt.year
)

comparison["month"] = (
    comparison["timestamp_local"].dt.month
)

comparison["hour"] = (
    comparison["timestamp_local"].dt.hour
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

comparison["season"] = (
    comparison["month"].map(season_map)
)


# ==================================================
# 4. STATISTICAL AGREEMENT METRICS
# ==================================================

def calculate_metrics(nasa_values, era5_values):

    x = np.asarray(nasa_values, dtype=float)
    y = np.asarray(era5_values, dtype=float)

    valid = np.isfinite(x) & np.isfinite(y)

    x = x[valid]
    y = y[valid]

    if len(x) < 2:
        raise ValueError("Insufficient paired observations.")

    difference = y - x

    pearson = (
        pearsonr(x, y).statistic
        if np.std(x) > 0 and np.std(y) > 0
        else np.nan
    )

    spearman = (
        spearmanr(x, y).statistic
        if np.std(x) > 0 and np.std(y) > 0
        else np.nan
    )

    return {
        "paired_records": len(x),

        "nasa_mean": np.mean(x),
        "era5_mean": np.mean(y),

        "nasa_std": np.std(x, ddof=1),
        "era5_std": np.std(y, ddof=1),

        "nasa_median": np.median(x),
        "era5_median": np.median(y),

        "mean_bias_era5_minus_nasa":
            np.mean(difference),

        "mae":
            np.mean(np.abs(difference)),

        "rmse":
            np.sqrt(np.mean(difference**2)),

        "pearson_r": pearson,

        "spearman_r": spearman,

        "ks_statistic":
            ks_2samp(x, y).statistic,

        "wasserstein_distance":
            wasserstein_distance(x, y)
    }


all_variables = variables + [
    "conventional_1mw_power_kw",
    "low_wind_1mw_power_kw"
]

metrics = []

for variable in all_variables:

    result = calculate_metrics(
        comparison[f"{variable}_nasa"],
        comparison[f"{variable}_era5"]
    )

    result["variable"] = variable

    metrics.append(result)

metrics_df = pd.DataFrame(metrics)

metrics_df.to_csv(
    RESULTS / "dataset_comparison_metrics.csv",
    index=False
)

print("\nHOURLY STATISTICAL AGREEMENT")

print(
    metrics_df[[
        "variable",
        "nasa_mean",
        "era5_mean",
        "mean_bias_era5_minus_nasa",
        "mae",
        "rmse",
        "pearson_r",
        "spearman_r",
        "ks_statistic"
    ]].round(4).to_string(index=False)
)


# ==================================================
# 5. TEMPORAL SCALE COMPARISON
# ==================================================

wind_columns = [
    "wind_speed_100m_nasa",
    "wind_speed_100m_era5"
]

wpd_columns = [
    "wind_power_density_100m_nasa",
    "wind_power_density_100m_era5"
]

indexed = comparison.set_index("timestamp_utc")

scale_results = []

for scale, frequency in [
    ("Hourly", "h"),
    ("Daily", "D"),
    ("Weekly", "W-MON"),
    ("Monthly", "MS"),
    ("Annual", "YS")
]:

    aggregated = indexed[
        wind_columns + wpd_columns
    ].resample(frequency).mean()

    # Remove incomplete first and last weekly bins.
    if scale == "Weekly":

        counts = indexed[
            wind_columns[0]
        ].resample(frequency).count()

        aggregated = aggregated.loc[
            counts[counts == 168].index
        ]

    for quantity, columns in [
        ("Wind speed", wind_columns),
        ("Wind power density", wpd_columns)
    ]:

        result = calculate_metrics(
            aggregated[columns[0]],
            aggregated[columns[1]]
        )

        result["temporal_scale"] = scale
        result["quantity"] = quantity

        scale_results.append(result)

scale_df = pd.DataFrame(scale_results)

scale_df.to_csv(
    RESULTS / "dataset_temporal_scale_comparison.csv",
    index=False
)

print("\nTEMPORAL SCALE AGREEMENT")

print(
    scale_df[[
        "temporal_scale",
        "quantity",
        "paired_records",
        "pearson_r",
        "spearman_r",
        "mae",
        "rmse"
    ]].round(4).to_string(index=False)
)


# ==================================================
# 6. MONTHLY AND SEASONAL COMPARISON
# ==================================================

summary_columns = wind_columns + wpd_columns + [
    "air_density_moist_nasa",
    "air_density_moist_era5",
    "conventional_1mw_power_kw_nasa",
    "conventional_1mw_power_kw_era5",
    "low_wind_1mw_power_kw_nasa",
    "low_wind_1mw_power_kw_era5"
]

monthly = comparison.groupby(
    "month"
)[summary_columns].mean()

seasonal = comparison.groupby(
    "season"
)[summary_columns].mean().reindex([
    "Winter",
    "Pre-monsoon",
    "Monsoon",
    "Post-monsoon"
])

diurnal = comparison.groupby(
    "hour"
)[summary_columns].mean()

for table in [monthly, seasonal, diurnal]:

    table["wind_speed_bias_ms"] = (
        table["wind_speed_100m_era5"]
        - table["wind_speed_100m_nasa"]
    )

    table["wpd_bias_wm2"] = (
        table["wind_power_density_100m_era5"]
        - table["wind_power_density_100m_nasa"]
    )

monthly.to_csv(
    RESULTS / "dataset_monthly_comparison.csv"
)

seasonal.to_csv(
    RESULTS / "dataset_seasonal_comparison.csv"
)

diurnal.to_csv(
    RESULTS / "dataset_diurnal_comparison.csv"
)

print("\nMONTHLY WIND SPEED COMPARISON")

print(
    monthly[
        wind_columns + ["wind_speed_bias_ms"]
    ].round(4).to_string()
)


# ==================================================
# 7. ANNUAL TURBINE ENERGY COMPARISON
# ==================================================

annual = comparison.groupby(
    "year"
)[summary_columns].mean()

annual["hours"] = comparison.groupby(
    "year"
).size()

energy_results = []

for turbine in [
    "conventional_1mw",
    "low_wind_1mw"
]:

    for source in ["nasa", "era5"]:

        power_column = (
            f"{turbine}_power_kw_{source}"
        )

        energy_column = (
            f"{turbine}_aep_mwh_{source}"
        )

        annual[energy_column] = (
            annual[power_column]
            * annual["hours"]
            / 1000
        )

        power = comparison[power_column]

        energy_results.append({
            "turbine": turbine,
            "dataset": source.upper(),

            "annualized_energy_mwh":
                power.mean() * HOURS_PER_YEAR / 1000,

            "capacity_factor_percent":
                power.mean() / 1000 * 100,

            "generating_hours_percent":
                100 * (power > 0).mean(),

            "zero_power_hours_percent":
                100 * (power == 0).mean()
        })

energy_summary = pd.DataFrame(
    energy_results
)

energy_summary.to_csv(
    RESULTS / "dataset_turbine_energy_comparison.csv",
    index=False
)

annual.to_csv(
    RESULTS / "dataset_annual_comparison.csv"
)

print("\nTURBINE ENERGY COMPARISON")

print(
    energy_summary.round(4).to_string(index=False)
)


# ==================================================
# 8. WIND SPEED THRESHOLD AGREEMENT
# ==================================================

threshold_results = []

x = comparison["wind_speed_100m_nasa"]
y = comparison["wind_speed_100m_era5"]

for threshold in [2, 3, 4, 5, 6, 8, 12]:

    nasa_event = x >= threshold
    era5_event = y >= threshold

    both = nasa_event & era5_event
    either = nasa_event | era5_event

    threshold_results.append({
        "threshold_ms": threshold,

        "nasa_exceedance_percent":
            100 * nasa_event.mean(),

        "era5_exceedance_percent":
            100 * era5_event.mean(),

        "both_exceed_percent":
            100 * both.mean(),

        "nasa_only_percent":
            100 * (nasa_event & ~era5_event).mean(),

        "era5_only_percent":
            100 * (~nasa_event & era5_event).mean(),

        "jaccard_agreement":
            both.sum() / either.sum()
            if either.sum() > 0 else np.nan
    })

threshold_df = pd.DataFrame(
    threshold_results
)

threshold_df.to_csv(
    RESULTS / "dataset_threshold_agreement.csv",
    index=False
)

print("\nWIND SPEED THRESHOLD AGREEMENT")

print(
    threshold_df.round(4).to_string(index=False)
)


# ==================================================
# 9. SAVE MATCHED DATASET
# ==================================================

comparison.to_parquet(
    DATA / "nasa_era5_matched.parquet",
    index=False
)

metadata = {
    "period": "2006-2025",
    "matched_records": len(comparison),
    "bias_definition": "ERA5 minus NASA POWER",
    "nasa_100m_wind": "Variable-shear extrapolation",
    "era5_100m_wind": "Direct wind vector magnitude",
    "era5_grid": [27.50, 86.00],
    "annual_calendar": "UTC",
    "monthly_seasonal_calendar": "Asia/Kathmandu",
    "limitations": [
        "Neither dataset is observational ground truth.",
        "Different grid elevations and spatial resolutions.",
        "NASA POWER 100m wind speed is extrapolated.",
        "Turbine production is hypothetical.",
        "KS statistics are descriptive because of temporal dependence.",
        "No causal interpretation of correlation."
    ]
}

with open(
    RESULTS / "dataset_comparison_metadata.json",
    "w"
) as file:

    json.dump(metadata, file, indent=4)


# ==================================================
# 10. SCIENTIFIC FIGURES
# ==================================================

def save_figure(filename):

    plt.tight_layout()

    plt.savefig(
        FIGURES / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# Figure 1: Wind speed probability distribution

plt.figure()

bins = np.linspace(
    0,
    max(x.max(), y.max()),
    80
)

plt.hist(
    x, bins=bins,
    density=True,
    alpha=0.55,
    label="NASA POWER"
)

plt.hist(
    y, bins=bins,
    density=True,
    alpha=0.55,
    label="ERA5"
)

plt.xlabel("100 m wind speed (m/s)")
plt.ylabel("Probability density")
plt.title("Wind Speed Distribution Comparison")
plt.legend()

save_figure("comparison_wind_distribution.png")


# Figure 2: Hourly agreement density

plt.figure(figsize=(8, 7))

plt.hexbin(
    x, y,
    gridsize=70,
    bins="log",
    mincnt=1,
    cmap="viridis"
)

limit = max(x.max(), y.max())

plt.plot(
    [0, limit],
    [0, limit],
    "--",
    label="Perfect agreement"
)

plt.colorbar(label="Hourly observation count")
plt.xlabel("NASA POWER wind speed (m/s)")
plt.ylabel("ERA5 wind speed (m/s)")
plt.title("Hourly Wind Speed Agreement")
plt.legend()

save_figure("comparison_hourly_agreement.png")


# Figure 3: Quantile-quantile comparison

quantiles = np.linspace(0.001, 0.999, 500)

qx = np.quantile(x, quantiles)
qy = np.quantile(y, quantiles)

plt.figure(figsize=(8, 7))

plt.plot(qx, qy, label="Matched quantiles")

limit = max(qx.max(), qy.max())

plt.plot(
    [0, limit],
    [0, limit],
    "--",
    label="Identical distributions"
)

plt.xlabel("NASA POWER quantiles (m/s)")
plt.ylabel("ERA5 quantiles (m/s)")
plt.title("Wind Speed Quantile Comparison")
plt.legend()

save_figure("comparison_wind_qq.png")


# Figure 4: Monthly wind climatology

plt.figure()

for source, label in [
    ("nasa", "NASA POWER"),
    ("era5", "ERA5")
]:

    plt.plot(
        monthly.index,
        monthly[f"wind_speed_100m_{source}"],
        marker="o",
        label=label
    )

plt.xticks(range(1, 13))
plt.xlabel("Month")
plt.ylabel("Mean wind speed (m/s)")
plt.title("Monthly Wind Climatology")
plt.legend()

save_figure("comparison_monthly_wind.png")


# Figure 5: Monthly wind power density

plt.figure()

for source, label in [
    ("nasa", "NASA POWER"),
    ("era5", "ERA5")
]:

    plt.plot(
        monthly.index,
        monthly[f"wind_power_density_100m_{source}"],
        marker="o",
        label=label
    )

plt.xticks(range(1, 13))
plt.xlabel("Month")
plt.ylabel("Wind power density (W/m²)")
plt.title("Monthly Wind Power Density Comparison")
plt.legend()

save_figure("comparison_monthly_wpd.png")


# Figure 6: Diurnal wind speed

plt.figure()

for source, label in [
    ("nasa", "NASA POWER"),
    ("era5", "ERA5")
]:

    plt.plot(
        diurnal.index + 0.75,
        diurnal[f"wind_speed_100m_{source}"],
        marker="o",
        label=label
    )

plt.xlabel("Local time in Nepal")
plt.ylabel("Mean wind speed (m/s)")
plt.title("Diurnal Wind Speed Comparison")
plt.legend()

save_figure("comparison_diurnal_wind.png")


# Figure 7: Annual wind speed

plt.figure()

for source, label in [
    ("nasa", "NASA POWER"),
    ("era5", "ERA5")
]:

    plt.plot(
        annual.index,
        annual[f"wind_speed_100m_{source}"],
        marker="o",
        label=label
    )

plt.xlabel("Year")
plt.ylabel("Mean wind speed (m/s)")
plt.title("Annual Wind Resource Variability")
plt.legend()

save_figure("comparison_annual_wind.png")


# Figure 8: Annual low-wind turbine production

plt.figure()

for source, label in [
    ("nasa", "NASA POWER"),
    ("era5", "ERA5")
]:

    plt.plot(
        annual.index,
        annual[f"low_wind_1mw_aep_mwh_{source}"],
        marker="o",
        label=label
    )

plt.xlabel("Year")
plt.ylabel("Annual electricity production (MWh)")
plt.title("Low-wind 1 MW Turbine Production")
plt.legend()

save_figure("comparison_annual_energy.png")


# Figure 9: Atmospheric density

plt.figure()

for source, label in [
    ("nasa", "NASA POWER"),
    ("era5", "ERA5")
]:

    plt.hist(
        comparison[f"air_density_moist_{source}"],
        bins=70,
        density=True,
        alpha=0.55,
        label=label
    )

plt.xlabel("Air density (kg/m³)")
plt.ylabel("Probability density")
plt.title("Atmospheric Density Comparison")
plt.legend()

save_figure("comparison_air_density.png")


# Figure 10: Wind speed exceedance

plt.figure()

plt.plot(
    threshold_df["threshold_ms"],
    threshold_df["nasa_exceedance_percent"],
    marker="o",
    label="NASA POWER"
)

plt.plot(
    threshold_df["threshold_ms"],
    threshold_df["era5_exceedance_percent"],
    marker="s",
    label="ERA5"
)

plt.xlabel("Wind speed threshold (m/s)")
plt.ylabel("Exceedance probability (%)")
plt.title("Wind Speed Threshold Exceedance")
plt.legend()

save_figure("comparison_wind_exceedance.png")


# Figure 11: Monthly wind speed bias

plt.figure()

plt.bar(
    monthly.index,
    monthly["wind_speed_bias_ms"]
)

plt.axhline(0, linestyle="--")
plt.xticks(range(1, 13))
plt.xlabel("Month")
plt.ylabel("ERA5 minus NASA POWER (m/s)")
plt.title("Monthly Wind Speed Bias")

save_figure("comparison_monthly_bias.png")


# Figure 12: Correlation across temporal scales

plt.figure()

for quantity in [
    "Wind speed",
    "Wind power density"
]:

    subset = scale_df[
        scale_df["quantity"] == quantity
    ]

    plt.plot(
        subset["temporal_scale"],
        subset["pearson_r"],
        marker="o",
        label=quantity
    )

plt.axhline(0, linestyle="--")
plt.ylim(-1, 1)
plt.ylabel("Pearson correlation")
plt.xlabel("Temporal aggregation")
plt.title("Cross-dataset Temporal Agreement")
plt.legend()

save_figure("comparison_temporal_correlation.png")


# ==================================================
# 11. FINAL REPORT
# ==================================================

print("\n" + "=" * 70)
print("DATASET COMPARISON COMPLETED")
print("=" * 70)

print(f"Matched observations: {len(comparison):,}")
print(f"Matched dataset shape: {comparison.shape}")

print("12 scientific figures generated.")

print(f"Results directory: {RESULTS}")
print(f"Figures directory: {FIGURES}")
