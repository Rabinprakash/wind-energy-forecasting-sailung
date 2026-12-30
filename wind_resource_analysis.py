"""
Statistical Wind Resource Assessment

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

from scipy import stats
from scipy.special import gamma
from scipy.signal import welch, detrend, correlate

from windrose import WindroseAxes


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

HUB_HEIGHT = config["turbine"]["hub_height_m"]
CUT_IN = config["turbine"]["cut_in_speed_ms"]

INPUT_FILE = DATA_DIR / "sailung_wind_physics.csv"

SPEED_COL = f"wind_speed_{HUB_HEIGHT}m"

WPD_COL = f"wind_power_density_{HUB_HEIGHT}m"

SEASON_ORDER = [
    "Winter",
    "Pre-monsoon",
    "Monsoon",
    "Post-monsoon"
]

MONTH_NAMES = [
    "Jan", "Feb", "Mar", "Apr",
    "May", "Jun", "Jul", "Aug",
    "Sep", "Oct", "Nov", "Dec"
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

print("=" * 70)
print("STATISTICAL WIND RESOURCE ASSESSMENT")
print("=" * 70)

print(f"Dataset shape: {df.shape}")
print(f"Reference hub height: {HUB_HEIGHT} m")

mean_density = df["air_density_moist"].mean()


# ==================================================
# 3. WEIBULL AND RAYLEIGH FITTING
# ==================================================

def fit_distributions(speed, density, label):

    speed = np.asarray(speed, dtype=float)

    speed = speed[np.isfinite(speed)]

    # Continuous positive-speed distributions
    # are fitted to strictly positive values.

    positive = speed[speed > 0]

    if len(positive) < 10:
        raise ValueError(
            f"Insufficient positive speeds: {label}"
        )

    zero_fraction = (
        np.mean(speed == 0)
    )

    # Maximum likelihood estimation

    k, _, c = stats.weibull_min.fit(
        positive,
        floc=0
    )

    _, sigma = stats.rayleigh.fit(
        positive,
        floc=0
    )

    weibull = stats.weibull_min(
        k,
        loc=0,
        scale=c
    )

    rayleigh = stats.rayleigh(
        loc=0,
        scale=sigma
    )

    distributions = [
        ("Weibull", weibull, 2, k, c),
        (
            "Rayleigh",
            rayleigh,
            1,
            2.0,
            np.sqrt(2) * sigma
        )
    ]

    results = []

    for name, dist, n_parameters, shape, scale in distributions:

        log_likelihood = np.sum(
            dist.logpdf(positive)
        )

        aic = (
            2 * n_parameters
            - 2 * log_likelihood
        )

        bic = (
            n_parameters * np.log(len(positive))
            - 2 * log_likelihood
        )

        ks = stats.kstest(
            positive,
            dist.cdf
        )

        # Include the observed zero-speed fraction
        # in unconditional model moments.

        theoretical_mean = (
            (1 - zero_fraction)
            * scale
            * gamma(1 + 1 / shape)
        )

        theoretical_wpd = (
            0.5
            * density
            * (1 - zero_fraction)
            * scale ** 3
            * gamma(1 + 3 / shape)
        )

        probability_above_cut_in = (
            (1 - zero_fraction)
            * dist.sf(CUT_IN)
            * 100
        )

        results.append({

            "location_height": label,

            "distribution": name,

            "observations": len(speed),

            "positive_observations": len(positive),

            "zero_speed_percent": (
                100 * zero_fraction
            ),

            "shape_k": shape,

            "scale_c_ms": scale,

            "empirical_mean_ms": np.mean(speed),

            "theoretical_mean_ms": theoretical_mean,

            "theoretical_wpd_wm2": theoretical_wpd,

            "log_likelihood": log_likelihood,

            "AIC": aic,

            "BIC": bic,

            "KS_statistic": ks.statistic,

            "probability_above_cut_in_percent": (
                probability_above_cut_in
            )

        })

    return results, weibull, rayleigh


fit_results = []

heights = [10, 50, 80, 100, 120, 150]

for height in heights:

    column = f"wind_speed_{height}m"

    if column not in df.columns:
        continue

    results, _, _ = fit_distributions(
        df[column],
        mean_density,
        f"{height} m"
    )

    empirical_wpd = df[
        f"wind_power_density_{height}m"
    ].mean()

    for result in results:

        result["empirical_wpd_wm2"] = (
            empirical_wpd
        )

        result["wpd_relative_error_percent"] = (
            100
            * (
                result["theoretical_wpd_wm2"]
                - empirical_wpd
            )
            / empirical_wpd
        )

    fit_results.extend(results)

fit_df = pd.DataFrame(fit_results)

fit_df.to_csv(
    RESULTS_DIR / "wind_distribution_fits.csv",
    index=False
)

print("\nDISTRIBUTION FITTING RESULTS")

print(
    fit_df[
        [
            "location_height",
            "distribution",
            "shape_k",
            "scale_c_ms",
            "KS_statistic",
            "AIC",
            "BIC"
        ]
    ].round(4).to_string(index=False)
)


# ==================================================
# 4. PROBABILITY DENSITY FUNCTION
# ==================================================

speed = df[SPEED_COL].dropna().to_numpy()

positive = speed[speed > 0]

_, weibull, rayleigh = fit_distributions(
    speed,
    mean_density,
    f"{HUB_HEIGHT} m"
)

x = np.linspace(
    0.001,
    max(speed) * 1.05,
    600
)

plt.figure(figsize=(11, 6))

plt.hist(
    positive,
    bins=70,
    density=True,
    alpha=0.45,
    label="Positive hourly wind speeds"
)

plt.plot(
    x,
    weibull.pdf(x),
    linewidth=2.2,
    label="Weibull fit"
)

plt.plot(
    x,
    rayleigh.pdf(x),
    linewidth=2.2,
    linestyle="--",
    label="Rayleigh fit"
)

plt.axvline(
    CUT_IN,
    linestyle=":",
    label="Reference turbine cut-in"
)

plt.xlabel("Wind speed (m/s)")
plt.ylabel("Probability density")
plt.title(
    f"Wind Speed Probability Distribution — {HUB_HEIGHT} m"
)
plt.legend()

save_figure("wind_speed_probability_distribution.png")


# ==================================================
# 5. CUMULATIVE DISTRIBUTION FUNCTION
# ==================================================

sorted_speed = np.sort(positive)

empirical_cdf = (
    np.arange(1, len(sorted_speed) + 1)
    / len(sorted_speed)
)

plt.figure(figsize=(10, 6))

plt.plot(
    sorted_speed,
    empirical_cdf,
    label="Empirical CDF",
    linewidth=2
)

plt.plot(
    x,
    weibull.cdf(x),
    linestyle="--",
    label="Weibull CDF"
)

plt.plot(
    x,
    rayleigh.cdf(x),
    linestyle=":",
    label="Rayleigh CDF"
)

plt.xlabel("Wind speed (m/s)")
plt.ylabel("Cumulative probability")
plt.title("Wind Speed Cumulative Distribution")
plt.legend()

save_figure("wind_speed_cdf.png")


# ==================================================
# 6. MONTHLY AND SEASONAL STATISTICS
# ==================================================

def resource_summary(group):

    valid_speed = group[SPEED_COL].dropna()

    return pd.Series({

        "hours": len(group),

        "valid_speed_hours": len(valid_speed),

        "mean_wind_speed_ms": valid_speed.mean(),

        "median_wind_speed_ms": valid_speed.median(),

        "std_wind_speed_ms": valid_speed.std(),

        "p95_wind_speed_ms": valid_speed.quantile(0.95),

        "maximum_wind_speed_ms": valid_speed.max(),

        "mean_air_density_kgm3": (
            group["air_density_moist"].mean()
        ),

        "mean_wpd_wm2": group[WPD_COL].mean(),

        "above_cut_in_percent": (
            100 * (valid_speed >= CUT_IN).mean()
        ),

        "mean_solar_irradiance_wm2": (
            group["solar_irradiance_wm2"].mean()
        )

    })


monthly = pd.DataFrame({

    month: resource_summary(group)

    for month, group in df.groupby("month")

}).T

monthly.index.name = "month"

monthly.to_csv(
    RESULTS_DIR / "monthly_wind_resource.csv"
)

seasonal = pd.DataFrame({

    season: resource_summary(group)

    for season, group in df.groupby("season")

}).T.reindex(SEASON_ORDER)

seasonal.index.name = "season"

seasonal.to_csv(
    RESULTS_DIR / "seasonal_wind_resource.csv"
)

print("\nMONTHLY WIND RESOURCE")

print(monthly.round(3).to_string())

print("\nSEASONAL WIND RESOURCE")

print(seasonal.round(3).to_string())


# ==================================================
# 7. MONTHLY WIND SPEED FIGURE
# ==================================================

plt.figure(figsize=(11, 6))

plt.bar(
    monthly.index,
    monthly["mean_wind_speed_ms"]
)

plt.axhline(
    CUT_IN,
    linestyle="--",
    label="Reference cut-in speed"
)

plt.xticks(
    range(1, 13),
    MONTH_NAMES
)

plt.xlabel("Month")
plt.ylabel("Mean wind speed (m/s)")
plt.title(f"Monthly Wind Speed — {HUB_HEIGHT} m")
plt.legend()

save_figure("monthly_wind_speed.png")


# ==================================================
# 8. SEASONAL WIND POWER DENSITY
# ==================================================

plt.figure(figsize=(10, 6))

plt.bar(
    seasonal.index,
    seasonal["mean_wpd_wm2"]
)

plt.xlabel("Season")
plt.ylabel("Mean wind power density (W/m²)")
plt.title("Seasonal Wind Resource")

save_figure("seasonal_wind_power_density.png")


# ==================================================
# 9. MONTHLY WEIBULL PARAMETERS
# ==================================================

monthly_fits = []

for month, group in df.groupby("month"):

    results, _, _ = fit_distributions(
        group[SPEED_COL],
        group["air_density_moist"].mean(),
        f"{HUB_HEIGHT} m"
    )

    for result in results:

        result["month"] = month

        monthly_fits.append(result)

monthly_fit_df = pd.DataFrame(monthly_fits)

monthly_fit_df.to_csv(
    RESULTS_DIR / "monthly_distribution_fits.csv",
    index=False
)

weibull_monthly = monthly_fit_df[
    monthly_fit_df["distribution"] == "Weibull"
]

plt.figure(figsize=(11, 6))

plt.plot(
    weibull_monthly["month"],
    weibull_monthly["shape_k"],
    marker="o"
)

plt.xticks(range(1, 13), MONTH_NAMES)

plt.xlabel("Month")
plt.ylabel("Weibull shape parameter, k")
plt.title("Monthly Weibull Shape Parameter")

save_figure("monthly_weibull_shape.png")

plt.figure(figsize=(11, 6))

plt.plot(
    weibull_monthly["month"],
    weibull_monthly["scale_c_ms"],
    marker="o"
)

plt.xticks(range(1, 13), MONTH_NAMES)

plt.xlabel("Month")
plt.ylabel("Weibull scale parameter (m/s)")
plt.title("Monthly Weibull Scale Parameter")

save_figure("monthly_weibull_scale.png")


# ==================================================
# 10. ANNUAL WIND RESOURCE
# ==================================================

# Use UTC calendar years because the original
# dataset contains complete UTC years.

annual = pd.DataFrame({

    year: resource_summary(group)

    for year, group in df.groupby("year_utc")

}).T

annual.index.name = "year"

annual_energy = df.groupby("year_utc")[WPD_COL].sum(
    min_count=1
) / 1000

annual["wind_resource_energy_kwh_m2"] = (
    annual_energy
)

annual.to_csv(
    RESULTS_DIR / "annual_wind_resource.csv"
)

print("\nANNUAL WIND RESOURCE")

print(
    annual[
        [
            "hours",
            "mean_wind_speed_ms",
            "mean_wpd_wm2",
            "wind_resource_energy_kwh_m2"
        ]
    ].round(3).to_string()
)

plt.figure(figsize=(12, 6))

plt.plot(
    annual.index,
    annual["mean_wind_speed_ms"],
    marker="o",
    label="Annual mean"
)

plt.axhline(
    df[SPEED_COL].mean(),
    linestyle="--",
    label="Long-term hourly mean"
)

plt.xticks(
    annual.index,
    rotation=45
)

plt.xlabel("Year (UTC)")
plt.ylabel("Mean wind speed (m/s)")
plt.title("Interannual Wind Speed Variability")
plt.legend()

save_figure("annual_wind_speed.png")

plt.figure(figsize=(12, 6))

plt.bar(
    annual.index,
    annual["wind_resource_energy_kwh_m2"]
)

plt.xticks(
    annual.index,
    rotation=45
)

plt.xlabel("Year (UTC)")
plt.ylabel("Available wind energy (kWh/m²)")
plt.title("Annual Wind Resource Energy")

save_figure("annual_wind_resource_energy.png")


# ==================================================
# 11. WIND ROSE
# ==================================================

# Direction at 50 m is used as a proxy for
# hub-height wind direction.

direction = df["wind_direction_50m"]

calm_threshold = 0.5

valid = (
    direction.notna()
    & df[SPEED_COL].notna()
    & (df[SPEED_COL] >= calm_threshold)
)

ax = WindroseAxes.from_ax()

ax.bar(
    direction[valid],
    df.loc[valid, SPEED_COL],
    normed=True,
    opening=0.85,
    edgecolor="white",
    bins=[0.5, 1, 2, 3, 4, 5, 6, 8],
    nsector=16
)

ax.set_legend(
    title="Wind speed (m/s)",
    loc="lower left",
    bbox_to_anchor=(1.02, 0)
)

ax.set_title(
    f"Wind Rose — {HUB_HEIGHT} m Speed\n"
    "50 m Direction Proxy; Non-calm Hours",
    pad=20
)

ax.figure.savefig(
    FIGURES_DIR / "wind_rose.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(ax.figure)


# ==================================================
# 12. DIRECTIONAL WIND RESOURCE
# ==================================================

sector_width = 22.5

sector_labels = [

    "N", "NNE", "NE", "ENE",
    "E", "ESE", "SE", "SSE",
    "S", "SSW", "SW", "WSW",
    "W", "WNW", "NW", "NNW"

]

directional = df.loc[
    valid & df[WPD_COL].notna()
].copy()

directional["sector"] = np.floor(

    (
        directional["wind_direction_50m"]
        + sector_width / 2
    ) % 360 / sector_width

).astype(int)

directional_summary = directional.groupby(
    "sector"
).agg(

    hours=(SPEED_COL, "count"),

    mean_speed_ms=(SPEED_COL, "mean"),

    mean_wpd_wm2=(WPD_COL, "mean"),

    integrated_wpd=(WPD_COL, "sum")

).reindex(range(16))

directional_summary["hours"] = (
    directional_summary["hours"].fillna(0)
)

directional_summary["integrated_wpd"] = (
    directional_summary["integrated_wpd"].fillna(0)
)

directional_summary["direction"] = sector_labels

directional_summary["frequency_percent"] = (

    100
    * directional_summary["hours"]
    / directional_summary["hours"].sum()

)

directional_summary["energy_share_percent"] = (

    100
    * directional_summary["integrated_wpd"]
    / directional_summary["integrated_wpd"].sum()

)

directional_summary.to_csv(
    RESULTS_DIR / "directional_wind_resource.csv",
    index=False
)

print("\nDIRECTIONAL WIND RESOURCE")

print(
    directional_summary[
        [
            "direction",
            "frequency_percent",
            "mean_speed_ms",
            "energy_share_percent"
        ]
    ].round(3).to_string(index=False)
)


# ==================================================
# 13. WIND POWER ROSE
# ==================================================

angles = np.deg2rad(
    np.arange(0, 360, sector_width)
)

fig, ax = plt.subplots(
    figsize=(9, 8),
    subplot_kw={"projection": "polar"}
)

ax.set_theta_zero_location("N")
ax.set_theta_direction(-1)

ax.bar(
    angles,
    directional_summary["energy_share_percent"],
    width=np.deg2rad(sector_width * 0.85),
    alpha=0.8
)

ax.set_xticks(angles)
ax.set_xticklabels(sector_labels)

ax.set_title(
    "Directional Wind Energy Share\n"
    "Non-calm Hours; 50 m Direction Proxy",
    pad=25
)

save_figure("wind_power_rose.png")


# ==================================================
# 14. HOURLY AND MONTHLY HEATMAP
# ==================================================

heatmap = df.pivot_table(

    index="month",

    columns="hour",

    values=SPEED_COL,

    aggfunc="mean"

).reindex(
    index=range(1, 13),
    columns=range(24)
)

heatmap.to_csv(
    RESULTS_DIR / "monthly_hourly_wind_speed.csv"
)

plt.figure(figsize=(13, 6))

image = plt.imshow(
    heatmap.values,
    aspect="auto",
    origin="upper",
    cmap="viridis"
)

plt.colorbar(
    image,
    label="Mean wind speed (m/s)"
)

plt.xticks(
    range(0, 24, 2)
)

plt.yticks(
    range(12),
    MONTH_NAMES
)

plt.xlabel("Local hour (Nepal time)")
plt.ylabel("Month")
plt.title("Monthly–Hourly Wind Speed Climatology")

save_figure("monthly_hourly_wind_heatmap.png")


# ==================================================
# 15. AUTOCORRELATION ANALYSIS
# ==================================================

series = df[SPEED_COL].to_numpy(dtype=float)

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
        "Time-series analysis requires a continuous hourly grid."
    )

if not np.isfinite(series).all():

    raise ValueError(
        "Missing wind speeds must be handled before "
        "autocorrelation and spectral analysis."
    )

centered = series - series.mean()

full_acf = correlate(
    centered,
    centered,
    mode="full",
    method="fft"
)

acf = full_acf[len(centered) - 1:]

acf = acf / acf[0]

max_lag = 24 * 30

acf_df = pd.DataFrame({

    "lag_hours": np.arange(max_lag + 1),

    "autocorrelation": acf[:max_lag + 1]

})

acf_df.to_csv(
    RESULTS_DIR / "wind_autocorrelation.csv",
    index=False
)

plt.figure(figsize=(12, 6))

plt.plot(
    acf_df["lag_hours"] / 24,
    acf_df["autocorrelation"]
)

plt.axhline(0, linestyle="--")

plt.xlabel("Lag (days)")
plt.ylabel("Autocorrelation")
plt.title("Wind Speed Autocorrelation — 30 Days")

save_figure("wind_autocorrelation.png")


# ==================================================
# 16. SPECTRAL ANALYSIS
# ==================================================

# Welch power spectral density using FFT.

frequency, psd = welch(

    detrend(series),

    fs=1.0,

    window="hann",

    nperseg=8192,

    noverlap=4096,

    scaling="density"

)

positive_frequency = frequency > 0

spectral_df = pd.DataFrame({

    "frequency_cycles_per_hour": (
        frequency[positive_frequency]
    ),

    "period_hours": (
        1 / frequency[positive_frequency]
    ),

    "power_spectral_density": (
        psd[positive_frequency]
    )

})

spectral_df.to_csv(
    RESULTS_DIR / "wind_power_spectrum.csv",
    index=False
)

plt.figure(figsize=(12, 6))

plt.loglog(

    spectral_df["period_hours"],

    spectral_df["power_spectral_density"]

)

for period, label in [
    (12, "12 hours"),
    (24, "24 hours"),
    (168, "7 days")
]:

    plt.axvline(
        period,
        linestyle="--",
        label=label
    )

plt.xlabel("Period (hours)")
plt.ylabel("Power spectral density")
plt.title("Wind Speed Power Spectrum — Welch FFT")
plt.legend()

save_figure("wind_power_spectrum.png")


# ==================================================
# 17. SOLAR–WIND COMPLEMENTARITY
# ==================================================

solar_col = "solar_irradiance_wm2"

daily = df.set_index(
    "timestamp_utc"
)[[SPEED_COL, WPD_COL, solar_col]].resample(
    "D"
).mean()

monthly_time = df.set_index(
    "timestamp_utc"
)[[SPEED_COL, WPD_COL, solar_col]].resample(
    "MS"
).mean()

complementarity = {

    "hourly_wind_solar_correlation": float(
        df[SPEED_COL].corr(df[solar_col])
    ),

    "hourly_wpd_solar_correlation": float(
        df[WPD_COL].corr(df[solar_col])
    ),

    "daily_wind_solar_correlation": float(
        daily[SPEED_COL].corr(daily[solar_col])
    ),

    "daily_wpd_solar_correlation": float(
        daily[WPD_COL].corr(daily[solar_col])
    ),

    "monthly_wind_solar_correlation": float(
        monthly_time[SPEED_COL].corr(
            monthly_time[solar_col]
        )
    ),

    "monthly_wpd_solar_correlation": float(
        monthly_time[WPD_COL].corr(
            monthly_time[solar_col]
        )
    )

}

with open(
    RESULTS_DIR / "solar_wind_complementarity.json",
    "w"
) as file:

    json.dump(
        complementarity,
        file,
        indent=4
    )

hourly = df.groupby("hour")[
    [WPD_COL, solar_col]
].mean()

normalized = hourly / hourly.max()

plt.figure(figsize=(11, 6))

plt.plot(
    normalized.index,
    normalized[WPD_COL],
    marker="o",
    label="Normalized wind power density"
)

plt.plot(
    normalized.index,
    normalized[solar_col],
    marker="s",
    label="Normalized solar irradiance"
)

plt.xticks(range(0, 24, 2))

plt.xlabel("Local hour (Nepal time)")
plt.ylabel("Normalized resource")
plt.title("Diurnal Solar–Wind Resource Comparison")
plt.legend()

save_figure("solar_wind_diurnal_comparison.png")


# ==================================================
# 18. FINAL RESOURCE SUMMARY
# ==================================================

reference_fits = fit_df[
    fit_df["location_height"] == f"{HUB_HEIGHT} m"
]

best_aic = reference_fits.loc[
    reference_fits["AIC"].idxmin()
]

best_ks = reference_fits.loc[
    reference_fits["KS_statistic"].idxmin()
]

dominant_direction = directional_summary.loc[
    directional_summary["frequency_percent"].idxmax(),
    "direction"
]

dominant_energy_direction = directional_summary.loc[
    directional_summary["energy_share_percent"].idxmax(),
    "direction"
]

summary = {

    "hub_height_m": HUB_HEIGHT,

    "records": len(df),

    "mean_wind_speed_ms": float(
        df[SPEED_COL].mean()
    ),

    "mean_wpd_wm2": float(
        df[WPD_COL].mean()
    ),

    "mean_air_density_kgm3": float(
        mean_density
    ),

    "calm_threshold_ms": calm_threshold,

    "calm_hours_percent": float(
        100 * (speed < calm_threshold).mean()
    ),

    "best_distribution_AIC": str(
        best_aic["distribution"]
    ),

    "best_distribution_KS": str(
        best_ks["distribution"]
    ),

    "dominant_wind_direction": str(
        dominant_direction
    ),

    "dominant_energy_direction": str(
        dominant_energy_direction
    ),

    "windiest_month": MONTH_NAMES[
        int(monthly["mean_wind_speed_ms"].idxmax()) - 1
    ],

    "highest_wpd_month": MONTH_NAMES[
        int(monthly["mean_wpd_wm2"].idxmax()) - 1
    ],

    "windiest_season": str(
        seasonal["mean_wind_speed_ms"].idxmax()
    ),

    "highest_wpd_season": str(
        seasonal["mean_wpd_wm2"].idxmax()
    ),

    "annual_mean_speed_variability_percent": float(

        100
        * annual["mean_wind_speed_ms"].std()
        / annual["mean_wind_speed_ms"].mean()

    ),

    "autocorrelation_1h": float(acf[1]),

    "autocorrelation_6h": float(acf[6]),

    "autocorrelation_24h": float(acf[24]),

    "autocorrelation_168h": float(acf[168]),

    "solar_wind_complementarity": complementarity,

    "limitations": [

        "Regional NASA POWER gridded estimates",

        "Extrapolated hub-height wind speeds",

        "50 m wind direction used as hub-height proxy",

        "Distribution fits assume stationary marginal statistics",

        "Theoretical WPD uses constant mean air density",

        "AIC, BIC and KS used as descriptive fit diagnostics",

        "Hourly wind data cannot resolve turbulence or gust extremes"

    ]

}

with open(
    RESULTS_DIR / "wind_resource_summary.json",
    "w"
) as file:

    json.dump(
        summary,
        file,
        indent=4
    )

print("\n" + "=" * 70)
print("FINAL WIND RESOURCE SUMMARY")
print("=" * 70)

print(json.dumps(summary, indent=4))

print("\nSTATISTICAL ANALYSIS COMPLETED")

print(f"Results directory: {RESULTS_DIR}")
print(f"Figures directory: {FIGURES_DIR}")
