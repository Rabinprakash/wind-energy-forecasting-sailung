"""
Global Wind Atlas V4 Spatial Resource Assessment
Sailung, Dolakha, Nepal

Author: Rabin Prakash Dahal
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
import rasterio
import matplotlib.pyplot as plt

from rasterio.windows import from_bounds
from rasterio.transform import xy, array_bounds
from pyproj import Geod

# ============================================================
# CONFIGURATION
# ============================================================

RAW = Path("data/raw/gwa")
PROCESSED = Path("data/processed/gwa")
RESULTS = Path("results")
FIGURES = Path("figures")

for directory in [PROCESSED, RESULTS, FIGURES]:
    directory.mkdir(parents=True, exist_ok=True)

WEST, SOUTH = 85.75, 27.50
EAST, NORTH = 86.25, 27.75

SUMMIT_LAT = 27.5616
SUMMIT_LON = 85.9743

LOCATIONS = {
    "NASA study point": (27.58296, 86.06058),
    "Proposed summit": (SUMMIT_LAT, SUMMIT_LON),
    "ERA5 G2": (27.50, 86.00)
}

HEIGHTS = [10, 50, 100, 150, 200]

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "font.size": 11,
    "axes.grid": False
})

print("=" * 75)
print("GLOBAL WIND ATLAS SPATIAL RESOURCE ASSESSMENT")
print("=" * 75)

# ============================================================
# LOAD AND CLIP RASTERS
# ============================================================

layers = {}
reference_transform = None
reference_shape = None

for path in sorted(RAW.glob("*.tif")):

    with rasterio.open(path) as src:

        if src.crs.to_epsg() != 4326:
            raise ValueError(f"Unexpected CRS: {path.name}")

        window = from_bounds(
            WEST, SOUTH, EAST, NORTH,
            transform=src.transform
        ).round_offsets().round_lengths()

        data = src.read(
            1,
            window=window,
            masked=True
        ).astype("float64")

        data = data.filled(np.nan)
        data = data * src.scales[0] + src.offsets[0]

        transform = src.window_transform(window)

        if reference_transform is None:

            reference_transform = transform
            reference_shape = data.shape

        elif (
            data.shape != reference_shape
            or not transform.almost_equals(reference_transform)
        ):

            raise ValueError(
                f"Raster alignment failed: {path.name}"
            )

        layers[path.stem] = data

        profile = src.profile.copy()

        profile.update(
            height=data.shape[0],
            width=data.shape[1],
            transform=transform,
            dtype="float32",
            nodata=np.nan,
            compress="deflate"
        )

        output = PROCESSED / f"sailung_{path.name}"

        with rasterio.open(output, "w", **profile) as dst:
            dst.write(data.astype("float32"), 1)

        print(
            f"[OK] {path.name:30s} "
            f"Shape: {data.shape}"
        )

required = [
    *[f"wind_speed_{h}m" for h in HEIGHTS],
    *[f"power_density_{h}m" for h in [50, 100, 150]]
]

missing = set(required) - set(layers)

if missing:
    raise ValueError(f"Missing layers: {missing}")

# ============================================================
# GEOGRAPHICAL COORDINATES
# ============================================================

rows, cols = np.indices(reference_shape)

longitude, latitude = xy(
    reference_transform,
    rows.ravel(),
    cols.ravel(),
    offset="center"
)

longitude = np.asarray(longitude).ravel()
latitude = np.asarray(latitude).ravel()

df = pd.DataFrame({
    "latitude": latitude,
    "longitude": longitude
})

for name, data in layers.items():
    df[name] = data.ravel()

df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=required).copy()

# Geodesic distance from proposed summit

geod = Geod(ellps="WGS84")

_, _, distance = geod.inv(
    np.full(len(df), SUMMIT_LON),
    np.full(len(df), SUMMIT_LAT),
    df["longitude"].to_numpy(),
    df["latitude"].to_numpy()
)

df["distance_to_summit_km"] = distance / 1000

# ============================================================
# WIND SHEAR
# ============================================================

for lower, upper in [(10, 50), (50, 100), (100, 150),
                     (100, 200)]:

    v1 = df[f"wind_speed_{lower}m"]
    v2 = df[f"wind_speed_{upper}m"]

    valid = (v1 >= 0.5) & (v2 >= 0.5)

    alpha = np.full(len(df), np.nan)

    alpha[valid] = (
        np.log(v2[valid] / v1[valid])
        / np.log(upper / lower)
    )

    df[f"shear_{lower}_{upper}m"] = alpha

# ============================================================
# RESOURCE ENERGY
# ============================================================

for height in [50, 100, 150]:

    df[f"resource_energy_{height}m_kwh_m2_year"] = (
        df[f"power_density_{height}m"] * 8766 / 1000
    )

# ============================================================
# CANDIDATE PIXELS
# ============================================================

# Resource-only screening, not engineering suitability.

df["candidate_resource"] = (
    (df["wind_speed_100m"] >= 5.0)
    & (df["power_density_100m"] >= 100.0)
)

columns = [
    "latitude",
    "longitude",
    "distance_to_summit_km",
    "wind_speed_50m",
    "wind_speed_100m",
    "wind_speed_150m",
    "wind_speed_200m",
    "power_density_100m",
    "shear_50_100m"
]

top_speed = df.nlargest(
    20, "wind_speed_100m"
)[columns]

top_power = df.nlargest(
    20, "power_density_100m"
)[columns]

candidates = df.loc[
    df["candidate_resource"], columns
].sort_values(
    "power_density_100m",
    ascending=False
)

top_speed.to_csv(
    RESULTS / "gwa_top_wind_speed_locations.csv",
    index=False
)

top_power.to_csv(
    RESULTS / "gwa_top_power_density_locations.csv",
    index=False
)

candidates.to_csv(
    RESULTS / "gwa_candidate_locations.csv",
    index=False
)

print("\nTOP 10 WIND SPEED LOCATIONS")
print(top_speed.head(10).round(4).to_string(index=False))

print("\nTOP 10 POWER DENSITY LOCATIONS")
print(top_power.head(10).round(4).to_string(index=False))

print("\nResource candidate pixels:", len(candidates))

# ============================================================
# DISTANCE-BASED RESOURCE ANALYSIS
# ============================================================

radius_records = []

for radius in [1, 2, 5, 10, 15, 20]:

    subset = df[
        df["distance_to_summit_km"] <= radius
    ]

    if subset.empty:
        continue

    radius_records.append({
        "radius_km": radius,
        "valid_pixels": len(subset),
        "mean_wind_speed_100m":
            subset["wind_speed_100m"].mean(),
        "max_wind_speed_100m":
            subset["wind_speed_100m"].max(),
        "mean_power_density_100m":
            subset["power_density_100m"].mean(),
        "max_power_density_100m":
            subset["power_density_100m"].max(),
        "pixels_above_5ms":
            (subset["wind_speed_100m"] >= 5).sum(),
        "candidate_pixels":
            subset["candidate_resource"].sum()
    })

radius_summary = pd.DataFrame(radius_records)

radius_summary.to_csv(
    RESULTS / "gwa_summit_radius_analysis.csv",
    index=False
)

print("\nSUMMIT RADIUS ANALYSIS")
print(radius_summary.round(4).to_string(index=False))

# ============================================================
# MAP CONFIGURATION
# ============================================================

southwest_east_north = array_bounds(
    *reference_shape,
    reference_transform
)

west, south, east, north = southwest_east_north

extent = [west, east, south, north]

aspect = 1 / np.cos(np.radians((south + north) / 2))


def add_locations(ax):

    markers = ["o", "*", "s"]

    for (name, (lat, lon)), marker in zip(
        LOCATIONS.items(), markers
    ):

        ax.scatter(
            lon, lat,
            marker=marker,
            s=110 if marker == "*" else 45,
            color="white",
            edgecolor="black",
            linewidth=1,
            label=name,
            zorder=5
        )

    ax.legend(loc="upper right", fontsize=8)


def create_map(data, title, label, filename,
               cmap="viridis", vmin=None, vmax=None):

    fig, ax = plt.subplots(figsize=(12, 8))

    im = ax.imshow(
        data,
        extent=extent,
        origin="upper",
        cmap=cmap,
        aspect=aspect,
        vmin=vmin,
        vmax=vmax
    )

    add_locations(ax)

    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_title(title)

    colorbar = fig.colorbar(
        im, ax=ax, shrink=0.8
    )

    colorbar.set_label(label)

    fig.tight_layout()

    fig.savefig(
        FIGURES / filename,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("[FIGURE]", filename)


# ============================================================
# WIND SPEED MAPS
# ============================================================

# Shared color limits for meaningful height comparisons.

vmax = max(
    np.nanmax(layers[f"wind_speed_{h}m"])
    for h in HEIGHTS
)

for height in HEIGHTS:

    create_map(
        layers[f"wind_speed_{height}m"],
        f"Sailung: Mean Wind Speed at {height} m",
        "Wind speed (m/s)",
        f"gwa_wind_speed_{height}m.png",
        cmap="turbo",
        vmin=0,
        vmax=vmax
    )

# ============================================================
# POWER DENSITY MAPS
# ============================================================

for height in [50, 100, 150]:

    create_map(
        layers[f"power_density_{height}m"],
        f"Sailung: Wind Power Density at {height} m",
        "Power density (W/m²)",
        f"gwa_power_density_{height}m.png",
        cmap="inferno",
        vmin=0,
        vmax=400
    )

# ============================================================
# SHEAR MAP
# ============================================================

v50 = layers["wind_speed_50m"]
v100 = layers["wind_speed_100m"]

valid = (
    np.isfinite(v50)
    & np.isfinite(v100)
    & (v50 >= 0.5)
    & (v100 >= 0.5)
)

shear = np.full(v50.shape, np.nan)

shear[valid] = (
    np.log(v100[valid] / v50[valid])
    / np.log(2)
)

create_map(
    shear,
    "Sailung: Effective Wind Shear (50–100 m)",
    "Effective shear exponent",
    "gwa_wind_shear_50_100m.png",
    cmap="coolwarm",
    vmin=-0.5,
    vmax=0.5
)

# ============================================================
# CANDIDATE RESOURCE MAP
# ============================================================

fig, ax = plt.subplots(figsize=(12, 8))

im = ax.imshow(
    layers["wind_speed_100m"],
    extent=extent,
    origin="upper",
    cmap="viridis",
    aspect=aspect
)

if not candidates.empty:

    ax.scatter(
        candidates["longitude"],
        candidates["latitude"],
        color="red",
        s=20,
        edgecolor="white",
        linewidth=0.4,
        label="Resource candidate pixels"
    )

add_locations(ax)

ax.set_xlabel("Longitude (°E)")
ax.set_ylabel("Latitude (°N)")
ax.set_title("Sailung: Preliminary Wind Resource Screening")

fig.colorbar(
    im, ax=ax,
    label="Mean wind speed at 100 m (m/s)"
)

fig.tight_layout()

fig.savefig(
    FIGURES / "gwa_candidate_locations.png",
    bbox_inches="tight"
)

plt.close(fig)

# ============================================================
# SPATIAL WIND DISTRIBUTIONS
# ============================================================

fig, ax = plt.subplots(figsize=(10, 6))

for height in HEIGHTS:

    ax.hist(
        df[f"wind_speed_{height}m"],
        bins=np.linspace(0, 7, 71),
        density=True,
        histtype="step",
        linewidth=1.8,
        label=f"{height} m"
    )

ax.set_xlabel("Climatological mean wind speed (m/s)")
ax.set_ylabel("Spatial probability density")
ax.set_title("Spatial Wind Speed Distributions")
ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(
    FIGURES / "gwa_spatial_wind_distribution.png"
)

plt.close(fig)

# ============================================================
# WIND SPEED VS POWER DENSITY
# ============================================================

fig, ax = plt.subplots(figsize=(10, 6))

ax.scatter(
    df["wind_speed_100m"],
    df["power_density_100m"],
    s=5,
    alpha=0.25
)

ax.set_xlabel("Mean wind speed at 100 m (m/s)")
ax.set_ylabel("Mean power density at 100 m (W/m²)")
ax.set_title("Spatial Wind Speed–Power Density Relationship")
ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(
    FIGURES / "gwa_wind_speed_vs_power_density.png"
)

plt.close(fig)

# ============================================================
# SAVE PROCESSED DATA
# ============================================================

df.to_csv(
    PROCESSED / "sailung_gwa_spatial.csv",
    index=False
)

df.to_parquet(
    PROCESSED / "sailung_gwa_spatial.parquet",
    index=False
)

metadata = {
    "source": "Global Wind Atlas V4",
    "crs": "EPSG:4326",
    "bounds": [west, south, east, north],
    "valid_pixels": len(df),
    "candidate_pixels": len(candidates),
    "candidate_criteria": {
        "minimum_wind_speed_100m_ms": 5.0,
        "minimum_power_density_100m_wm2": 100.0
    },
    "summit_coordinates": [
        SUMMIT_LAT, SUMMIT_LON
    ],
    "limitations": [
        "Modelled climatological wind resources",
        "Summit coordinates are provisional",
        "Reference climatological period not yet verified",
        "No terrain slope or land-use exclusions",
        "No measured wind validation",
        "Candidate pixels are not confirmed turbine sites"
    ]
}

with open(
    RESULTS / "gwa_analysis_metadata.json", "w"
) as f:

    json.dump(metadata, f, indent=4)

print("\n" + "=" * 75)
print("GWA SPATIAL ANALYSIS COMPLETED")
print("=" * 75)

print("Processed dataset shape:", df.shape)
print("Candidate resource pixels:", len(candidates))
print("Maximum wind speed at 100 m:",
      df["wind_speed_100m"].max())

print("Maximum power density at 100 m:",
      df["power_density_100m"].max())

print("12 scientific figures generated.")
print("Results:", RESULTS.resolve())
print("Figures:", FIGURES.resolve())
