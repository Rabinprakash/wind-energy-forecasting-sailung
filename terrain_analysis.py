"""
Terrain Physics and Wind Resource Integration
Sailung, Dolakha, Nepal

Author: Rabin Prakash Dahal
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
import rasterio
import matplotlib.pyplot as plt

from rasterio.merge import merge
from rasterio.warp import (
    reproject,
    calculate_default_transform,
    Resampling
)
from rasterio.transform import array_bounds
from scipy.ndimage import (
    uniform_filter,
    maximum_filter,
    minimum_filter,
    convolve,
    label
)
from scipy.stats import pearsonr, spearmanr

# ============================================================
# CONFIGURATION
# ============================================================

RAW = Path("data/raw/dem")
PROCESSED = Path("data/processed/dem")
GWA = Path("data/processed/gwa")
RESULTS = Path("results")
FIGURES = Path("figures")

for directory in [PROCESSED, RESULTS, FIGURES]:
    directory.mkdir(parents=True, exist_ok=True)

WEST, SOUTH = 85.75, 27.50
EAST, NORTH = 86.25, 27.75

TARGET_CRS = "EPSG:32645"
RESOLUTION = 30

MAX_MEAN_SLOPE = 15.0
MIN_WIND_SPEED = 5.0
MIN_POWER_DENSITY = 100.0

SUMMIT_LAT = 27.5616
SUMMIT_LON = 85.9743

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "font.size": 11
})

print("=" * 75)
print("TERRAIN PHYSICS AND WIND RESOURCE INTEGRATION")
print("=" * 75)

# ============================================================
# MERGE AND CLIP DEM
# ============================================================

files = sorted(RAW.glob("Copernicus*.tif"))

if len(files) != 2:
    raise ValueError("Expected two Copernicus DEM tiles.")

sources = [rasterio.open(path) for path in files]

# Add a buffer to reduce terrain derivative edge effects.
buffer = 0.02

try:

    mosaic, geographic_transform = merge(
        sources,
        bounds=(
            WEST - buffer,
            SOUTH - buffer,
            EAST + buffer,
            NORTH + buffer
        ),
        nodata=np.nan,
        dtype="float32"
    )

    geographic_crs = sources[0].crs

finally:

    for src in sources:
        src.close()

dem_geographic = mosaic[0]

print("\nDEM mosaic shape:", dem_geographic.shape)

# ============================================================
# REPROJECT TO METRIC COORDINATES
# ============================================================

bounds = array_bounds(
    *dem_geographic.shape,
    geographic_transform
)

utm_transform, width, height = calculate_default_transform(
    geographic_crs,
    TARGET_CRS,
    dem_geographic.shape[1],
    dem_geographic.shape[0],
    *bounds,
    resolution=RESOLUTION
)

dem = np.full(
    (height, width),
    np.nan,
    dtype=np.float32
)

reproject(
    source=dem_geographic,
    destination=dem,
    src_transform=geographic_transform,
    src_crs=geographic_crs,
    src_nodata=np.nan,
    dst_transform=utm_transform,
    dst_crs=TARGET_CRS,
    dst_nodata=np.nan,
    resampling=Resampling.bilinear
)

print("Projected DEM shape:", dem.shape)
print("Projected CRS:", TARGET_CRS)
print("Resolution:", RESOLUTION, "m")

# ============================================================
# TERRAIN SLOPE AND ASPECT
# ============================================================

dz_dsouth, dz_dx = np.gradient(
    dem,
    RESOLUTION,
    RESOLUTION
)

dz_dnorth = -dz_dsouth

slope_rad = np.arctan(
    np.sqrt(dz_dx**2 + dz_dnorth**2)
)

slope = np.degrees(slope_rad)

# Downslope direction, clockwise from geographic grid north.

aspect = (
    np.degrees(
        np.arctan2(-dz_dx, -dz_dnorth)
    ) + 360
) % 360

aspect[slope < 0.1] = np.nan

# ============================================================
# TERRAIN RUGGEDNESS INDEX
# Riley-style TRI using eight neighboring pixels.
# ============================================================

tri_squared = np.zeros_like(dem)

padded = np.pad(
    dem,
    1,
    mode="constant",
    constant_values=np.nan
)

for i in range(3):

    for j in range(3):

        if i == 1 and j == 1:
            continue

        neighbor = padded[
            i:i + height,
            j:j + width
        ]

        tri_squared += (neighbor - dem)**2

tri = np.sqrt(tri_squared)

# ============================================================
# TOPOGRAPHIC POSITION INDEX
# ============================================================

def neighborhood_mean(data, size):

    valid = np.isfinite(data)

    numerator = uniform_filter(
        np.where(valid, data, 0.0),
        size=size,
        mode="constant",
        cval=0
    )

    denominator = uniform_filter(
        valid.astype(np.float32),
        size=size,
        mode="constant",
        cval=0
    )

    result = np.full_like(data, np.nan)

    np.divide(
        numerator,
        denominator,
        out=result,
        where=denominator > 0.99
    )

    return result


# Square neighborhoods approximately 330 m and 990 m wide.

tpi_330m = dem - neighborhood_mean(dem, 11)
tpi_990m = dem - neighborhood_mean(dem, 33)

# ============================================================
# LOCAL RELIEF
# ============================================================

local_max = maximum_filter(
    np.where(np.isfinite(dem), dem, -np.inf),
    size=33
)

local_min = minimum_filter(
    np.where(np.isfinite(dem), dem, np.inf),
    size=33
)

relief = local_max - local_min

relief[~np.isfinite(dem)] = np.nan
relief[~np.isfinite(relief)] = np.nan

# ============================================================
# HILLSHADE
# ============================================================

azimuth = np.radians(315)
altitude = np.radians(45)

aspect_rad = np.radians(aspect)

illumination = (
    np.sin(altitude) * np.cos(slope_rad)
    + np.cos(altitude) * np.sin(slope_rad)
    * np.cos(azimuth - aspect_rad)
)

hillshade = np.clip(illumination, 0, 1)

hillshade[slope < 0.1] = np.sin(altitude)

# ============================================================
# STANDARD ATMOSPHERE
# ============================================================

T0 = 288.15
P0 = 101325.0
L = 0.0065
G = 9.80665
RD = 287.05

temperature_isa = T0 - L * dem

pressure_isa = P0 * (
    temperature_isa / T0
)**(G / (RD * L))

density_isa = pressure_isa / (
    RD * temperature_isa
)

# ============================================================
# SAVE TERRAIN RASTERS
# ============================================================

terrain_layers = {
    "elevation_m": dem,
    "slope_deg": slope,
    "aspect_deg": aspect,
    "tri_m": tri,
    "tpi_330m": tpi_330m,
    "tpi_990m": tpi_990m,
    "local_relief_990m": relief,
    "hillshade": hillshade,
    "isa_air_density": density_isa
}

profile = {
    "driver": "GTiff",
    "height": height,
    "width": width,
    "count": 1,
    "dtype": "float32",
    "crs": TARGET_CRS,
    "transform": utm_transform,
    "nodata": np.nan,
    "compress": "deflate"
}

for name, data in terrain_layers.items():

    output = PROCESSED / f"sailung_{name}.tif"

    with rasterio.open(output, "w", **profile) as dst:

        dst.write(data.astype(np.float32), 1)

    print("[TERRAIN]", output.name)

# ============================================================
# ALIGN TERRAIN WITH GLOBAL WIND ATLAS
# ============================================================

with rasterio.open(
    GWA / "sailung_wind_speed_100m.tif"
) as src:

    gwa_shape = src.shape
    gwa_transform = src.transform
    gwa_crs = src.crs

    wind = src.read(1).astype(np.float64)

with rasterio.open(
    GWA / "sailung_power_density_100m.tif"
) as src:

    wpd = src.read(1).astype(np.float64)

aligned = {}


def align_to_gwa(data, method=Resampling.average):

    output = np.full(
        gwa_shape,
        np.nan,
        dtype=np.float32
    )

    reproject(
        source=data.astype(np.float32),
        destination=output,
        src_transform=utm_transform,
        src_crs=TARGET_CRS,
        src_nodata=np.nan,
        dst_transform=gwa_transform,
        dst_crs=gwa_crs,
        dst_nodata=np.nan,
        resampling=method
    )

    return output


for name, data in terrain_layers.items():

    # Aspect is circular and cannot be averaged directly.
    if name == "aspect_deg":
        continue

    aligned[name] = align_to_gwa(data)

# Circular mean aspect.

aspect_sin = align_to_gwa(
    np.sin(np.radians(aspect))
)

aspect_cos = align_to_gwa(
    np.cos(np.radians(aspect))
)

aspect_strength = np.hypot(
    aspect_sin, aspect_cos
)

aligned["aspect_deg"] = (
    np.degrees(
        np.arctan2(aspect_sin, aspect_cos)
    ) + 360
) % 360

aligned["aspect_deg"][
    aspect_strength < 0.1
] = np.nan

aligned["aspect_concentration"] = aspect_strength

# Fraction of fine-resolution terrain with slope <= 15°.

gentle_slope = np.where(
    np.isfinite(slope),
    (slope <= MAX_MEAN_SLOPE).astype(np.float32),
    np.nan
)

aligned["gentle_slope_fraction"] = align_to_gwa(
    gentle_slope
)

# ============================================================
# CREATE INTEGRATED SPATIAL DATASET
# ============================================================

df = pd.read_parquet(
    GWA / "sailung_gwa_spatial.parquet"
)

rows, cols = rasterio.transform.rowcol(
    gwa_transform,
    df["longitude"].to_numpy(),
    df["latitude"].to_numpy()
)

rows = np.asarray(rows)
cols = np.asarray(cols)

if (
    np.any(rows < 0)
    or np.any(cols < 0)
    or np.any(rows >= gwa_shape[0])
    or np.any(cols >= gwa_shape[1])
):
    raise ValueError("Spatial coordinate alignment failed.")

for name, data in aligned.items():

    df[name] = data[rows, cols]

df["isa_density_reduction_percent"] = (
    100 * (1 - df["isa_air_density"] / 1.225)
)

print("\nIntegrated dataset shape:", df.shape)

print("\nTERRAIN DATA QUALITY")

for name in aligned:

    print(
        f"{name:28s} Missing: "
        f"{df[name].isna().sum()}"
    )

# ============================================================
# TERRAIN STATISTICS
# ============================================================

terrain_columns = [
    "elevation_m",
    "slope_deg",
    "tri_m",
    "tpi_330m",
    "tpi_990m",
    "local_relief_990m",
    "isa_air_density",
    "gentle_slope_fraction"
]

terrain_summary = df[
    terrain_columns
].describe().T

terrain_summary.to_csv(
    RESULTS / "terrain_statistics.csv"
)

print("\nREGIONAL TERRAIN STATISTICS")

print(
    terrain_summary.round(3).to_string()
)

# ============================================================
# TERRAIN-WIND CORRELATIONS
# ============================================================

correlations = []

for feature in terrain_columns:

    for target in [
        "wind_speed_100m",
        "power_density_100m"
    ]:

        valid = df[
            [feature, target]
        ].dropna()

        if (
            len(valid) < 3
            or valid[feature].nunique() < 2
            or valid[target].nunique() < 2
        ):
            continue

        correlations.append({
            "terrain_feature": feature,
            "wind_variable": target,
            "valid_pixels": len(valid),
            "pearson_r": pearsonr(
                valid[feature],
                valid[target]
            )[0],
            "spearman_r": spearmanr(
                valid[feature],
                valid[target]
            )[0]
        })

correlation_df = pd.DataFrame(correlations)

correlation_df.to_csv(
    RESULTS / "terrain_wind_correlations.csv",
    index=False
)

print("\nTERRAIN-WIND CORRELATIONS")

print(
    correlation_df.round(4).to_string(index=False)
)

# ============================================================
# ELEVATION-BASED WIND ANALYSIS
# ============================================================

df["elevation_band"] = pd.cut(
    df["elevation_m"],
    bins=np.arange(0, 6001, 500)
)

elevation_summary = df.groupby(
    "elevation_band",
    observed=True
).agg(
    valid_pixels=("elevation_m", "count"),
    mean_elevation_m=("elevation_m", "mean"),
    mean_wind_speed=("wind_speed_100m", "mean"),
    maximum_wind_speed=("wind_speed_100m", "max"),
    mean_power_density=("power_density_100m", "mean"),
    mean_slope_deg=("slope_deg", "mean")
).reset_index()

elevation_summary.to_csv(
    RESULTS / "wind_resource_by_elevation.csv",
    index=False
)

print("\nWIND RESOURCE BY ELEVATION")

print(
    elevation_summary.round(3).to_string(index=False)
)

# ============================================================
# PRELIMINARY TERRAIN SCREENING
# ============================================================

df["resource_candidate"] = (
    (df["wind_speed_100m"] >= MIN_WIND_SPEED)
    & (df["power_density_100m"] >= MIN_POWER_DENSITY)
)

df["terrain_candidate"] = (
    df["resource_candidate"]
    & (df["slope_deg"] <= MAX_MEAN_SLOPE)
)

candidate_mask = np.zeros(
    gwa_shape,
    dtype=bool
)

candidate_mask[rows, cols] = (
    df["terrain_candidate"].to_numpy()
)

# Group adjacent candidate pixels into resource zones.

cluster_map, cluster_count = label(
    candidate_mask,
    structure=np.ones((3, 3), dtype=int)
)

df["candidate_cluster"] = cluster_map[rows, cols]

candidate_columns = [
    "latitude",
    "longitude",
    "distance_to_summit_km",
    "elevation_m",
    "slope_deg",
    "aspect_deg",
    "tri_m",
    "tpi_990m",
    "gentle_slope_fraction",
    "wind_speed_100m",
    "power_density_100m",
    "isa_air_density",
    "terrain_candidate",
    "candidate_cluster"
]

resource_candidates = df.loc[
    df["resource_candidate"],
    candidate_columns
].sort_values(
    "power_density_100m",
    ascending=False
)

terrain_candidates = resource_candidates[
    resource_candidates["terrain_candidate"]
]

resource_candidates.to_csv(
    RESULTS / "resource_candidates_with_terrain.csv",
    index=False
)

terrain_candidates.to_csv(
    RESULTS / "terrain_filtered_candidates.csv",
    index=False
)

print("\nRESOURCE CANDIDATES WITH TERRAIN")

print(
    resource_candidates.round(3).to_string(index=False)
)

# ============================================================
# SLOPE THRESHOLD SENSITIVITY
# ============================================================

sensitivity = []

for threshold in [5, 10, 15, 20, 25, 30, 40]:

    subset = df[
        df["resource_candidate"]
        & (df["slope_deg"] <= threshold)
    ]

    sensitivity.append({
        "maximum_mean_slope_deg": threshold,
        "remaining_candidate_pixels": len(subset)
    })

sensitivity = pd.DataFrame(sensitivity)

sensitivity.to_csv(
    RESULTS / "terrain_screening_sensitivity.csv",
    index=False
)

print("\nSLOPE SCREENING SENSITIVITY")
print(sensitivity.to_string(index=False))

# ============================================================
# MAP CONFIGURATION
# ============================================================

west, south, east, north = array_bounds(
    *gwa_shape,
    gwa_transform
)

extent = [west, east, south, north]

aspect_ratio = 1 / np.cos(
    np.radians((south + north) / 2)
)

figure_count = 0


def save_figure(fig, filename):

    global figure_count

    fig.tight_layout()

    fig.savefig(
        FIGURES / filename,
        bbox_inches="tight"
    )

    plt.close(fig)

    figure_count += 1

    print("[FIGURE]", filename)


def terrain_map(data, title, unit, filename,
                cmap="terrain", vmin=None, vmax=None):

    fig, ax = plt.subplots(figsize=(12, 8))

    im = ax.imshow(
        data,
        extent=extent,
        origin="upper",
        aspect=aspect_ratio,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax
    )

    ax.scatter(
        SUMMIT_LON,
        SUMMIT_LAT,
        marker="*",
        s=140,
        color="white",
        edgecolor="black",
        label="Proposed summit"
    )

    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_title(title)

    ax.legend(loc="upper right")

    fig.colorbar(
        im,
        ax=ax,
        label=unit,
        shrink=0.8
    )

    save_figure(fig, filename)


# ============================================================
# TERRAIN MAPS
# ============================================================

terrain_map(
    aligned["elevation_m"],
    "Sailung: Mean Terrain Elevation",
    "Elevation (m)",
    "terrain_elevation.png"
)

terrain_map(
    aligned["slope_deg"],
    "Sailung: Mean Terrain Slope",
    "Slope (degrees)",
    "terrain_slope.png",
    cmap="magma",
    vmin=0
)

terrain_map(
    aligned["aspect_deg"],
    "Sailung: Mean Terrain Aspect",
    "Aspect (degrees)",
    "terrain_aspect.png",
    cmap="twilight",
    vmin=0,
    vmax=360
)

terrain_map(
    aligned["tri_m"],
    "Sailung: Terrain Ruggedness",
    "TRI (m)",
    "terrain_ruggedness.png",
    cmap="inferno"
)

terrain_map(
    aligned["tpi_990m"],
    "Sailung: Topographic Position Index",
    "TPI (m)",
    "terrain_tpi.png",
    cmap="coolwarm",
    vmin=-200,
    vmax=200
)

terrain_map(
    aligned["local_relief_990m"],
    "Sailung: Local Terrain Relief",
    "Local relief (m)",
    "terrain_local_relief.png",
    cmap="viridis"
)

terrain_map(
    aligned["isa_air_density"],
    "Sailung: Standard Atmosphere Air Density",
    "ISA density (kg/m³)",
    "terrain_air_density.png",
    cmap="viridis"
)

terrain_map(
    aligned["hillshade"],
    "Sailung: Terrain Hillshade",
    "Relative illumination",
    "terrain_hillshade.png",
    cmap="gray",
    vmin=0,
    vmax=1
)

# ============================================================
# WIND AND ELEVATION RELATIONSHIP
# ============================================================

fig, ax = plt.subplots(figsize=(10, 6))

im = ax.hexbin(
    df["elevation_m"],
    df["wind_speed_100m"],
    gridsize=45,
    mincnt=1,
    bins="log",
    cmap="viridis"
)

ax.set_xlabel("Mean terrain elevation (m)")
ax.set_ylabel("Mean wind speed at 100 m (m/s)")
ax.set_title("Elevation–Wind Speed Relationship")

fig.colorbar(im, ax=ax, label="Pixel count")

save_figure(
    fig,
    "terrain_elevation_vs_wind_speed.png"
)

# ============================================================
# SLOPE AND POWER DENSITY
# ============================================================

fig, ax = plt.subplots(figsize=(10, 6))

ax.scatter(
    df["slope_deg"],
    df["power_density_100m"],
    s=5,
    alpha=0.25
)

ax.set_xlabel("Mean terrain slope (degrees)")
ax.set_ylabel("Wind power density (W/m²)")
ax.set_title("Terrain Slope–Wind Power Density Relationship")
ax.grid(alpha=0.2)

save_figure(
    fig,
    "terrain_slope_vs_power_density.png"
)

# ============================================================
# TERRAIN-FILTERED CANDIDATE MAP
# ============================================================

fig, ax = plt.subplots(figsize=(12, 8))

im = ax.imshow(
    aligned["elevation_m"],
    extent=extent,
    origin="upper",
    cmap="terrain",
    aspect=aspect_ratio
)

ax.scatter(
    resource_candidates["longitude"],
    resource_candidates["latitude"],
    marker="x",
    color="red",
    s=45,
    label="Resource candidates"
)

if not terrain_candidates.empty:

    ax.scatter(
        terrain_candidates["longitude"],
        terrain_candidates["latitude"],
        color="lime",
        edgecolor="black",
        s=55,
        label="Terrain-filtered candidates"
    )

ax.scatter(
    SUMMIT_LON,
    SUMMIT_LAT,
    marker="*",
    s=160,
    color="white",
    edgecolor="black",
    label="Proposed summit"
)

ax.set_xlabel("Longitude (°E)")
ax.set_ylabel("Latitude (°N)")
ax.set_title("Preliminary Terrain-Based Wind Site Screening")
ax.legend(loc="upper right")

fig.colorbar(im, ax=ax, label="Elevation (m)")

save_figure(
    fig,
    "terrain_candidate_locations.png"
)

# ============================================================
# SLOPE SENSITIVITY FIGURE
# ============================================================

fig, ax = plt.subplots(figsize=(10, 6))

ax.plot(
    sensitivity["maximum_mean_slope_deg"],
    sensitivity["remaining_candidate_pixels"],
    marker="o",
    linewidth=2
)

ax.set_xlabel("Maximum allowed mean slope (degrees)")
ax.set_ylabel("Remaining candidate pixels")
ax.set_title("Sensitivity to Terrain Slope Threshold")
ax.grid(alpha=0.3)

save_figure(
    fig,
    "terrain_screening_sensitivity.png"
)

# ============================================================
# SAVE INTEGRATED DATASET
# ============================================================

df["elevation_band"] = df[
    "elevation_band"
].astype(str)

df.to_csv(
    PROCESSED / "sailung_wind_terrain.csv",
    index=False
)

df.to_parquet(
    PROCESSED / "sailung_wind_terrain.parquet",
    index=False
)

metadata = {
    "terrain_source": "Copernicus GLO-30 DSM",
    "wind_source": "Global Wind Atlas V4",
    "terrain_resolution_m": RESOLUTION,
    "terrain_crs": TARGET_CRS,
    "integrated_crs": str(gwa_crs),
    "spatial_pixels": len(df),
    "resource_candidates": len(resource_candidates),
    "terrain_candidates": len(terrain_candidates),
    "candidate_clusters": int(cluster_count),
    "screening_thresholds": {
        "wind_speed_ms": MIN_WIND_SPEED,
        "power_density_wm2": MIN_POWER_DENSITY,
        "maximum_mean_slope_deg": MAX_MEAN_SLOPE
    },
    "limitations": [
        "DEM is a digital surface model",
        "ISA density is theoretical",
        "GWA power density retained without correction",
        "Terrain values aggregated to GWA pixels",
        "Slope threshold is exploratory",
        "Spatial correlations are descriptive",
        "No road or grid connectivity analysis",
        "No environmental or land ownership exclusions",
        "No geotechnical investigation",
        "No measured wind validation"
    ]
}

with open(
    RESULTS / "terrain_analysis_metadata.json", "w"
) as f:

    json.dump(metadata, f, indent=4)

print("\n" + "=" * 75)
print("TERRAIN ANALYSIS COMPLETED")
print("=" * 75)

print("Integrated spatial dataset:", df.shape)
print("Resource candidates:", len(resource_candidates))
print("Terrain-filtered candidates:", len(terrain_candidates))
print("Distinct candidate clusters:", cluster_count)
print("Scientific figures generated:", figure_count)

print("Processed data:", PROCESSED.resolve())
print("Results:", RESULTS.resolve())
print("Figures:", FIGURES.resolve())
