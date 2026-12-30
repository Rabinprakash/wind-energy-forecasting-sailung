"""
Copernicus GLO-30 DEM Downloader
Sailung, Dolakha, Nepal

Author: Rabin Prakash Dahal
"""

from pathlib import Path
import json
import time

import requests
import numpy as np
import rasterio

from rasterio.warp import transform

OUTPUT = Path("data/raw/dem")
OUTPUT.mkdir(parents=True, exist_ok=True)

BASE_URL = "https://copernicus-dem-30m.s3.amazonaws.com"

TILES = [
    "Copernicus_DSM_COG_10_N27_00_E085_00_DEM",
    "Copernicus_DSM_COG_10_N27_00_E086_00_DEM"
]

LOCATIONS = {
    "NASA study point": (27.58296, 86.06058),
    "Proposed summit": (27.5616, 85.9743),
    "ERA5 G2": (27.50, 86.00),
    "Maximum wind speed": (27.5075, 85.7600),
    "Maximum power density": (27.5750, 85.7550)
}


def validate_dem(path):

    with rasterio.open(path) as src:

        if src.crs is None:
            raise ValueError("Missing CRS")

        if src.count != 1:
            raise ValueError("Unexpected band count")

        data = src.read(1, masked=True)
        values = data.compressed()
        values = values[np.isfinite(values)]

        if len(values) == 0:
            raise ValueError("No valid elevation data")

        metadata = {
            "filename": path.name,
            "crs": str(src.crs),
            "width": src.width,
            "height": src.height,
            "resolution": list(src.res),
            "bounds": list(src.bounds),
            "nodata": src.nodata,
            "minimum_elevation_m": float(values.min()),
            "maximum_elevation_m": float(values.max()),
            "mean_elevation_m": float(values.mean()),
            "valid_pixels": int(len(values))
        }

        print("Raster validation: PASSED")
        print("CRS:", src.crs)
        print("Dimensions:", src.width, src.height)
        print("Resolution:", src.res)
        print("Minimum elevation:", values.min())
        print("Maximum elevation:", values.max())

        return metadata


def download_tile(tile):

    url = f"{BASE_URL}/{tile}/{tile}.tif"

    target = OUTPUT / f"{tile}.tif"
    temporary = OUTPUT / f"{tile}.partial.tif"

    print("\n" + "=" * 70)
    print("DEM TILE:", tile)
    print("URL:", url)
    print("=" * 70)

    if target.exists():

        print("Existing file found.")

        metadata = validate_dem(target)
        metadata["source_url"] = url

        return metadata

    for attempt in range(1, 4):

        try:

            with requests.get(
                url,
                stream=True,
                timeout=(30, 300)
            ) as response:

                response.raise_for_status()

                total = int(
                    response.headers.get("Content-Length", 0)
                )

                downloaded = 0

                with temporary.open("wb") as file:

                    for chunk in response.iter_content(
                        chunk_size=1024 * 1024
                    ):

                        if not chunk:
                            continue

                        file.write(chunk)
                        downloaded += len(chunk)

                        if total > 0:

                            percentage = 100 * downloaded / total

                            print(
                                f"\rDownloaded: {percentage:.1f}%",
                                end="",
                                flush=True
                            )

                        else:

                            print(
                                f"\rDownloaded: "
                                f"{downloaded / 1024**2:.2f} MB",
                                end="",
                                flush=True
                            )

            print()

            metadata = validate_dem(temporary)

            temporary.replace(target)

            metadata["filename"] = target.name
            metadata["source_url"] = url

            print("Saved:", target)

            print(
                f"File size: "
                f"{target.stat().st_size / 1024**2:.2f} MB"
            )

            return metadata

        except Exception as error:

            print(f"\nAttempt {attempt} failed:", error)

            temporary.unlink(missing_ok=True)

            if attempt == 3:
                raise

            time.sleep(5 * attempt)


print("=" * 70)
print("COPERNICUS GLO-30 DEM DOWNLOAD")
print("=" * 70)

successful = {}
failed = {}

for tile in TILES:

    try:

        successful[tile] = download_tile(tile)

    except Exception as error:

        failed[tile] = str(error)

# ============================================================
# EXTRACT ELEVATION AT REFERENCE LOCATIONS
# ============================================================

print("\n" + "=" * 70)
print("REFERENCE LOCATION ELEVATIONS")
print("=" * 70)

elevations = {}

for name, (lat, lon) in LOCATIONS.items():

    elevation = None

    for tile in successful:

        path = OUTPUT / f"{tile}.tif"

        with rasterio.open(path) as src:

            x, y = transform(
                "EPSG:4326",
                src.crs,
                [lon],
                [lat]
            )

            row, col = src.index(x[0], y[0])

            if not (
                0 <= row < src.height
                and 0 <= col < src.width
            ):
                continue

            value = next(
                src.sample(
                    [(x[0], y[0])],
                    masked=True
                )
            )[0]

            if not np.ma.is_masked(value):

                value = (
                    float(value) * src.scales[0]
                    + src.offsets[0]
                )

                if np.isfinite(value):
                    elevation = value
                    break

    elevations[name] = {
        "latitude": lat,
        "longitude": lon,
        "elevation_m": elevation
    }

    if elevation is not None:

        print(f"{name:30s}: {elevation:.2f} m")

    else:

        print(f"{name:30s}: No valid elevation")

# ============================================================
# SAVE REPORT
# ============================================================

report = {
    "source": "Copernicus GLO-30 DEM",
    "successful": successful,
    "failed": failed,
    "reference_elevations": elevations
}

report_path = OUTPUT / "dem_download_report.json"

report_path.write_text(
    json.dumps(report, indent=4)
)

print("\n" + "=" * 70)
print("DEM DOWNLOAD SUMMARY")
print("=" * 70)

print("Successful:", len(successful))
print("Failed:", len(failed))
print("Report:", report_path)

if failed:
    raise SystemExit(1)

print("DEM DOWNLOAD COMPLETED")
