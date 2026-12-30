"""
Global Wind Atlas GIS Data Downloader

Project: Wind Energy Forecasting and Resource Assessment
Location: Sailung, Dolakha, Nepal
Author: Rabin Prakash Dahal
"""

from pathlib import Path
import argparse
import time
import json

import requests
import rasterio
from rasterio.warp import transform


BASE = Path(__file__).resolve().parent

OUTPUT = BASE / "data" / "raw" / "gwa"
OUTPUT.mkdir(parents=True, exist_ok=True)

API = "https://globalwindatlas.info/api/gis/country"
COUNTRY = "NPL"

LATITUDE = 27.5616
LONGITUDE = 85.9743

DATASETS = {
    "wind_speed_10m": "wind-speed/10",
    "wind_speed_50m": "wind-speed/50",
    "wind_speed_100m": "wind-speed/100",
    "wind_speed_150m": "wind-speed/150",
    "wind_speed_200m": "wind-speed/200",
    "power_density_50m": "power-density/50",
    "power_density_100m": "power-density/100",
    "power_density_150m": "power-density/150",
    "orography": "orography",
    "roughness_length": "roughness"
}

parser = argparse.ArgumentParser()

parser.add_argument(
    "--test",
    action="store_true"
)

args = parser.parse_args()


def validate_raster(path):

    with rasterio.open(path) as src:

        if src.crs is None:
            raise ValueError("Missing coordinate system.")

        x, y = transform(
            "EPSG:4326",
            src.crs,
            [LONGITUDE],
            [LATITUDE]
        )

        value = next(
            src.sample(
                [(x[0], y[0])],
                masked=True
            )
        )[0]

        metadata = {
            "filename": path.name,
            "crs": str(src.crs),
            "width": src.width,
            "height": src.height,
            "resolution": list(src.res),
            "bounds": list(src.bounds),
            "nodata": src.nodata,
            "summit_value": (
                None if getattr(value, "mask", False)
                else float(value)
            )
        }

        print("Raster validation: PASSED")
        print("CRS:", src.crs)
        print("Dimensions:", src.width, src.height)
        print("Resolution:", src.res)
        print("Summit value:", metadata["summit_value"])

        return metadata


def download_dataset(name, endpoint):

    url = f"{API}/{COUNTRY}/{endpoint}"

    target = OUTPUT / f"{name}.tif"
    temporary = OUTPUT / f"{name}.partial.tif"

    print("\n" + "=" * 65)
    print("DATASET:", name)
    print("URL:", url)
    print("=" * 65)

    if target.exists():

        print("Existing file found.")

        metadata = validate_raster(target)
        metadata["source_url"] = url

        return metadata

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

    metadata = validate_raster(temporary)

    temporary.replace(target)

    metadata["filename"] = target.name
    metadata["source_url"] = url

    print("Saved:", target)

    print(
        f"File size: "
        f"{target.stat().st_size / 1024**2:.2f} MB"
    )

    return metadata


print("=" * 65)
print("GLOBAL WIND ATLAS DATA DOWNLOAD")
print("=" * 65)

print("Country:", COUNTRY)
print("Location: Sailung, Nepal")

if args.test:

    selected = {
        "wind_speed_100m":
            DATASETS["wind_speed_100m"]
    }

else:

    selected = DATASETS

results = {}
failed = {}

for name, endpoint in selected.items():

    try:

        results[name] = download_dataset(
            name,
            endpoint
        )

    except Exception as error:

        failed[name] = str(error)

        print("DOWNLOAD FAILED:", error)

    time.sleep(3)


report = {
    "source": "Global Wind Atlas",
    "country": COUNTRY,
    "latitude": LATITUDE,
    "longitude": LONGITUDE,
    "successful": results,
    "failed": failed
}

report_path = OUTPUT / (
    "test_report.json"
    if args.test
    else "download_report.json"
)

report_path.write_text(
    json.dumps(report, indent=4)
)

print("\n" + "=" * 65)
print("GLOBAL WIND ATLAS DOWNLOAD SUMMARY")
print("=" * 65)

print("Successful:", len(results))
print("Failed:", len(failed))

for name in results:

    print("[OK]", name)

for name, error in failed.items():

    print("[FAILED]", name, error)

print("\nReport:", report_path)
