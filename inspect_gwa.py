from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

from rasterio.warp import transform, transform_bounds
from rasterio.windows import from_bounds

DATA_DIR = Path("data/raw/gwa")
RESULTS = Path("results")
RESULTS.mkdir(exist_ok=True)

LOCATIONS = {
    "Original NASA study point": (27.58296, 86.06058),
    "Proposed Sailung summit": (27.5616, 85.9743),
    "ERA5 grid G2": (27.50, 86.00)
}

WEST = 85.75
SOUTH = 27.50
EAST = 86.25
NORTH = 27.75

records = []

print("=" * 75)
print("GLOBAL WIND ATLAS V4 DATA INSPECTION")
print("=" * 75)

for path in sorted(DATA_DIR.glob("*.tif")):

    print("\n" + "=" * 75)
    print("DATASET:", path.name)
    print("=" * 75)

    with rasterio.open(path) as src:

        print("CRS:", src.crs)
        print("Dimensions:", src.width, src.height)
        print("Resolution:", src.res)
        print("Bounds:", src.bounds)
        print("Data type:", src.dtypes)
        print("NoData:", src.nodata)
        print("Units:", src.units)
        print("Scale:", src.scales)
        print("Offset:", src.offsets)
        print("Metadata:", src.tags())

        scale = src.scales[0]
        offset = src.offsets[0]

        record = {
            "dataset": path.stem,
            "crs": str(src.crs),
            "width": src.width,
            "height": src.height,
            "resolution_x": src.res[0],
            "resolution_y": src.res[1]
        }

        print("\nPOINT EXTRACTION")

        for name, (lat, lon) in LOCATIONS.items():

            x, y = transform(
                "EPSG:4326",
                src.crs,
                [lon],
                [lat]
            )

            row, col = src.index(x[0], y[0])

            if 0 <= row < src.height and 0 <= col < src.width:

                value = next(
                    src.sample(
                        [(x[0], y[0])],
                        masked=True
                    )
                )[0]

                if np.ma.is_masked(value):
                    value = np.nan
                else:
                    value = float(value) * scale + offset

            else:
                value = np.nan

            record[name] = value

            print(f"{name:30s}: {value:.4f}")

        bounds = transform_bounds(
            "EPSG:4326",
            src.crs,
            WEST,
            SOUTH,
            EAST,
            NORTH
        )

        window = from_bounds(
            *bounds,
            transform=src.transform
        )

        data = src.read(
            1,
            window=window,
            masked=True
        ).astype("float64")

        values = data.compressed()
        values = values * scale + offset
        values = values[np.isfinite(values)]

        if len(values) == 0:
            print("No valid regional pixels.")
            records.append(record)
            continue

        print("\nREGIONAL STATISTICS")

        statistics = {
            "valid_pixels": len(values),
            "minimum": np.min(values),
            "maximum": np.max(values),
            "mean": np.mean(values),
            "median": np.median(values),
            "std": np.std(values),
            "p90": np.percentile(values, 90),
            "p95": np.percentile(values, 95),
            "p99": np.percentile(values, 99)
        }

        for key, value in statistics.items():

            record[key] = value
            print(f"{key:20s}: {value:.4f}")

        if path.stem.startswith("wind_speed"):

            print("\nSPATIAL WIND SPEED EXCEEDANCE")

            for threshold in [3, 4, 5, 6, 7, 8]:

                percentage = (
                    100 * np.mean(values >= threshold)
                )

                record[f"pixels_above_{threshold}ms_percent"] = (
                    percentage
                )

                print(
                    f"Wind >= {threshold} m/s: "
                    f"{percentage:.3f}%"
                )

        records.append(record)

summary = pd.DataFrame(records)

output = RESULTS / "gwa_inspection_summary.csv"

summary.to_csv(output, index=False)

print("\n" + "=" * 75)
print("GLOBAL WIND ATLAS SUMMARY")
print("=" * 75)

columns = [
    "dataset",
    "Original NASA study point",
    "Proposed Sailung summit",
    "ERA5 grid G2",
    "mean",
    "maximum"
]

print(
    summary[columns].round(4).to_string(index=False)
)

print("\nSaved:", output)
print("DATA INSPECTION COMPLETED")
