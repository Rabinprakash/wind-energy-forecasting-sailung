"""
ERA5 Regional Meteorological Data Download

Project: Wind Energy Forecasting and Resource Assessment
Location: Sailung, Dolakha, Nepal
Author: Rabin Prakash Dahal

Period: 2006-2025
Temporal resolution: Hourly
Spatial resolution: 0.25 degrees
"""

from pathlib import Path
import argparse
import json
import shutil
import tempfile
import zipfile

import cdsapi
import numpy as np
import pandas as pd
import xarray as xr


# ==================================================
# 1. CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

OUTPUT_DIR = BASE_DIR / "data" / "raw" / "era5"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DATASET = "reanalysis-era5-single-levels-timeseries"

START_YEAR = 2006
END_YEAR = 2025

SUMMIT_LATITUDE = 27.5616
SUMMIT_LONGITUDE = 85.9743

# North, West, South, East
AREA = [27.75, 85.75, 27.50, 86.25]

EXPECTED_LATITUDES = [27.50, 27.75]
EXPECTED_LONGITUDES = [85.75, 86.00, 86.25]

VARIABLES = [
    "100m_u_component_of_wind",
    "100m_v_component_of_wind",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "10m_wind_gust_since_previous_post_processing",
    "2m_dewpoint_temperature",
    "2m_temperature",
    "boundary_layer_height",
    "mean_sea_level_pressure",
    "surface_latent_heat_flux",
    "surface_pressure",
    "surface_sensible_heat_flux",
    "surface_solar_radiation_downwards",
    "total_cloud_cover",
    "total_precipitation",
    "total_sky_direct_solar_radiation_at_surface"
]

EXPECTED_VARIABLES = [
    "u100", "v100",
    "u10", "v10",
    "fg10", "d2m",
    "t2m", "blh",
    "msl", "slhf",
    "sp", "sshf",
    "ssrd", "tcc",
    "tp", "fdir"
]


# ==================================================
# 2. COMMAND-LINE ARGUMENTS
# ==================================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--start-year",
    type=int,
    default=START_YEAR
)

parser.add_argument(
    "--end-year",
    type=int,
    default=END_YEAR
)

args = parser.parse_args()

if not (
    START_YEAR <= args.start_year
    <= args.end_year <= END_YEAR
):
    raise ValueError("Invalid year range.")


# ==================================================
# 3. EXPECTED TIMESTAMPS
# ==================================================

def expected_times(year):

    return pd.date_range(
        start=f"{year}-01-01 00:00",
        end=f"{year}-12-31 23:00",
        freq="h",
        tz="UTC"
    )


# ==================================================
# 4. DATASET VALIDATION
# ==================================================

def validate_dataset(path, year):

    with xr.open_dataset(
        path,
        engine="netcdf4"
    ) as ds:

        required_coords = [
            "valid_time",
            "latitude",
            "longitude"
        ]

        for coordinate in required_coords:

            if coordinate not in ds.coords:
                raise ValueError(
                    f"Missing coordinate: {coordinate}"
                )

        missing_variables = [
            variable
            for variable in EXPECTED_VARIABLES
            if variable not in ds.data_vars
        ]

        if missing_variables:
            raise ValueError(
                f"Missing variables: {missing_variables}"
            )

        actual_times = pd.DatetimeIndex(
            pd.to_datetime(
                ds.valid_time.values,
                utc=True
            )
        )

        expected = expected_times(year)

        if not actual_times.equals(expected):
            raise ValueError(
                f"Invalid timestamps for {year}"
            )

        latitudes = np.sort(
            ds.latitude.values
        )

        longitudes = np.sort(
            ds.longitude.values
        )

        if (
            latitudes.shape != (2,)
            or not np.allclose(
                latitudes,
                EXPECTED_LATITUDES
            )
        ):
            raise ValueError(
                "Unexpected latitude coordinates."
            )

        if (
            longitudes.shape != (3,)
            or not np.allclose(
                longitudes,
                EXPECTED_LONGITUDES
            )
        ):
            raise ValueError(
                "Unexpected longitude coordinates."
            )

        missing_values = {}
        units = {}

        for variable in EXPECTED_VARIABLES:

            data = ds[variable]

            if set(data.dims) != {
                "valid_time",
                "latitude",
                "longitude"
            }:
                raise ValueError(
                    f"Unexpected dimensions: {variable}"
                )

            missing_values[variable] = int(
                (~np.isfinite(data.values)).sum()
            )

            units[variable] = data.attrs.get(
                "units",
                "Unknown"
            )

        summary = {
            "year": year,
            "hours": len(actual_times),
            "latitude_points": len(latitudes),
            "longitude_points": len(longitudes),
            "spatial_points": (
                len(latitudes) * len(longitudes)
            ),
            "variables": len(EXPECTED_VARIABLES),
            "first_timestamp": str(actual_times[0]),
            "last_timestamp": str(actual_times[-1]),
            "latitudes": latitudes.tolist(),
            "longitudes": longitudes.tolist(),
            "missing_values": missing_values,
            "total_missing_values": sum(
                missing_values.values()
            ),
            "units": units
        }

    print(f"Hours: {summary['hours']:,}")
    print(f"Spatial points: {summary['spatial_points']}")
    print(f"Variables: {summary['variables']}")
    print(
        f"Missing values: "
        f"{summary['total_missing_values']:,}"
    )

    print("Structural validation: PASSED")

    return summary


# ==================================================
# 5. EXTRACT AND MERGE NETCDF FILES
# ==================================================

def prepare_netcdf(download_path, output_path):

    if zipfile.is_zipfile(download_path):

        print("ZIP archive detected.")

        with tempfile.TemporaryDirectory(
            dir=OUTPUT_DIR
        ) as temp_folder:

            temp_folder = Path(temp_folder)
            extracted_files = []

            with zipfile.ZipFile(
                download_path
            ) as archive:

                for index, member in enumerate(
                    archive.infolist()
                ):

                    if (
                        member.is_dir()
                        or not member.filename.lower().endswith(".nc")
                    ):
                        continue

                    destination = (
                        temp_folder / f"part_{index}.nc"
                    )

                    with archive.open(member) as source:
                        with destination.open("wb") as target:
                            shutil.copyfileobj(source, target)

                    extracted_files.append(destination)

            if not extracted_files:
                raise ValueError(
                    "No NetCDF files found in archive."
                )

            print(
                f"NetCDF files found: "
                f"{len(extracted_files)}"
            )

            if len(extracted_files) == 1:

                shutil.copyfile(
                    extracted_files[0],
                    output_path
                )

            else:

                datasets = []

                for path in extracted_files:

                    with xr.open_dataset(
                        path,
                        engine="netcdf4"
                    ) as ds:

                        datasets.append(ds.load())

                merged = xr.merge(
                    datasets,
                    compat="no_conflicts",
                    join="exact"
                )

                merged.to_netcdf(
                    output_path,
                    engine="netcdf4"
                )

                merged.close()

    else:

        print("Checking direct NetCDF download.")

        shutil.copyfile(
            download_path,
            output_path
        )


# ==================================================
# 6. YEARLY DOWNLOAD
# ==================================================

client = cdsapi.Client()


def download_year(year):

    target = (
        OUTPUT_DIR / f"era5_sailung_{year}.nc"
    )

    metadata_path = target.with_suffix(".json")

    request = {
        "variable": VARIABLES,
        "date": [
            f"{year}-01-01/{year}-12-31"
        ],
        "data_format": "netcdf",
        "area": AREA
    }

    print("\n" + "=" * 70)
    print(f"ERA5 YEAR: {year}")
    print("=" * 70)

    if target.exists():

        print("Existing file found.")

        try:

            summary = validate_dataset(
                target,
                year
            )

        except Exception as error:

            print(f"Validation failed: {error}")

            backup = target.with_suffix(
                ".invalid.nc"
            )

            target.replace(backup)

        else:

            metadata = {
                "dataset": DATASET,
                "request": request,
                "validation": summary
            }

            metadata_path.write_text(
                json.dumps(metadata, indent=4)
            )

            print("Download skipped.")

            return summary

    download_path = (
        OUTPUT_DIR / f"era5_{year}.download"
    )

    temporary_nc = (
        OUTPUT_DIR / f"era5_{year}.tmp.nc"
    )

    # Reuse an existing completed download if possible.
    if not download_path.exists():

        print("Submitting CDS request...")

        partial_path = (
            OUTPUT_DIR / f"era5_{year}.partial"
        )

        partial_path.unlink(missing_ok=True)

        client.retrieve(
            DATASET,
            request
        ).download(str(partial_path))

        partial_path.replace(download_path)

    else:

        print("Reusing downloaded archive.")

    temporary_nc.unlink(missing_ok=True)

    try:

        prepare_netcdf(
            download_path,
            temporary_nc
        )

        summary = validate_dataset(
            temporary_nc,
            year
        )

    except Exception:

        print(
            "Validation failed. Download retained "
            "for inspection."
        )

        raise

    temporary_nc.replace(target)

    metadata = {
        "dataset": DATASET,
        "request": request,
        "validation": summary,
        "file_size_bytes": target.stat().st_size
    }

    metadata_path.write_text(
        json.dumps(metadata, indent=4)
    )

    download_path.unlink(missing_ok=True)

    print(f"Saved: {target.name}")

    print(
        f"File size: "
        f"{target.stat().st_size / 1024**2:.2f} MB"
    )

    return summary


# ==================================================
# 7. MAIN DOWNLOAD LOOP
# ==================================================

print("=" * 70)
print("ERA5 REGIONAL WIND RESOURCE DATA DOWNLOAD")
print("=" * 70)

print(f"Period: {args.start_year}-{args.end_year}")
print(f"Variables: {len(VARIABLES)}")
print(f"Study area: {AREA}")
print("Spatial grid points: 6")

summaries = []

for year in range(
    args.start_year,
    args.end_year + 1
):

    summary = download_year(year)

    summaries.append(summary)


# ==================================================
# 8. FINAL DOWNLOAD REPORT
# ==================================================

report = pd.DataFrame([
    {
        "year": item["year"],
        "hours": item["hours"],
        "spatial_points": item["spatial_points"],
        "variables": item["variables"],
        "missing_values": item["total_missing_values"]
    }
    for item in summaries
])

report_path = OUTPUT_DIR / (
    f"download_report_"
    f"{args.start_year}_{args.end_year}.csv"
)

report.to_csv(report_path, index=False)

total_hours = int(report["hours"].sum())

total_observations = int(
    (
        report["hours"]
        * report["spatial_points"]
    ).sum()
)

total_values = int(
    (
        report["hours"]
        * report["spatial_points"]
        * report["variables"]
    ).sum()
)

print("\n" + "=" * 70)
print("ERA5 DOWNLOAD SUMMARY")
print("=" * 70)

print(report.to_string(index=False))

print(f"\nTotal years: {len(report)}")
print(f"Total hourly timestamps: {total_hours:,}")
print(f"Spatial observations: {total_observations:,}")
print(f"Meteorological values: {total_values:,}")
print(
    f"Total missing values: "
    f"{report['missing_values'].sum():,}"
)

print(f"Report: {report_path}")

print("\nERA5 DOWNLOAD COMPLETED")
