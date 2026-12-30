"""
NASA POWER Hourly Meteorological Data Downloader

Project: Wind Energy Forecasting and Resource Assessment
Location: Sailung, Dolakha, Nepal
Author: Rabin Prakash Dahal
"""

from pathlib import Path
import argparse
import calendar
import json
import time

import pandas as pd
import requests

from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


# ==================================================
# 1. CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

RAW_DIR = BASE_DIR / "data" / "raw"

RAW_DIR.mkdir(parents=True, exist_ok=True)

with open(BASE_DIR / "config.json", "r") as file:
    config = json.load(file)

LATITUDE = config["location"]["latitude"]
LONGITUDE = config["location"]["longitude"]

START_YEAR = config["data"]["start_year"]
END_YEAR = config["data"]["end_year"]

PARAMETERS = config["data"]["parameters"]

API_URL = (
    "https://power.larc.nasa.gov"
    "/api/temporal/hourly/point"
)


# ==================================================
# 2. HTTP SESSION AND RETRY CONFIGURATION
# ==================================================

session = requests.Session()

retry = Retry(
    total=4,
    backoff_factor=3,
    status_forcelist=[429, 500, 502, 503, 504],
    allowed_methods=["GET"],
    respect_retry_after_header=True
)

adapter = HTTPAdapter(max_retries=retry)

session.mount("https://", adapter)


# ==================================================
# 3. EXPECTED TIMESTAMPS
# ==================================================

def expected_index(year):

    return pd.date_range(
        start=f"{year}-01-01 00:00",
        end=f"{year}-12-31 23:00",
        freq="h",
        tz="UTC"
    )


# ==================================================
# 4. VALIDATE DOWNLOADED DATA
# ==================================================

def validate_data(df, year):

    required_columns = [
        "timestamp_utc"
    ] + PARAMETERS

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    timestamps = pd.DatetimeIndex(
        pd.to_datetime(
            df["timestamp_utc"],
            utc=True,
            errors="raise"
        )
    )

    if timestamps.has_duplicates:

        raise ValueError(
            f"Duplicate timestamps in {year}"
        )

    expected = expected_index(year)

    if not timestamps.equals(expected):

        raise ValueError(
            f"Incomplete or unordered timestamps "
            f"for {year}: "
            f"{len(timestamps)} received, "
            f"{len(expected)} expected."
        )

    return True


# ==================================================
# 5. DOWNLOAD ONE YEAR
# ==================================================

def download_year(year):

    output_file = (
        RAW_DIR / f"sailung_hourly_{year}.csv"
    )

    metadata_file = (
        RAW_DIR / f"sailung_metadata_{year}.json"
    )

    # Resume previously completed downloads

    if output_file.exists() and metadata_file.exists():

        try:

            existing = pd.read_csv(output_file)

            with open(metadata_file) as file:
                existing_metadata = json.load(file)

            validate_data(existing, year)

            if (
                existing_metadata["request"]
                ["latitude"] == LATITUDE
                and existing_metadata["request"]
                ["longitude"] == LONGITUDE
                and existing_metadata["request"]
                ["parameters"] == ",".join(PARAMETERS)
                and existing_metadata["request"]
                ["time-standard"] == "UTC"
            ):

                print(
                    f"{year}: Already downloaded "
                    f"({len(existing):,} records)"
                )

                return existing

        except (ValueError, KeyError, OSError):

            print(
                f"{year}: Existing file requires "
                "a fresh download."
            )

    request_parameters = {

        "parameters": ",".join(PARAMETERS),

        "community": "RE",

        "longitude": LONGITUDE,

        "latitude": LATITUDE,

        "start": f"{year}0101",

        "end": f"{year}1231",

        "format": "JSON",

        "time-standard": "UTC"

    }

    print(f"\nDownloading {year}...")

    response = session.get(

        API_URL,

        params=request_parameters,

        timeout=(30, 300)

    )

    if not response.ok:

        print(response.text[:1500])

        response.raise_for_status()

    payload = response.json()

    parameter_data = payload.get(
        "properties", {}
    ).get("parameter", {})

    if not parameter_data:

        raise ValueError(
            f"No parameter data returned for {year}"
        )

    missing = set(PARAMETERS) - set(parameter_data)

    if missing:

        raise ValueError(
            f"NASA POWER did not return: {missing}"
        )


    # ==============================================
    # Convert NASA POWER JSON into a DataFrame
    # ==============================================

    df = pd.DataFrame(parameter_data)

    df.index = pd.to_datetime(

        df.index,

        format="%Y%m%d%H",

        utc=True

    )

    df.index.name = "timestamp_utc"

    df = df.sort_index().reset_index()

    df = df[
        ["timestamp_utc"] + PARAMETERS
    ]

    for column in PARAMETERS:

        df[column] = pd.to_numeric(
            df[column],
            errors="raise"
        )

    validate_data(df, year)


    # ==============================================
    # Preserve missing-value indicators
    # ==============================================

    fill_value = payload.get(
        "header", {}
    ).get("fill_value", -999)

    missing_counts = {

        column: int(
            df[column].isna().sum()
            + (df[column] == fill_value).sum()
        )

        for column in PARAMETERS

    }


    # ==============================================
    # Preserve original metadata
    # ==============================================

    metadata = {

        "year": year,

        "request": request_parameters,

        "header": payload.get("header", {}),

        "geometry": payload.get("geometry", {}),

        "parameters": payload.get("parameters", {}),

        "messages": payload.get("messages", []),

        "records": len(df),

        "missing_values": missing_counts

    }

    temporary_file = output_file.with_suffix(".tmp")

    df.to_csv(temporary_file, index=False)

    temporary_file.replace(output_file)

    with open(metadata_file, "w") as file:

        json.dump(metadata, file, indent=4)

    print(
        f"{year}: Downloaded "
        f"{len(df):,} hourly records"
    )

    print(
        f"Missing values: "
        f"{sum(missing_counts.values()):,}"
    )

    time.sleep(2)

    return df


# ==================================================
# 6. DOWNLOAD AND COMBINE DATASET
# ==================================================

def main():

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

        parser.error(
            "Requested years must be within "
            "the configured study period."
        )

    print("=" * 65)
    print("NASA POWER HOURLY DATA DOWNLOAD")
    print("=" * 65)

    print(f"Location: {config['location']['name']}")
    print(f"Latitude: {LATITUDE}")
    print(f"Longitude: {LONGITUDE}")

    print(
        f"Period: {args.start_year}"
        f"–{args.end_year}"
    )

    print(f"Parameters: {len(PARAMETERS)}")

    datasets = []

    for year in range(
        args.start_year,
        args.end_year + 1
    ):

        datasets.append(
            download_year(year)
        )

    combined = pd.concat(
        datasets,
        ignore_index=True
    )

    combined["timestamp_utc"] = pd.to_datetime(

        combined["timestamp_utc"],

        utc=True

    )

    combined = combined.sort_values(
        "timestamp_utc"
    ).reset_index(drop=True)

    expected = pd.date_range(

        start=f"{args.start_year}-01-01 00:00",

        end=f"{args.end_year}-12-31 23:00",

        freq="h",

        tz="UTC"

    )

    actual = pd.DatetimeIndex(
        combined["timestamp_utc"]
    )

    if not actual.equals(expected):

        raise ValueError(
            "Combined dataset has missing, "
            "duplicate or unordered timestamps."
        )

    output_file = RAW_DIR / (

        f"sailung_hourly_"
        f"{args.start_year}_"
        f"{args.end_year}.csv"

    )

    combined.to_csv(
        output_file,
        index=False
    )

    print("\n" + "=" * 65)
    print("DOWNLOAD COMPLETED")
    print("=" * 65)

    print(f"Total records: {len(combined):,}")
    print(f"Expected records: {len(expected):,}")
    print(f"Dataset shape: {combined.shape}")

    print(
        f"First timestamp: "
        f"{combined['timestamp_utc'].min()}"
    )

    print(
        f"Last timestamp: "
        f"{combined['timestamp_utc'].max()}"
    )

    print(f"Output file: {output_file}")

    print("\nFirst five records:")

    print(combined.head().to_string(index=False))


if __name__ == "__main__":

    main()
