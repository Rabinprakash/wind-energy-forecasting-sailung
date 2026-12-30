import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dashboard_data"
SUMMARY = DATA / "summaries"
RESULTS = ROOT / "results"

RESULTS.mkdir(exist_ok=True)

records = []
start = time.perf_counter()


def check(name, condition, details=""):

    status = "PASS" if bool(condition) else "FAIL"

    records.append({
        "check": name,
        "status": status,
        "details": str(details)
    })

    print(f"[{status}] {name}")

    if details:
        print(f"       {details}")


print("=" * 75)
print("SAILUNG DASHBOARD — SCIENTIFIC AND DEPLOYMENT AUDIT")
print("=" * 75)


# ============================================================
# 1. HISTORICAL DATA INTEGRITY
# ============================================================

print("\n1. HISTORICAL DATA INTEGRITY")

hourly = pd.read_parquet(
    DATA / "historical_hourly.parquet"
)

hourly["timestamp_utc"] = pd.to_datetime(
    hourly["timestamp_utc"],
    utc=True
)

check(
    "Historical observation count",
    len(hourly) == 175152,
    f"Observations: {len(hourly):,}"
)

check(
    "Unique historical timestamps",
    hourly["timestamp_utc"].is_unique
)

check(
    "Chronological ordering",
    hourly["timestamp_utc"].is_monotonic_increasing
)

differences = hourly[
    "timestamp_utc"
].diff().dropna()

check(
    "Continuous hourly timestamps",
    differences.eq(
        pd.Timedelta(hours=1)
    ).all()
)

physical_columns = [
    "nasa_wind_speed_100m",
    "nasa_wind_power_density_100m",
    "nasa_air_density_moist",
    "low_wind_energy_kwh"
]

for column in physical_columns:

    if column not in hourly.columns:

        check(
            f"Required variable: {column}",
            False,
            "Column missing"
        )

        continue

    values = hourly[column].to_numpy(
        dtype=np.float64
    )

    check(
        f"Finite values: {column}",
        np.isfinite(values).all()
    )

    check(
        f"Nonnegative values: {column}",
        (values >= 0).all()
    )


# ============================================================
# 2. ATMOSPHERIC PHYSICS
# ============================================================

print("\n2. ATMOSPHERIC PHYSICS")

rho = hourly[
    "nasa_air_density_moist"
].to_numpy(dtype=np.float64)

velocity = hourly[
    "nasa_wind_speed_100m"
].to_numpy(dtype=np.float64)

wpd = hourly[
    "nasa_wind_power_density_100m"
].to_numpy(dtype=np.float64)

calculated_wpd = 0.5 * rho * velocity**3

check(
    "Wind power density equation",
    np.allclose(
        calculated_wpd,
        wpd,
        rtol=1e-5,
        atol=1e-5
    ),
    f"Maximum difference: "
    f"{np.max(np.abs(calculated_wpd - wpd)):.8f}"
)

check(
    "Positive atmospheric density",
    (rho > 0).all()
)

energy = hourly[
    "low_wind_energy_kwh"
].to_numpy(dtype=np.float64)

maximum_energy = 1000 * 0.97 * 0.95

check(
    "Reference turbine energy capacity",
    (energy <= maximum_energy + 1e-3).all(),
    f"Maximum hourly net energy: "
    f"{maximum_energy:.2f} kWh"
)


# ============================================================
# 3. SPATIAL DATA
# ============================================================

print("\n3. SPATIAL DATA INTEGRITY")

spatial = pd.read_parquet(
    DATA / "spatial_resources.parquet"
)

check(
    "Spatial grid cell count",
    len(spatial) == 20000,
    f"Grid cells: {len(spatial):,}"
)

check(
    "Latitude within study region",
    spatial["latitude"].between(
        27.50, 27.75
    ).all()
)

check(
    "Longitude within study region",
    spatial["longitude"].between(
        85.75, 86.25
    ).all()
)

check(
    "Unique spatial coordinates",
    not spatial.duplicated(
        ["latitude", "longitude"]
    ).any()
)

if "slope_deg" in spatial.columns:

    check(
        "Valid terrain slope",
        spatial["slope_deg"]
        .dropna()
        .between(0, 90)
        .all()
    )


# ============================================================
# 4. HISTORICAL FORECAST ALIGNMENT
# ============================================================

print("\n4. FORECAST ALIGNMENT")

forecasts = pd.read_parquet(
    DATA / "historical_forecasts.parquet"
)

check(
    "Historical forecast record count",
    len(forecasts) == 260403,
    f"Records: {len(forecasts):,}"
)

for column in [
    "forecast_origin",
    "target_timestamp"
]:

    forecasts[column] = pd.to_datetime(
        forecasts[column],
        utc=True
    )

lead = (
    forecasts["target_timestamp"]
    - forecasts["forecast_origin"]
).dt.total_seconds() / 3600

check(
    "Correct forecast lead times",
    np.allclose(
        lead,
        forecasts["horizon_hours"]
    )
)

check(
    "Forecast origins precede targets",
    (
        forecasts["forecast_origin"]
        < forecasts["target_timestamp"]
    ).all()
)

test_start = pd.Timestamp(
    "2024-01-01",
    tz="UTC"
)

test_end = pd.Timestamp(
    "2026-01-01",
    tz="UTC"
)

for column in [
    "forecast_origin",
    "target_timestamp"
]:

    check(
        f"Independent test period: {column}",
        (
            (forecasts[column] >= test_start)
            & (forecasts[column] < test_end)
        ).all()
    )

check(
    "Unique forecast records",
    not forecasts.duplicated([
        "target",
        "horizon_hours",
        "forecast_origin",
        "target_timestamp"
    ]).any()
)

check(
    "All five forecast horizons",
    set(forecasts["horizon_hours"])
    == {1, 6, 24, 168, 720}
)

models = [
    "Selected_Baseline",
    "Random_Forest",
    "XGBoost",
    "LSTM",
    "GRU"
]

for model in ["actual"] + models:

    values = forecasts[model].to_numpy(
        dtype=np.float64
    )

    check(
        f"Finite forecast values: {model}",
        np.isfinite(values).all()
    )

    check(
        f"Nonnegative forecast values: {model}",
        (values >= 0).all()
    )


# ============================================================
# 5. RECOMPUTE FORECAST PERFORMANCE
# ============================================================

print("\n5. SCIENTIFIC METRIC REPRODUCIBILITY")

metrics = pd.read_csv(
    SUMMARY / "final_model_comparison.csv"
)

metrics = metrics[
    metrics["split"].eq("test")
].copy()

maximum_rmse_difference = 0.0
comparisons = 0
missing_metrics = 0

for (target, horizon), group in forecasts.groupby(
    ["target", "horizon_hours"],
    observed=True
):

    actual = group["actual"].to_numpy(
        dtype=np.float64
    )

    for model in models:

        prediction = group[model].to_numpy(
            dtype=np.float64
        )

        rmse = np.sqrt(
            np.mean((prediction - actual)**2)
        )

        reference = metrics[
            metrics["target"].eq(target)
            & metrics["horizon_hours"].eq(horizon)
            & metrics["model"].eq(model)
        ]

        if len(reference) != 1:

            missing_metrics += 1
            continue

        stored_rmse = reference.iloc[0]["rmse"]

        difference = abs(rmse - stored_rmse)

        maximum_rmse_difference = max(
            maximum_rmse_difference,
            difference
        )

        comparisons += 1

check(
    "All 75 test RMSE comparisons available",
    comparisons == 75 and missing_metrics == 0,
    f"Comparisons: {comparisons}"
)

check(
    "Recomputed RMSE agrees with stored results",
    maximum_rmse_difference < 1e-4,
    f"Maximum difference: "
    f"{maximum_rmse_difference:.10f}"
)


# ============================================================
# 6. PREDICTION INTERVAL INTEGRITY
# ============================================================

print("\n6. PREDICTION INTERVAL INTEGRITY")

intervals = pd.read_parquet(
    DATA / "forecast_intervals.parquet"
)

check(
    "Prediction interval record count",
    len(intervals) == 1041612,
    f"Records: {len(intervals):,}"
)

check(
    "Finite prediction interval values",
    np.isfinite(
        intervals[
            ["actual", "prediction", "lower", "upper"]
        ].to_numpy(dtype=np.float64)
    ).all()
)

check(
    "Correct prediction interval ordering",
    (
        intervals["lower"]
        <= intervals["upper"]
    ).all()
)

check(
    "Nonnegative interval lower bounds",
    (intervals["lower"] >= 0).all()
)

check(
    "Expected prediction interval levels",
    np.allclose(
        sorted(intervals["level"].unique()),
        [0.90, 0.95]
    )
)

energy_intervals = intervals[
    intervals["target"].eq("energy")
]

check(
    "Energy interval upper capacity",
    (
        energy_intervals["upper"]
        <= maximum_energy + 1e-3
    ).all()
)

intervals["covered"] = (
    (intervals["actual"] >= intervals["lower"])
    & (intervals["actual"] <= intervals["upper"])
)

coverage = intervals.groupby(
    [
        "target",
        "horizon_hours",
        "method",
        "level"
    ],
    observed=True
)["covered"].mean().reset_index()

coverage["empirical_coverage_percent"] = (
    100 * coverage["covered"]
)

coverage.to_csv(
    RESULTS / "dashboard_recomputed_coverage.csv",
    index=False
)

print("\nRecomputed coverage range:")

print(
    coverage[
        "empirical_coverage_percent"
    ].agg(["min", "max"])
)


# ============================================================
# 7. CUMULATIVE ENERGY INTEGRITY
# ============================================================

print("\n7. CUMULATIVE ENERGY INTEGRITY")

windows = pd.read_parquet(
    DATA / "cumulative_energy_windows.parquet"
)

check(
    "Cumulative energy record count",
    len(windows) == 24720,
    f"Records: {len(windows):,}"
)

check(
    "Nonnegative aggregated energy",
    (
        (windows["actual_kwh"] >= 0)
        & (windows["predicted_kwh"] >= 0)
    ).all()
)

calculated_error = (
    windows["predicted_kwh"].astype("float64")
    - windows["actual_kwh"].astype("float64")
)

check(
    "Aggregated energy error consistency",
    np.allclose(
        calculated_error,
        windows["error_kwh"],
        rtol=1e-5,
        atol=0.01
    )
)

expected_windows = {
    "Daily": 701,
    "Weekly": 100,
    "Monthly_30d": 23
}

for period, expected in expected_windows.items():

    subset = windows[
        windows["aggregation_period"].eq(period)
    ]

    counts = subset.groupby(
        ["model", "horizon_hours"],
        observed=True
    ).size()

    check(
        f"Complete {period} aggregation windows",
        not counts.empty
        and counts.eq(expected).all()
    )


# ============================================================
# 8. DEPLOYMENT FILE SIZE
# ============================================================

print("\n8. DEPLOYMENT SIZE AUDIT")

files = [
    path for path in DATA.rglob("*")
    if path.is_file()
]

total_size = sum(
    path.stat().st_size
    for path in files
)

total_mb = total_size / 1024**2

check(
    "Deployment dataset below 50 MiB",
    total_mb < 50,
    f"Total: {total_mb:.2f} MiB"
)

large_files = [
    str(path.relative_to(ROOT))
    for path in files
    if path.stat().st_size >= 100 * 1024**2
]

check(
    "No dashboard files above 100 MiB",
    not large_files,
    large_files
)


# ============================================================
# 9. SECURITY AND PRIVACY SCREENING
# ============================================================

print("\n9. SECURITY AND PRIVACY SCREENING")

patterns = {
    "Private key": (
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----"
    ),

    "GitHub token": (
        r"gh[pousr]_[A-Za-z0-9_]{20,}"
        r"|github_pat_[A-Za-z0-9_]{20,}"
    ),

    "AWS access key": (
        r"AKIA[A-Z0-9]{16}"
    ),

    "Credential assignment": (
        r"""(?i)["']?(api[_-]?key|password|"""
        r"""access[_-]?token|client[_-]?secret)["']?"""
        r"""\s*[:=]\s*["'][^"'\n]{8,}["']"""
    ),

    "Local home directory": (
        r"/home/[^/\s\"']+/"
        r"|/Users/[^/\s\"']+/"
    )
}

scan_files = [
    ROOT / "app.py",
    ROOT / "requirements-dashboard.txt"
]

scan_files += list(
    (ROOT / "dashboard").rglob("*.py")
)

scan_files += list(
    DATA.rglob("*.json")
)

scan_files += list(
    DATA.rglob("*.csv")
)

findings = []

for path in scan_files:

    if not path.is_file():
        continue

    content = path.read_text(
        encoding="utf-8",
        errors="ignore"
    )

    for name, pattern in patterns.items():

        matches = list(
            re.finditer(pattern, content)
        )

        if matches:

            findings.append({
                "file": str(path.relative_to(ROOT)),
                "category": name,
                "matches": len(matches)
            })

security_report = pd.DataFrame(
    findings,
    columns=["file", "category", "matches"]
)

security_report.to_csv(
    RESULTS / "dashboard_security_audit.csv",
    index=False
)

check(
    "No potential sensitive text patterns",
    not findings,
    f"Flagged file/category combinations: "
    f"{len(findings)}"
)

if findings:

    print("\nFiles requiring manual inspection:")

    print(
        security_report.to_string(index=False)
    )


# ============================================================
# 10. JSON METADATA VALIDATION
# ============================================================

print("\n10. METADATA VALIDATION")

for path in DATA.rglob("*.json"):

    try:

        with path.open(encoding="utf-8") as file:

            json.load(file)

        check(
            f"Valid JSON: {path.name}",
            True
        )

    except Exception as exc:

        check(
            f"Valid JSON: {path.name}",
            False,
            type(exc).__name__
        )


# ============================================================
# FINAL AUDIT REPORT
# ============================================================

report = pd.DataFrame(records)

report.to_csv(
    RESULTS / "dashboard_scientific_audit.csv",
    index=False
)

passed = report["status"].eq("PASS").sum()
failed = report["status"].eq("FAIL").sum()

print("\n" + "=" * 75)
print("FINAL DASHBOARD AUDIT SUMMARY")
print("=" * 75)

print(f"Total checks: {len(report)}")
print(f"Passed: {passed}")
print(f"Failed: {failed}")
print(f"Deployment files: {len(files)}")
print(f"Deployment size: {total_mb:.2f} MiB")

print(
    f"Runtime: "
    f"{time.perf_counter() - start:.2f} seconds"
)

if failed:

    print("\nCHECKS REQUIRING REVIEW")

    print(
        report[
            report["status"].eq("FAIL")
        ].to_string(index=False)
    )

else:

    print("\nALL IMPLEMENTED AUDIT CHECKS PASSED")

print("=" * 75)

raise SystemExit(1 if failed else 0)
