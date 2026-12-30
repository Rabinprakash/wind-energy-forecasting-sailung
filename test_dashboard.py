import os
import time
import traceback
import warnings
from pathlib import Path

import pandas as pd

from streamlit.testing.v1 import AppTest

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)

APP = ROOT / "app.py"
RESULTS = ROOT / "results"

RESULTS.mkdir(exist_ok=True)

TIMEOUT = 120

EXPECTED_PAGES = 14

records = []

print("=" * 75)
print("SAILUNG SCIENTIFIC DASHBOARD — AUTOMATED TESTING")
print("=" * 75)

start_time = time.perf_counter()


# ============================================================
# 1. VERIFY REQUIRED FILES
# ============================================================

print("\n1. REQUIRED FILE VALIDATION")

required_files = [
    "app.py",
    "dashboard/utils.py",
    "dashboard/overview.py",
    "dashboard/geography.py",
    "dashboard/terrain.py",
    "dashboard/meteorology.py",
    "dashboard/wind_statistics.py",
    "dashboard/turbine.py",
    "dashboard/machine_learning.py",
    "dashboard/forecasts.py",
    "dashboard/backtesting.py",
    "dashboard/extremes.py",
    "dashboard/physics.py",
    "dashboard/uncertainty.py",
    "dashboard/cumulative_energy.py",
    "dashboard/methodology.py",
    "dashboard_data/spatial_resources.parquet",
    "dashboard_data/historical_hourly.parquet",
    "dashboard_data/historical_daily.parquet",
    "dashboard_data/historical_monthly.parquet",
    "dashboard_data/historical_annual.parquet",
    "dashboard_data/historical_forecasts.parquet",
    "dashboard_data/forecast_intervals.parquet",
    "dashboard_data/cumulative_energy_windows.parquet",
    "dashboard_data/project_information.json"
]

missing = []

for filename in required_files:

    if (ROOT / filename).is_file():

        print(f"[OK] {filename}")

    else:

        print(f"[MISSING] {filename}")

        missing.append(filename)

if missing:

    raise FileNotFoundError(
        f"Missing required files: {missing}"
    )


# ============================================================
# 2. INITIAL APPLICATION TEST
# ============================================================

print("\n2. APPLICATION INITIALIZATION")

at = AppTest.from_file(
    str(APP),
    default_timeout=TIMEOUT
)

at.run()

if len(at.exception):

    for exception in at.exception:

        print(exception.message)

        print(
            getattr(
                exception,
                "stack_trace",
                ""
            )
        )

    raise RuntimeError(
        "Application initialization failed."
    )

print("[OK] Application initialized successfully")


# ============================================================
# 3. DISCOVER NAVIGATION WIDGET
# ============================================================

print("\n3. NAVIGATION DISCOVERY")


def find_navigation(app):

    for widget_type in ["radio", "selectbox"]:

        widgets = getattr(
            app.sidebar,
            widget_type
        )

        for index, widget in enumerate(widgets):

            options = list(widget.options)

            if len(options) == EXPECTED_PAGES:

                return (
                    widget_type,
                    index,
                    options
                )

    raise RuntimeError(
        "Could not identify the 14-page navigation widget."
    )


widget_type, widget_index, pages = find_navigation(at)

print(f"Navigation widget: {widget_type}")

print(f"Pages discovered: {len(pages)}")

for page in pages:

    print(f"  {page}")


# ============================================================
# 4. TEST EVERY DASHBOARD PAGE
# ============================================================

print("\n4. INDIVIDUAL PAGE TESTING")

for number, page in enumerate(pages, start=1):

    page_start = time.perf_counter()

    print("\n" + "-" * 75)

    print(
        f"[{number:02d}/{len(pages)}] "
        f"{page}"
    )

    status = "PASS"

    errors = []

    counts = {
        "metrics": 0,
        "charts": 0,
        "dataframes": 0,
        "warnings": 0
    }

    try:

        # Start each page test in a fresh session.

        test = AppTest.from_file(
            str(APP),
            default_timeout=TIMEOUT
        )

        test.run()

        if len(test.exception):

            raise RuntimeError(
                test.exception[0].message
            )

        nav_type, nav_index, _ = find_navigation(test)

        navigation = getattr(
            test.sidebar,
            nav_type
        )[nav_index]

        navigation.set_value(page)

        test.run()

        # Verify that navigation reached the requested page.

        nav_type, nav_index, _ = find_navigation(test)

        active_page = getattr(
            test.sidebar,
            nav_type
        )[nav_index].value

        if str(active_page) != str(page):

            errors.append(
                f"Navigation mismatch: {active_page}"
            )

        # Collect runtime exceptions.

        for exception in test.exception:

            errors.append(exception.message)

            stack = getattr(
                exception,
                "stack_trace",
                ""
            )

            if stack:

                print(stack)

        # Collect application-level error messages.

        for error in test.error:

            errors.append(str(error.value))

        counts["metrics"] = len(test.metric)

        counts["charts"] = len(
            test.get("plotly_chart")
        )

        counts["dataframes"] = len(
            test.dataframe
        )

        counts["warnings"] = len(
            test.warning
        )

        if errors:

            status = "FAIL"

    except Exception as exc:

        status = "FAIL"

        errors.append(str(exc))

        traceback.print_exc()

    runtime = (
        time.perf_counter()
        - page_start
    )

    records.append({
        "page_number": number,
        "page": str(page),
        "status": status,
        "runtime_seconds": round(runtime, 3),
        **counts,
        "error": " | ".join(errors)
    })

    print(f"Status: {status}")

    print(f"Runtime: {runtime:.2f} seconds")

    print(f"Metrics: {counts['metrics']}")

    print(f"Plotly charts: {counts['charts']}")

    print(f"Dataframes: {counts['dataframes']}")

    print(f"Warnings: {counts['warnings']}")

    if errors:

        print("ERROR DETAILS:")

        for error in errors:

            print(f"  - {error}")


# ============================================================
# 5. SAVE TEST RESULTS
# ============================================================

report = pd.DataFrame(records)

output = RESULTS / "dashboard_test_report.csv"

report.to_csv(
    output,
    index=False
)

passed = report["status"].eq("PASS").sum()

failed = report["status"].eq("FAIL").sum()

runtime = (
    time.perf_counter()
    - start_time
)


# ============================================================
# 6. FINAL TEST SUMMARY
# ============================================================

print("\n" + "=" * 75)

print("DASHBOARD TEST SUMMARY")

print("=" * 75)

print(
    report[
        [
            "page_number",
            "page",
            "status",
            "runtime_seconds",
            "metrics",
            "charts",
            "dataframes"
        ]
    ].to_string(index=False)
)

print("\nTotal pages tested:", len(report))

print("Passed:", passed)

print("Failed:", failed)

print(
    f"Success rate: "
    f"{100 * passed / len(report):.2f}%"
)

print(
    f"Total Plotly charts: "
    f"{report['charts'].sum()}"
)

print(
    f"Total metric cards: "
    f"{report['metrics'].sum()}"
)

print(
    f"Total dataframes: "
    f"{report['dataframes'].sum()}"
)

print(
    f"Total runtime: "
    f"{runtime:.2f} seconds"
)

print(f"Report saved: {output}")

if failed:

    print("\nFAILED PAGES")

    for _, row in report[
        report["status"].eq("FAIL")
    ].iterrows():

        print(f"\n{row['page']}")

        print(f"Error: {row['error']}")

    print("\nDASHBOARD REQUIRES CORRECTIONS")

else:

    print("\nALL DASHBOARD PAGE SMOKE TESTS PASSED")

print("=" * 75)

raise SystemExit(1 if failed else 0)
