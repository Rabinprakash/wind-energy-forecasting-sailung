from pathlib import Path
import shutil
import pandas as pd

ROOT = Path(__file__).resolve().parent

SOURCE = ROOT / "figures"
DESTINATION = ROOT / "assets" / "figures"

DESTINATION.mkdir(parents=True, exist_ok=True)

patterns = {
    "01_spatial_wind_resource": [
        "*gwa*wind*map*.png",
        "*gwa*wind*speed*.png"
    ],

    "02_terrain_analysis": [
        "*terrain*map*.png",
        "*terrain*elevation*.png",
        "*dem*elevation*.png"
    ],

    "03_wind_distribution": [
        "*weibull*.png",
        "*wind*distribution*.png"
    ],

    "04_wind_rose": [
        "*wind*rose*.png"
    ],

    "05_turbine_power_curve": [
        "*power*curve*.png"
    ],

    "06_spatial_machine_learning": [
        "*spatial*model*comparison*.png",
        "*spatial*performance*.png"
    ],

    "07_temporal_model_comparison": [
        "*final*wind*rmse*.png",
        "*final*rmse*.png"
    ],

    "08_seasonal_backtesting": [
        "*seasonal*skill*.png",
        "*seasonal*heatmap*.png"
    ],

    "09_extreme_events": [
        "*extreme*f1*.png"
    ],

    "10_physical_consistency": [
        "physical_energy_rmse.png"
    ],

    "11_prediction_uncertainty": [
        "uncertainty_energy_forecast_example.png"
    ],

    "12_uncertainty_reliability": [
        "uncertainty_energy_reliability.png"
    ],

    "13_cumulative_energy": [
        "cumulative_energy_trajectories.png"
    ],

    "14_energy_aggregation": [
        "cumulative_energy_monthly_30d_nrmse.png"
    ]
}

records = []
used = set()

for name, candidates in patterns.items():

    selected = None

    for pattern in candidates:

        matches = sorted(SOURCE.rglob(pattern))

        matches = [
            path for path in matches
            if path not in used
        ]

        if matches:
            selected = matches[0]
            break

    if selected is None:

        print(f"[NOT FOUND] {name}")
        continue

    destination = DESTINATION / f"{name}.png"

    shutil.copy2(selected, destination)

    used.add(selected)

    records.append({
        "figure": name,
        "original_file": str(selected.relative_to(ROOT)),
        "published_file": str(destination.relative_to(ROOT)),
        "size_mb": round(
            destination.stat().st_size / 1024**2, 3
        )
    })

    print(f"[COPIED] {destination.name}")

manifest = pd.DataFrame(records)

manifest.to_csv(
    ROOT / "assets" / "figure_manifest.csv",
    index=False
)

print("\nSelected figures:", len(records))

if not manifest.empty:

    print(
        "Total size:",
        round(manifest["size_mb"].sum(), 2),
        "MiB"
    )

print("\nFigure selection completed.")
