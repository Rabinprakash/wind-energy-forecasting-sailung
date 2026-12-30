from pathlib import Path
import cdsapi

output_dir = Path("data/raw/era5")
output_dir.mkdir(parents=True, exist_ok=True)

dataset = "reanalysis-era5-single-levels-timeseries"

request = {
    "variable": [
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
    ],

    "date": ["2025-01-01/2025-01-07"],

    "data_format": "netcdf",

    "area": [27.75, 85.75, 27.50, 86.25]
}

client = cdsapi.Client()

target = output_dir / "era5_sailung_test.nc"

client.retrieve(dataset, request).download(str(target))

print("\nDownload completed.")
print(f"Saved to: {target}")
