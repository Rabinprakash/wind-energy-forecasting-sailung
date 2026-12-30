import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

from dashboard.utils import (
    load_parquet,
    style_figure,
    page_header,
    research_notice,
    download_table
)


def render():

    page_header(
        "Historical Atmospheric Conditions",
        """
        Explore twenty years of model-derived meteorological
        conditions from NASA POWER and ERA5 reanalysis.
        """
    )

    # ========================================================
    # TEMPORAL RESOLUTION
    # ========================================================

    resolution = st.radio(
        "Temporal resolution",
        ["Hourly", "Daily", "Monthly", "Annual"],
        index=2,
        horizontal=True
    )

    df = load_parquet(
        f"historical_{resolution.lower()}.parquet"
    ).copy()

    df["timestamp_utc"] = pd.to_datetime(
        df["timestamp_utc"],
        utc=True
    )

    # ========================================================
    # VARIABLE SELECTION
    # ========================================================

    variables = {
        "Wind speed at 10 m (m/s)": [
            "nasa_wind_speed_10m",
            "era5_wind_speed_10m"
        ],

        "Wind speed at 50 m (m/s)": [
            "nasa_wind_speed_50m"
        ],

        "Wind speed at 100 m (m/s)": [
            "nasa_wind_speed_100m",
            "era5_wind_speed_100m"
        ],

        "Temperature (°C)": [
            "nasa_temperature_c",
            "era5_temperature_c"
        ],

        "Atmospheric pressure (Pa)": [
            "nasa_pressure_pa",
            "era5_pressure_pa"
        ],

        "Moist air density (kg/m³)": [
            "nasa_air_density_moist",
            "era5_air_density_moist"
        ],

        "Wind power density (W/m²)": [
            "nasa_wind_power_density_100m",
            "era5_wind_power_density_100m"
        ],

        "Relative humidity (%)": [
            "nasa_relative_humidity"
        ],

        "Wind shear exponent": [
            "nasa_wind_shear_alpha"
        ],

        "Solar irradiance (W/m²)": [
            "nasa_solar_irradiance_wm2"
        ],

        "Precipitation (mm)": [
            "nasa_precipitation_mm"
        ],

        "Boundary layer height (m)": [
            "era5_boundary_layer_height_m"
        ],

        "Wind gust at 10 m (m/s)": [
            "era5_wind_gust_10m"
        ]
    }

    variables = {
        label: [
            column for column in columns
            if column in df.columns
        ]
        for label, columns in variables.items()
    }

    variables = {
        label: columns
        for label, columns in variables.items()
        if columns
    }

    selected = st.selectbox(
        "Atmospheric variable",
        list(variables),
        index=2
    )

    columns = variables[selected]

    # ========================================================
    # DATE RANGE
    # ========================================================

    minimum = df["timestamp_utc"].min().date()
    maximum = df["timestamp_utc"].max().date()

    default_start = minimum

    if resolution == "Hourly":

        default_start = max(
            minimum,
            maximum - pd.Timedelta(days=30)
        )

    dates = st.date_input(
        "Analysis period (UTC)",
        value=(default_start, maximum),
        min_value=minimum,
        max_value=maximum
    )

    if len(dates) != 2:

        st.info("Select a start and end date.")
        return

    start, end = dates

    filtered = df[
        (df["timestamp_utc"] >= pd.Timestamp(
            start, tz="UTC"
        ))
        & (df["timestamp_utc"] < pd.Timestamp(
            end, tz="UTC"
        ) + pd.Timedelta(days=1))
    ].copy()

    if filtered.empty:

        st.warning(
            "No records for the selected period."
        )

        return

    # ========================================================
    # SUMMARY STATISTICS
    # ========================================================

    source = st.selectbox(
        "Summary statistics dataset",
        columns,
        format_func=lambda x: (
            "NASA POWER"
            if x.startswith("nasa_")
            else "ERA5"
        )
    )

    values = filtered[source]

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Mean",
        f"{values.mean():.3f}"
    )

    c2.metric(
        "Minimum",
        f"{values.min():.3f}"
    )

    c3.metric(
        "Maximum",
        f"{values.max():.3f}"
    )

    c4.metric(
        "Records",
        f"{len(filtered):,}"
    )

    # ========================================================
    # TIME SERIES
    # ========================================================

    st.subheader("Atmospheric time series")

    fig = px.line(
        filtered,
        x="timestamp_utc",
        y=columns,
        render_mode="webgl",
        labels={
            "timestamp_utc": "Time (UTC)",
            "value": selected,
            "variable": "Dataset"
        }
    )

    fig.for_each_trace(
        lambda trace: trace.update(
            name=(
                "NASA POWER"
                if trace.name.startswith("nasa_")
                else "ERA5"
            )
        )
    )

    fig.update_xaxes(
        rangeslider_visible=True
    )

    st.plotly_chart(
        style_figure(
            fig,
            selected,
            height=550
        ),
        use_container_width=True
    )

    # ========================================================
    # STATISTICAL DISTRIBUTION
    # ========================================================

    left, right = st.columns(2)

    with left:

        fig = px.histogram(
            filtered,
            x=columns,
            nbins=60,
            barmode="overlay",
            opacity=0.65,
            labels={
                "value": selected
            }
        )

        st.plotly_chart(
            style_figure(
                fig,
                "Statistical distribution"
            ),
            use_container_width=True
        )

    with right:

        if len(columns) == 2:

            fig = px.scatter(
                filtered,
                x=columns[0],
                y=columns[1],
                opacity=0.4,
                render_mode="webgl",
                labels={
                    columns[0]: "NASA POWER",
                    columns[1]: "ERA5"
                }
            )

            st.plotly_chart(
                style_figure(
                    fig,
                    "NASA POWER versus ERA5"
                ),
                use_container_width=True
            )

        else:

            fig = px.box(
                filtered,
                y=source,
                points=False
            )

            st.plotly_chart(
                style_figure(
                    fig,
                    "Variable distribution"
                ),
                use_container_width=True
            )

    # ========================================================
    # DATASET COMPARISON
    # ========================================================

    if len(columns) == 2:

        st.subheader("Meteorological dataset comparison")

        paired = filtered[
            columns
        ].dropna()

        if not paired.empty:

            nasa = paired[columns[0]].to_numpy()
            era5 = paired[columns[1]].to_numpy()

            error = era5 - nasa

            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "Pearson correlation",
                f"{paired.corr().iloc[0, 1]:.4f}"
            )

            c2.metric(
                "MAE",
                f"{np.mean(np.abs(error)):.4f}"
            )

            c3.metric(
                "RMSE",
                f"{np.sqrt(np.mean(error**2)):.4f}"
            )

            c4.metric(
                "ERA5 − NASA bias",
                f"{np.mean(error):.4f}"
            )

            st.caption(
                "These metrics quantify agreement between "
                "two model-derived datasets, not accuracy "
                "against ground observations."
            )

    # ========================================================
    # DATA EXPORT
    # ========================================================

    st.subheader("Meteorological data")

    table_columns = [
        "timestamp_utc"
    ] + columns

    if "observed_hours" in filtered.columns:

        table_columns.append(
            "observed_hours"
        )

    st.dataframe(
        filtered[table_columns].tail(1000),
        hide_index=True,
        use_container_width=True
    )

    download_table(
        filtered[table_columns],
        f"sailung_meteorology_{resolution.lower()}.csv",
        key="meteorology_download"
    )

    st.caption(
        "Aggregated meteorological variables are means, "
        "except precipitation and energy, which are sums. "
        "The first 168 hours of 2006 are excluded. "
        "Summary statistics describe the selected temporal "
        "resolution and available records."
    )

    research_notice()
