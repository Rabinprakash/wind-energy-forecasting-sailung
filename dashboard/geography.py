import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from dashboard.utils import (
    load_parquet,
    load_json,
    style_figure,
    page_header,
    research_notice,
    download_table
)


def render():

    page_header(
        "Geographic Wind Resources",
        """
        Explore model-derived wind resources and terrain
        characteristics across the Sailung study region.
        """
    )

    df = load_parquet(
        "spatial_resources.parquet"
    ).copy()

    project = load_json(
        "project_information.json"
    )

    variables = {}

    for column in df.select_dtypes(
        include="number"
    ).columns:

        if column in [
            "latitude",
            "longitude"
        ]:

            continue

        variables[
            column.replace("_", " ").title()
        ] = column

    default = next(
        (
            label for label, column in variables.items()
            if column == "wind_speed_100m"
        ),
        list(variables)[0]
    )

    left, right = st.columns([2, 1])

    with left:

        selected = st.selectbox(
            "Map variable",
            list(variables),
            index=list(variables).index(default)
        )

    with right:

        map_style = st.selectbox(
            "Map background",
            [
                "carto-darkmatter",
                "carto-positron",
                "open-street-map"
            ]
        )

    variable = variables[selected]

    valid = df.dropna(
        subset=[
            "latitude",
            "longitude",
            variable
        ]
    ).copy()

    if valid.empty:

        st.warning(
            "No valid values for the selected variable."
        )

        return

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Mean",
        f"{valid[variable].mean():.3f}"
    )

    c2.metric(
        "Maximum",
        f"{valid[variable].max():.3f}"
    )

    c3.metric(
        "95th percentile",
        f"{valid[variable].quantile(0.95):.3f}"
    )

    c4.metric(
        "Grid cells",
        f"{len(valid):,}"
    )

    # ========================================================
    # INTERACTIVE RESOURCE MAP
    # ========================================================

    hover_columns = [
        column for column in [
            "wind_speed_100m",
            "power_density_100m",
            "elevation_m",
            "slope_deg",
            "tpi_990m"
        ]
        if column in valid.columns
    ]

    fig = px.scatter_map(
        valid,
        lat="latitude",
        lon="longitude",
        color=variable,
        color_continuous_scale="Turbo",
        hover_data=hover_columns,
        zoom=9,
        center={
            "lat": 27.625,
            "lon": 86.0
        },
        map_style=map_style
    )

    fig.update_traces(
        marker=dict(
            size=6,
            opacity=0.8
        )
    )

    location = project["location"]

    references = [
        (
            "Provisional Sailung summit",
            location["summit_reference_latitude"],
            location["summit_reference_longitude"]
        ),
        (
            "NASA POWER reference",
            location["nasa_latitude"],
            location["nasa_longitude"]
        ),
        (
            "ERA5 reference grid",
            location["era5_latitude"],
            location["era5_longitude"]
        )
    ]

    for name, lat, lon in references:

        fig.add_trace(
            go.Scattermap(
                lat=[lat],
                lon=[lon],
                mode="markers+text",
                text=[name],
                textposition="top center",
                marker=dict(
                    size=14,
                    color="#FFFFFF"
                ),
                name=name
            )
        )

    if "resource_candidate" in df.columns:

        show_candidates = st.checkbox(
            "Highlight wind-resource candidates",
            value=True
        )

        if show_candidates:

            candidates = df[
                df["resource_candidate"].eq(True)
            ]

            if not candidates.empty:

                fig.add_trace(
                    go.Scattermap(
                        lat=candidates["latitude"],
                        lon=candidates["longitude"],
                        mode="markers",
                        marker=dict(
                            size=12,
                            color="#00FF99"
                        ),
                        name="Resource candidates"
                    )
                )

    fig.update_layout(
        height=700,
        margin=dict(
            l=0,
            r=0,
            t=10,
            b=0
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(
            bgcolor="rgba(15,23,42,0.85)"
        )
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # ========================================================
    # RESOURCE DISTRIBUTION
    # ========================================================

    st.subheader("Spatial resource distribution")

    left, right = st.columns(2)

    with left:

        fig = px.histogram(
            valid,
            x=variable,
            nbins=60,
            color_discrete_sequence=[
                "#38BDF8"
            ]
        )

        st.plotly_chart(
            style_figure(
                fig,
                f"Distribution of {selected}"
            ),
            use_container_width=True
        )

    with right:

        if "elevation_m" in valid.columns:

            fig = px.scatter(
                valid,
                x="elevation_m",
                y=variable,
                opacity=0.35,
                color_discrete_sequence=[
                    "#10B981"
                ],
                labels={
                    "elevation_m": "Elevation (m)",
                    variable: selected
                }
            )

            st.plotly_chart(
                style_figure(
                    fig,
                    "Resource variation with elevation"
                ),
                use_container_width=True
            )

    # ========================================================
    # HIGHEST RESOURCE LOCATIONS
    # ========================================================

    st.subheader("Highest-value geographic locations")

    table_columns = list(dict.fromkeys([
        "latitude",
        "longitude",
        variable
    ] + hover_columns))

    top = valid.nlargest(
        20,
        variable
    )[table_columns]

    st.dataframe(
        top.round(4),
        use_container_width=True,
        hide_index=True
    )

    download_table(
        top,
        "sailung_top_resource_locations.csv",
        key="geography_download"
    )

    st.warning(
        "Global Wind Atlas values are modelled resource "
        "estimates, not on-site measurements. High resource "
        "values do not establish technical or economic "
        "feasibility."
    )

    research_notice()
