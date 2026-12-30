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
        "Terrain and Site Suitability Analysis",
        """
        Investigate the relationship between mountainous
        terrain, wind resources and potential turbine locations.
        """
    )

    df = load_parquet(
        "spatial_resources.parquet"
    ).copy()

    # ========================================================
    # TERRAIN INDICATORS
    # ========================================================

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Mean elevation",
        f"{df['elevation_m'].mean():.0f} m"
    )

    c2.metric(
        "Maximum elevation",
        f"{df['elevation_m'].max():.0f} m"
    )

    c3.metric(
        "Mean slope",
        f"{df['slope_deg'].mean():.2f}°"
    )

    c4.metric(
        "Spatial grid cells",
        f"{len(df):,}"
    )

    # ========================================================
    # INTERACTIVE TERRAIN MAP
    # ========================================================

    st.subheader("Interactive topographic map")

    variables = {
        "Elevation (m)": "elevation_m",
        "Slope (degrees)": "slope_deg",
        "Terrain ruggedness (m)": "tri_m",
        "Topographic position — 330 m": "tpi_330m",
        "Topographic position — 990 m": "tpi_990m",
        "Local relief — 990 m": "local_relief_990m",
        "Gentle slope fraction": "gentle_slope_fraction"
    }

    variables = {
        label: column
        for label, column in variables.items()
        if column in df.columns
    }

    selected = st.selectbox(
        "Terrain parameter",
        list(variables)
    )

    variable = variables[selected]

    valid = df.dropna(
        subset=[variable]
    )

    fig = px.scatter_map(
        valid,
        lat="latitude",
        lon="longitude",
        color=variable,
        color_continuous_scale="Viridis",
        map_style="carto-darkmatter",
        zoom=9,
        center={
            "lat": 27.625,
            "lon": 86.0
        },
        labels={
            variable: selected
        }
    )

    fig.update_traces(
        marker=dict(
            size=6,
            opacity=0.85
        )
    )

    fig.update_layout(
        height=650,
        margin=dict(l=0, r=0, t=0, b=0)
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # ========================================================
    # TERRAIN DISTRIBUTIONS
    # ========================================================

    st.subheader("Terrain characteristics")

    left, right = st.columns(2)

    with left:

        fig = px.histogram(
            df,
            x="elevation_m",
            nbins=60,
            color_discrete_sequence=["#38BDF8"],
            labels={
                "elevation_m": "Elevation (m)"
            }
        )

        st.plotly_chart(
            style_figure(
                fig,
                "Elevation distribution"
            ),
            use_container_width=True
        )

    with right:

        fig = px.histogram(
            df,
            x="slope_deg",
            nbins=60,
            color_discrete_sequence=["#10B981"],
            labels={
                "slope_deg": "Slope (degrees)"
            }
        )

        st.plotly_chart(
            style_figure(
                fig,
                "Terrain slope distribution"
            ),
            use_container_width=True
        )

    # ========================================================
    # WIND AND TERRAIN RELATIONSHIPS
    # ========================================================

    st.subheader("Wind–terrain relationships")

    resource_columns = [
        column for column in [
            "wind_speed_100m",
            "power_density_100m"
        ]
        if column in df.columns
    ]

    if resource_columns:

        resource = st.selectbox(
            "Wind resource variable",
            resource_columns,
            format_func=lambda x: x.replace("_", " ").title()
        )

        terrain = st.selectbox(
            "Explanatory terrain variable",
            list(variables.values()),
            format_func=lambda x: x.replace("_", " ").title()
        )

        correlation = df[
            [terrain, resource]
        ].corr().iloc[0, 1]

        st.metric(
            "Pearson correlation",
            f"{correlation:.4f}"
        )

        fig = px.scatter(
            df,
            x=terrain,
            y=resource,
            color="elevation_m",
            color_continuous_scale="Viridis",
            opacity=0.5,
            render_mode="webgl"
        )

        st.plotly_chart(
            style_figure(
                fig,
                "Spatial wind–terrain relationship",
                height=500
            ),
            use_container_width=True
        )

    # ========================================================
    # CORRELATION MATRIX
    # ========================================================

    st.subheader("Terrain and wind correlation matrix")

    columns = list(variables.values()) + resource_columns

    correlation_matrix = df[
        columns
    ].corr()

    fig = px.imshow(
        correlation_matrix,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        aspect="auto"
    )

    st.plotly_chart(
        style_figure(
            fig,
            "Pearson correlation matrix",
            height=650
        ),
        use_container_width=True
    )

    # ========================================================
    # INTERACTIVE SITE SCREENING
    # ========================================================

    st.subheader("Interactive wind-resource site screening")

    st.markdown(
        """
        Adjust the resource and terrain thresholds to
        investigate potential candidate grid cells.
        """
    )

    required = {
        "wind_speed_100m",
        "power_density_100m",
        "slope_deg"
    }

    if required.issubset(df.columns):

        c1, c2, c3 = st.columns(3)

        with c1:

            min_wind = st.slider(
                "Minimum wind speed (m/s)",
                1.0,
                6.0,
                5.0,
                0.1
            )

        with c2:

            min_wpd = st.slider(
                "Minimum power density (W/m²)",
                0,
                200,
                100,
                5
            )

        with c3:

            max_slope = st.slider(
                "Maximum mean slope (degrees)",
                5,
                60,
                15,
                1
            )

        candidates = df[
            (df["wind_speed_100m"] >= min_wind)
            & (df["power_density_100m"] >= min_wpd)
            & (df["slope_deg"] <= max_slope)
        ].copy()

        c1, c2 = st.columns(2)

        c1.metric(
            "Candidate grid cells",
            f"{len(candidates):,}"
        )

        c2.metric(
            "Fraction of study grid",
            f"{100 * len(candidates) / len(df):.3f}%"
        )

        if candidates.empty:

            st.warning(
                "No grid cells satisfy the selected thresholds. "
                "Adjust the screening parameters to explore "
                "alternative scenarios."
            )

        else:

            fig = px.scatter_map(
                candidates,
                lat="latitude",
                lon="longitude",
                color="wind_speed_100m",
                color_continuous_scale="Turbo",
                hover_data=[
                    "power_density_100m",
                    "elevation_m",
                    "slope_deg"
                ],
                map_style="carto-darkmatter",
                zoom=9,
                center={
                    "lat": 27.625,
                    "lon": 86.0
                }
            )

            fig.update_traces(
                marker=dict(size=12)
            )

            fig.update_layout(
                height=550,
                margin=dict(l=0, r=0, t=0, b=0)
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            candidates = candidates.sort_values(
                "power_density_100m",
                ascending=False
            )

            table_columns = [
                "latitude",
                "longitude",
                "wind_speed_100m",
                "power_density_100m",
                "elevation_m",
                "slope_deg"
            ]

            st.dataframe(
                candidates[table_columns].round(4),
                hide_index=True,
                use_container_width=True
            )

            download_table(
                candidates,
                "sailung_screened_candidates.csv",
                key="terrain_candidates"
            )

    else:

        st.warning(
            "Required wind-resource columns are unavailable."
        )

    st.warning(
        "This is preliminary resource screening, not an "
        "engineering feasibility assessment. Road access, "
        "land ownership, environmental restrictions, "
        "geotechnical conditions and grid connectivity "
        "are not evaluated."
    )

    research_notice()
