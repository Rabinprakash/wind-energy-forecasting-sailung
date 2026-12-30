import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from dashboard.utils import (
    load_parquet,
    load_summary,
    style_figure,
    page_header,
    research_notice,
    download_table
)


def render():

    page_header(
        "Wind Resource Statistics",
        """
        Statistical characterization of wind resources,
        directional variability, seasonal patterns
        and atmospheric wind shear.
        """
    )

    df = load_parquet(
        "historical_hourly.parquet"
    ).copy()

    df["timestamp_utc"] = pd.to_datetime(
        df["timestamp_utc"],
        utc=True
    )

    local = df["timestamp_utc"].dt.tz_convert(
        "Asia/Kathmandu"
    )

    df["month"] = local.dt.month
    df["hour"] = local.dt.hour

    df["season"] = df["month"].map({
        12: "Winter",
        1: "Winter",
        2: "Winter",
        3: "Pre-monsoon",
        4: "Pre-monsoon",
        5: "Pre-monsoon",
        6: "Monsoon",
        7: "Monsoon",
        8: "Monsoon",
        9: "Monsoon",
        10: "Post-monsoon",
        11: "Post-monsoon"
    })

    height = st.selectbox(
        "Wind speed reference height",
        [10, 50, 100],
        index=2
    )

    speed_column = f"nasa_wind_speed_{height}m"

    speed = df[speed_column].dropna()

    # ========================================================
    # RESOURCE INDICATORS
    # ========================================================

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Mean wind speed",
        f"{speed.mean():.3f} m/s"
    )

    c2.metric(
        "Maximum wind speed",
        f"{speed.max():.3f} m/s"
    )

    c3.metric(
        "95th percentile",
        f"{speed.quantile(0.95):.3f} m/s"
    )

    c4.metric(
        "Wind speed ≥ 3 m/s",
        f"{100 * (speed >= 3).mean():.2f}%"
    )

    # ========================================================
    # WIND SPEED DISTRIBUTION
    # ========================================================

    st.subheader("Wind speed probability distribution")

    fig = px.histogram(
        df,
        x=speed_column,
        nbins=80,
        histnorm="probability density",
        color_discrete_sequence=["#38BDF8"],
        labels={
            speed_column: "Wind speed (m/s)"
        }
    )

    if height == 100:

        x = np.linspace(
            0.001,
            speed.max(),
            400
        )

        # Previously fitted parameters from the
        # complete historical wind resource analysis.

        k = 2.2082
        c = 2.5913

        weibull = (
            (k / c)
            * (x / c) ** (k - 1)
            * np.exp(-(x / c) ** k)
        )

        rayleigh_scale = 2.5414

        rayleigh = (
            2 * x / rayleigh_scale**2
            * np.exp(
                -(x / rayleigh_scale)**2
            )
        )

        fig.add_trace(
            go.Scatter(
                x=x,
                y=weibull,
                mode="lines",
                name="Weibull fit",
                line=dict(
                    color="#10B981",
                    width=3
                )
            )
        )

        fig.add_trace(
            go.Scatter(
                x=x,
                y=rayleigh,
                mode="lines",
                name="Rayleigh fit",
                line=dict(
                    color="#F59E0B",
                    width=3,
                    dash="dash"
                )
            )
        )

    st.plotly_chart(
        style_figure(
            fig,
            f"Wind speed distribution at {height} m",
            height=500
        ),
        use_container_width=True
    )

    if height == 100:

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Weibull shape parameter",
            "2.2082"
        )

        c2.metric(
            "Weibull scale parameter",
            "2.5913 m/s"
        )

        c3.metric(
            "Weibull KS statistic",
            "0.0271"
        )

        st.caption(
            "Distribution parameters were fitted during "
            "the original full-period analysis using "
            "positive wind speeds."
        )

    # ========================================================
    # WIND ROSE
    # ========================================================

    st.subheader("Interactive wind rose")

    if "wind_direction_deg" in df.columns:

        rose_type = st.radio(
            "Wind rose type",
            [
                "Wind frequency",
                "Wind power density contribution"
            ],
            horizontal=True
        )

        rose = df[
            df[speed_column] >= 0.5
        ].copy()

        directions = [
            "N", "NNE", "NE", "ENE",
            "E", "ESE", "SE", "SSE",
            "S", "SSW", "SW", "WSW",
            "W", "WNW", "NW", "NNW"
        ]

        direction_index = (
            np.floor(
                (
                    rose["wind_direction_deg"]
                    + 11.25
                ) / 22.5
            ) % 16
        )

        rose["direction"] = direction_index.map(
            dict(enumerate(directions))
        )

        rose["speed_class"] = pd.cut(
            rose[speed_column],
            bins=[
                0.5, 1, 2, 3, 4, 5,
                np.inf
            ],
            labels=[
                "0.5–1 m/s",
                "1–2 m/s",
                "2–3 m/s",
                "3–4 m/s",
                "4–5 m/s",
                "≥5 m/s"
            ],
            right=False
        )

        if rose_type == "Wind frequency":

            rose["weight"] = 1.0

        else:

            rose["weight"] = (
                0.5
                * rose["nasa_air_density_moist"]
                * rose[speed_column] ** 3
            )

        grouped = rose.groupby(
            ["direction", "speed_class"],
            observed=False
        )["weight"].sum().reset_index()

        grouped["percentage"] = (
            100 * grouped["weight"]
            / grouped["weight"].sum()
        )

        fig = px.bar_polar(
            grouped,
            r="percentage",
            theta="direction",
            color="speed_class",
            category_orders={
                "direction": directions,
                "speed_class": [
                    "0.5–1 m/s",
                    "1–2 m/s",
                    "2–3 m/s",
                    "3–4 m/s",
                    "4–5 m/s",
                    "≥5 m/s"
                ]
            },
            color_discrete_sequence=[
                "#334155",
                "#64748B",
                "#38BDF8",
                "#10B981",
                "#F59E0B",
                "#EF4444"
            ],
            direction="clockwise",
            start_angle=90
        )

        fig.update_layout(
            template="plotly_dark",
            height=650,
            paper_bgcolor="rgba(0,0,0,0)",
            polar=dict(
                bgcolor="rgba(0,0,0,0)",
                radialaxis=dict(
                    ticksuffix="%"
                )
            )
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.caption(
            "NASA 50 m wind direction is used as a "
            "directional proxy at all selected heights. "
            "Calm conditions below 0.5 m/s are excluded."
        )

    # ========================================================
    # MONTHLY AND SEASONAL VARIABILITY
    # ========================================================

    st.subheader("Monthly and seasonal wind resources")

    monthly = df.groupby(
        "month"
    ).agg(
        mean_speed=(speed_column, "mean"),
        mean_wpd=(
            "nasa_wind_power_density_100m",
            "mean"
        )
    ).reset_index()

    monthly["month_name"] = monthly[
        "month"
    ].map(dict(enumerate([
        "Jan", "Feb", "Mar", "Apr",
        "May", "Jun", "Jul", "Aug",
        "Sep", "Oct", "Nov", "Dec"
    ], start=1)))

    left, right = st.columns(2)

    with left:

        fig = px.bar(
            monthly,
            x="month_name",
            y="mean_speed",
            color="mean_speed",
            color_continuous_scale="Viridis",
            labels={
                "month_name": "Month",
                "mean_speed": "Wind speed (m/s)"
            }
        )

        st.plotly_chart(
            style_figure(
                fig,
                f"Monthly wind speed at {height} m"
            ),
            use_container_width=True
        )

    with right:

        fig = px.bar(
            monthly,
            x="month_name",
            y="mean_wpd",
            color="mean_wpd",
            color_continuous_scale="Turbo",
            labels={
                "month_name": "Month",
                "mean_wpd": "Power density (W/m²)"
            }
        )

        st.plotly_chart(
            style_figure(
                fig,
                "Monthly power density at 100 m"
            ),
            use_container_width=True
        )

    fig = px.box(
        df,
        x="season",
        y=speed_column,
        color="season",
        points=False,
        category_orders={
            "season": [
                "Winter",
                "Pre-monsoon",
                "Monsoon",
                "Post-monsoon"
            ]
        },
        labels={
            speed_column: "Wind speed (m/s)"
        }
    )

    st.plotly_chart(
        style_figure(
            fig,
            "Seasonal wind speed variability"
        ),
        use_container_width=True
    )

    # ========================================================
    # DIURNAL PATTERNS
    # ========================================================

    st.subheader("Diurnal and seasonal wind patterns")

    matrix = df.pivot_table(
        index="month",
        columns="hour",
        values=speed_column,
        aggfunc="mean"
    )

    fig = px.imshow(
        matrix,
        aspect="auto",
        color_continuous_scale="Turbo",
        labels={
            "x": "Local hour",
            "y": "Month",
            "color": "Wind speed (m/s)"
        }
    )

    st.plotly_chart(
        style_figure(
            fig,
            "Month–hour wind resource heatmap",
            height=500
        ),
        use_container_width=True
    )

    # ========================================================
    # WIND SHEAR
    # ========================================================

    st.subheader("Atmospheric wind shear")

    shear = df[
        "nasa_wind_shear_alpha"
    ].dropna()

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Mean shear exponent",
        f"{shear.mean():.4f}"
    )

    c2.metric(
        "Median shear exponent",
        f"{shear.median():.4f}"
    )

    c3.metric(
        "Negative adjusted shear",
        f"{100 * (shear < 0).mean():.2f}%"
    )

    st.latex(
        r"v(z)=v(z_0)"
        r"\left(\frac{z}{z_0}\right)^\alpha"
    )

    fig = px.histogram(
        df,
        x="nasa_wind_shear_alpha",
        nbins=80,
        color_discrete_sequence=["#A78BFA"]
    )

    st.plotly_chart(
        style_figure(
            fig,
            "Adjusted wind shear distribution"
        ),
        use_container_width=True
    )

    # ========================================================
    # SCIENTIFIC TABLES
    # ========================================================

    st.subheader("Wind resource research results")

    tables = {
        "Distribution fitting":
            "wind_distribution_fits.csv",

        "Monthly resource":
            "monthly_wind_resource.csv",

        "Seasonal resource":
            "seasonal_wind_resource.csv",

        "Annual resource":
            "annual_wind_resource.csv",

        "Directional resource":
            "directional_wind_resource.csv"
    }

    table = st.selectbox(
        "Research results table",
        list(tables)
    )

    results = load_summary(
        tables[table]
    )

    st.dataframe(
        results,
        hide_index=True,
        use_container_width=True
    )

    download_table(
        results,
        tables[table],
        key="wind_statistics_download"
    )

    research_notice()
