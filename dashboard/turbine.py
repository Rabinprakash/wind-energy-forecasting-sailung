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
        "Wind Turbine Energy Performance",
        """
        Physics-based estimation of hypothetical turbine
        energy production, capacity factors and sensitivity
        to atmospheric conditions.
        """
    )

    # ========================================================
    # TURBINE PERFORMANCE INDICATORS
    # ========================================================

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Conventional turbine AEP",
        "25.69 MWh"
    )

    c2.metric(
        "Low-wind turbine AEP",
        "175.22 MWh"
    )

    c3.metric(
        "Conventional capacity factor",
        "0.293%"
    )

    c4.metric(
        "Low-wind capacity factor",
        "1.999%"
    )

    st.caption(
        "Variable-shear NASA-derived scenarios from "
        "the original full-period turbine analysis."
    )

    # ========================================================
    # TURBINE CONFIGURATIONS
    # ========================================================

    st.subheader("Hypothetical turbine configurations")

    turbines = pd.DataFrame({
        "Turbine": [
            "Conventional",
            "Low-wind",
            "Distributed",
            "Micro"
        ],
        "Rated power (kW)": [
            1000, 1000, 100, 10
        ],
        "Hub height (m)": [
            100, 100, 50, 20
        ],
        "Cut-in (m/s)": [
            3, 2, 2.5, 2
        ],
        "Rated speed (m/s)": [
            12, 8, 10, 9
        ],
        "Cut-out (m/s)": [
            25, 25, 25, 25
        ],
        "AEP (MWh)": [
            25.685,
            175.222,
            7.018,
            1.534
        ],
        "Capacity factor (%)": [
            0.293,
            1.999,
            0.801,
            1.750
        ]
    })

    st.dataframe(
        turbines,
        hide_index=True,
        use_container_width=True
    )

    left, right = st.columns(2)

    with left:

        fig = px.bar(
            turbines,
            x="Turbine",
            y="AEP (MWh)",
            color="Turbine",
            text_auto=".2f"
        )

        st.plotly_chart(
            style_figure(
                fig,
                "Annual energy production"
            ),
            use_container_width=True
        )

    with right:

        fig = px.bar(
            turbines,
            x="Turbine",
            y="Capacity factor (%)",
            color="Turbine",
            text_auto=".3f"
        )

        st.plotly_chart(
            style_figure(
                fig,
                "Turbine capacity factor"
            ),
            use_container_width=True
        )

    # ========================================================
    # INTERACTIVE TURBINE POWER CURVES
    # ========================================================

    st.subheader("Interactive turbine power curves")

    density = st.slider(
        "Atmospheric density (kg/m³)",
        min_value=0.70,
        max_value=1.30,
        value=0.954,
        step=0.001
    )

    availability = st.slider(
        "Turbine availability (%)",
        80,
        100,
        97
    ) / 100

    electrical_loss = st.slider(
        "Electrical losses (%)",
        0,
        20,
        5
    ) / 100

    speed = np.linspace(
        0,
        30,
        1000
    )

    equivalent_speed = speed * (
        density / 1.225
    ) ** (1 / 3)

    fig = go.Figure()

    for _, turbine in turbines.iterrows():

        rated = turbine["Rated power (kW)"]
        cut_in = turbine["Cut-in (m/s)"]
        rated_speed = turbine["Rated speed (m/s)"]
        cut_out = turbine["Cut-out (m/s)"]

        fraction = (
            equivalent_speed**3 - cut_in**3
        ) / (
            rated_speed**3 - cut_in**3
        )

        fraction = np.clip(
            fraction,
            0,
            1
        )

        operating = (
            (speed >= cut_in)
            & (speed < cut_out)
        )

        power = np.where(
            operating,
            rated * fraction,
            0
        )

        net_power = (
            power
            * availability
            * (1 - electrical_loss)
        )

        fig.add_trace(
            go.Scatter(
                x=speed,
                y=net_power,
                mode="lines",
                name=turbine["Turbine"],
                line=dict(width=3)
            )
        )

    fig.update_xaxes(
        title="Wind speed (m/s)"
    )

    fig.update_yaxes(
        title="Net turbine power (kW)"
    )

    st.plotly_chart(
        style_figure(
            fig,
            "Density-adjusted turbine power curves",
            height=550
        ),
        use_container_width=True
    )

    st.latex(
        r"v_{\mathrm{eq}}="
        r"v\left(\frac{\rho}{\rho_0}\right)^{1/3}"
    )

    st.latex(
        r"P_{\mathrm{net}}="
        r"P_{\mathrm{gross}}A(1-L)"
    )

    st.caption(
        "Interactive curves are illustrative sensitivity "
        "scenarios. Changing the sliders does not modify "
        "the previously calculated historical energy totals."
    )

    # ========================================================
    # HISTORICAL ENERGY PRODUCTION
    # ========================================================

    st.subheader("Historical energy production")

    resolution = st.radio(
        "Energy aggregation",
        ["Daily", "Monthly", "Annual"],
        index=1,
        horizontal=True
    )

    historical = load_parquet(
        f"historical_{resolution.lower()}.parquet"
    ).copy()

    historical["low_wind_energy_mwh"] = (
        historical["low_wind_energy_kwh"]
        / 1000
    )

    historical["conventional_energy_mwh"] = (
        historical["conventional_power_kw"]
        * historical["observed_hours"]
        / 1000
    )

    fig = px.line(
        historical,
        x="timestamp_utc",
        y=[
            "conventional_energy_mwh",
            "low_wind_energy_mwh"
        ],
        labels={
            "timestamp_utc": "Time (UTC)",
            "value": "Energy (MWh)",
            "variable": "Turbine"
        }
    )

    fig.for_each_trace(
        lambda trace: trace.update(
            name={
                "conventional_energy_mwh":
                    "Conventional turbine",

                "low_wind_energy_mwh":
                    "Low-wind turbine"
            }.get(trace.name, trace.name)
        )
    )

    fig.update_xaxes(
        rangeslider_visible=True
    )

    st.plotly_chart(
        style_figure(
            fig,
            f"{resolution} turbine energy production",
            height=550
        ),
        use_container_width=True
    )

    # ========================================================
    # CAPACITY FACTOR
    # ========================================================

    historical["low_wind_cf_percent"] = (
        100
        * historical["low_wind_energy_kwh"]
        / (
            1000
            * historical["observed_hours"]
        )
    )

    historical["conventional_cf_percent"] = (
        100
        * historical["conventional_power_kw"]
        / 1000
    )

    fig = px.line(
        historical,
        x="timestamp_utc",
        y=[
            "conventional_cf_percent",
            "low_wind_cf_percent"
        ],
        labels={
            "timestamp_utc": "Time (UTC)",
            "value": "Capacity factor (%)"
        }
    )

    fig.for_each_trace(
        lambda trace: trace.update(
            name={
                "conventional_cf_percent":
                    "Conventional turbine",

                "low_wind_cf_percent":
                    "Low-wind turbine"
            }.get(trace.name, trace.name)
        )
    )

    st.plotly_chart(
        style_figure(
            fig,
            "Historical capacity factor"
        ),
        use_container_width=True
    )

    st.latex(
        r"CF=\frac{E}{P_{\mathrm{rated}}T}"
        r"\times100\%"
    )

    # ========================================================
    # MONTHLY RESOURCE CLIMATOLOGY
    # ========================================================

    st.subheader("Seasonal energy production")

    hourly = load_parquet(
        "historical_hourly.parquet",
        columns=[
            "timestamp_utc",
            "conventional_power_kw",
            "low_wind_energy_kwh"
        ]
    ).copy()

    hourly["month"] = (
        hourly["timestamp_utc"]
        .dt.tz_convert("Asia/Kathmandu")
        .dt.month
    )

    monthly = hourly.groupby(
        "month"
    ).agg(
        conventional_mean_hourly_kwh=(
            "conventional_power_kw",
            "mean"
        ),
        low_wind_mean_hourly_kwh=(
            "low_wind_energy_kwh",
            "mean"
        )
    ).reset_index()

    fig = px.bar(
        monthly,
        x="month",
        y=[
            "conventional_mean_hourly_kwh",
            "low_wind_mean_hourly_kwh"
        ],
        barmode="group",
        labels={
            "month": "Local calendar month",
            "value": "Mean hourly energy (kWh)",
            "variable": "Turbine"
        }
    )

    fig.for_each_trace(
        lambda trace: trace.update(
            name={
                "conventional_mean_hourly_kwh":
                    "Conventional",

                "low_wind_mean_hourly_kwh":
                    "Low-wind"
            }.get(trace.name, trace.name)
        )
    )

    st.plotly_chart(
        style_figure(
            fig,
            "Monthly energy production climatology"
        ),
        use_container_width=True
    )

    # ========================================================
    # TURBINE SENSITIVITY ANALYSIS
    # ========================================================

    st.subheader("Turbine sensitivity and research results")

    tables = {
        "Turbine performance summary":
            "turbine_performance_summary.csv",

        "Annual turbine energy":
            "annual_turbine_energy.csv",

        "Monthly turbine energy":
            "monthly_turbine_energy.csv",

        "Seasonal turbine energy":
            "seasonal_turbine_energy.csv",

        "Hub height sensitivity":
            "turbine_hub_height_sensitivity.csv",

        "Atmospheric density sensitivity":
            "turbine_density_sensitivity.csv",

        "Wind speed sensitivity":
            "wind_speed_sensitivity.csv"
    }

    table = st.selectbox(
        "Select turbine research results",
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
        key="turbine_results_download"
    )

    # ========================================================
    # SCIENTIFIC INTERPRETATION
    # ========================================================

    st.subheader("Scientific interpretation")

    st.info(
        "The hypothetical low-wind turbine produces "
        "approximately 6.82 times more annual energy "
        "than the conventional 1 MW configuration "
        "under the variable-shear scenario."
    )

    st.warning(
        "Despite this improvement, the estimated capacity "
        "factor remains approximately 2%. These results "
        "do not establish commercial wind farm feasibility."
    )

    st.caption(
        "The turbine configurations are hypothetical. "
        "Certified manufacturer power curves, wake losses, "
        "icing, turbulence, grid curtailment and measured "
        "turbine production are not included."
    )

    research_notice()
