import streamlit as st
import plotly.express as px

from dashboard.utils import (
    load_parquet,
    load_summary,
    load_json,
    style_figure,
    page_header,
    research_notice,
    COLORS
)


def render():

    page_header(
        "Sailung Wind Energy Research",
        """
        ### Physics-Informed Wind Energy Resource Assessment
        ### & Machine Learning Forecasting

        **A case study of complex mountainous terrain in Nepal**

        Research and development by **Rabin Prakash Dahal**
        """
    )

    project = load_json(
        "project_information.json"
    )

    spatial = load_parquet(
        "spatial_resources.parquet"
    )

    selected = load_summary(
        "final_practical_models.csv"
    )

    wind_1h = selected.loc[
        selected["target"].eq("wind_speed")
        & selected["horizon_hours"].eq(1)
    ].iloc[0]

    # ========================================================
    # KEY PERFORMANCE INDICATORS
    # ========================================================

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Historical coverage",
        "20 years",
        "2006–2025",
        delta_color="off"
    )

    c2.metric(
        "Spatial grid cells",
        f"{len(spatial):,}"
    )

    c3.metric(
        "Forecast horizons",
        "5",
        "1 hour – 30 days",
        delta_color="off"
    )

    c4.metric(
        "1-hour wind forecast R²",
        f"{wind_1h['r2']:.4f}"
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Mean 100 m wind speed",
        "2.29 m/s",
        help="NASA-derived temporal wind resource"
    )

    c2.metric(
        "Mean wind power density",
        "10.10 W/m²"
    )

    c3.metric(
        "Low-wind turbine AEP",
        "175.22 MWh",
        help="Hypothetical 1 MW turbine"
    )

    c4.metric(
        "Resource candidates",
        "18",
        help="Initial wind-resource screening, not approved sites"
    )

    st.divider()

    # ========================================================
    # RESEARCH OBJECTIVES
    # ========================================================

    st.subheader("Research objectives")

    st.markdown(
        """
        This project integrates atmospheric physics,
        renewable energy modelling, geospatial analysis
        and machine learning to investigate wind energy
        potential in the Sailung region of Nepal.

        - Assess long-term wind resources and atmospheric conditions.
        - Investigate terrain-dependent spatial wind variability.
        - Estimate hypothetical wind turbine energy production.
        - Compare statistical and machine learning forecasts.
        - Quantify extreme-event prediction and forecast uncertainty.
        - Evaluate cumulative energy production.
        """
    )

    # ========================================================
    # HISTORICAL WIND RESOURCE
    # ========================================================

    st.subheader("Long-term atmospheric resource")

    annual = load_parquet(
        "historical_annual.parquet"
    ).copy()

    annual["year"] = annual[
        "timestamp_utc"
    ].dt.year

    left, right = st.columns(2)

    with left:

        fig = px.line(
            annual,
            x="year",
            y=[
                "nasa_wind_speed_100m",
                "era5_wind_speed_100m"
            ],
            markers=True,
            labels={
                "year": "Year",
                "value": "Wind speed (m/s)",
                "variable": "Dataset"
            }
        )

        fig.for_each_trace(
            lambda trace: trace.update(
                name={
                    "nasa_wind_speed_100m": "NASA POWER",
                    "era5_wind_speed_100m": "ERA5"
                }.get(trace.name, trace.name)
            )
        )

        st.plotly_chart(
            style_figure(
                fig,
                "Annual mean wind speed at 100 m"
            ),
            use_container_width=True
        )

    with right:

        annual["energy_mwh"] = (
            annual["low_wind_energy_kwh"] / 1000
        )

        fig = px.bar(
            annual,
            x="year",
            y="energy_mwh",
            color_discrete_sequence=[
                COLORS["secondary"]
            ],
            labels={
                "year": "Year",
                "energy_mwh": "Energy (MWh)"
            }
        )

        st.plotly_chart(
            style_figure(
                fig,
                "Hypothetical annual turbine energy"
            ),
            use_container_width=True
        )

    st.caption(
        "The historical dashboard dataset excludes the first "
        "168 hours of 2006 because of lag-feature construction."
    )

    # ========================================================
    # MACHINE LEARNING SUMMARY
    # ========================================================

    st.subheader("Forecasting performance")

    wind = selected[
        selected["target"].eq("wind_speed")
    ].copy()

    wind["horizon"] = wind[
        "horizon_hours"
    ].map({
        1: "1h",
        6: "6h",
        24: "24h",
        168: "7d",
        720: "30d"
    })

    left, right = st.columns(2)

    with left:

        fig = px.bar(
            wind,
            x="horizon",
            y="r2",
            color="model",
            text_auto=".3f",
            labels={
                "horizon": "Forecast horizon",
                "r2": "R²",
                "model": "Selected model"
            }
        )

        st.plotly_chart(
            style_figure(
                fig,
                "Selected wind forecasting models"
            ),
            use_container_width=True
        )

    with right:

        fig = px.bar(
            wind,
            x="horizon",
            y="baseline_skill_percent",
            text_auto=".1f",
            color_discrete_sequence=[
                COLORS["primary"]
            ],
            labels={
                "horizon": "Forecast horizon",
                "baseline_skill_percent": "RMSE skill (%)"
            }
        )

        st.plotly_chart(
            style_figure(
                fig,
                "Improvement over statistical baseline"
            ),
            use_container_width=True
        )

    # ========================================================
    # MAIN FINDINGS
    # ========================================================

    st.subheader("Principal scientific findings")

    st.success(
        "Short-term forecasts provide substantial predictive "
        "skill, with one-hour wind-speed R² exceeding 0.96."
    )

    st.info(
        "GRU achieves the lowest test RMSE in seven of the "
        "fifteen target–horizon comparisons."
    )

    st.warning(
        "Long-range deterministic forecasting is limited. "
        "Monthly-hourly climatology is the practical default "
        "for seven-day and thirty-day outlooks."
    )

    st.warning(
        "Grid-scale wind resources are weak. The 18 spatial "
        "resource candidates require detailed field assessment; "
        "none passed the adopted 15-degree mean-slope screen."
    )

    st.subheader("Scientific data sources")

    for source in project["data_sources"]:

        st.markdown(f"- {source}")

    research_notice()
