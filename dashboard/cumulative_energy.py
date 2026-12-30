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
    download_table,
    HORIZON_LABELS,
    MODEL_COLORS
)


PERIOD_LABELS = {
    "Daily": "Daily — 24 hours",
    "Weekly": "Weekly — 168 hours",
    "Monthly_30d": "Monthly — 720 hours"
}


def render():

    page_header(
        "Cumulative Wind Energy Assessment",
        """
        Evaluate aggregated turbine energy forecasts,
        cumulative production errors and long-term
        energy prediction performance.
        """
    )

    metrics = load_summary(
        "cumulative_energy_metrics.csv"
    ).copy()

    selected = load_summary(
        "cumulative_energy_selected_models.csv"
    ).copy()

    annual = load_summary(
        "cumulative_energy_annual.csv"
    ).copy()

    total = load_summary(
        "cumulative_energy_total_bias.csv"
    ).copy()

    # ========================================================
    # SCIENTIFIC FRAMEWORK
    # ========================================================

    st.latex(
        r"E_W=\sum_{t\in W}P_t\Delta t"
    )

    st.latex(
        r"\widehat{E}_{W,h}="
        r"\sum_{t\in W}\widehat{E}_{t|t-h}"
    )

    st.markdown(
        """
        Hourly energy predictions are aggregated into
        non-overlapping daily, weekly and 30-day windows.

        All forecast horizons are evaluated over a common
        historical target period to ensure comparability.
        """
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Common evaluation hours",
        "16,824"
    )

    c2.metric(
        "Reference energy",
        "376.43 MWh"
    )

    c3.metric(
        "Daily windows",
        "701"
    )

    c4.metric(
        "30-day windows",
        "23"
    )

    st.caption(
        "Common evaluation period: "
        "31 January 2024 – 31 December 2025, UTC."
    )

    # ========================================================
    # INTERACTIVE CONTROLS
    # ========================================================

    c1, c2, c3 = st.columns(3)

    with c1:

        horizon = st.selectbox(
            "Forecast horizon",
            list(HORIZON_LABELS),
            format_func=lambda x: HORIZON_LABELS[x]
        )

    with c2:

        period = st.selectbox(
            "Energy aggregation period",
            list(PERIOD_LABELS),
            format_func=lambda x: PERIOD_LABELS[x]
        )

    with c3:

        metric = st.selectbox(
            "Evaluation metric",
            [
                "nrmse_percent",
                "rmse_kwh",
                "mae_kwh",
                "relative_total_bias_percent",
                "baseline_skill_percent",
                "r2"
            ],
            format_func=lambda x: {
                "nrmse_percent": "Normalized RMSE (%)",
                "rmse_kwh": "RMSE (kWh)",
                "mae_kwh": "MAE (kWh)",
                "relative_total_bias_percent": "Total bias (%)",
                "baseline_skill_percent": "Baseline skill (%)",
                "r2": "R²"
            }[x]
        )

    available_models = metrics[
        "model"
    ].unique().tolist()

    defaults = [
        model for model in [
            "Selected_Baseline",
            "Practical_Selected",
            "GRU"
        ]
        if model in available_models
    ]

    models = st.multiselect(
        "Forecasting models",
        available_models,
        default=defaults or available_models
    )

    if not models:

        st.warning("Select at least one model.")
        return

    # ========================================================
    # SELECTED MODEL INDICATORS
    # ========================================================

    practical = selected[
        selected["horizon_hours"].eq(horizon)
        & selected["aggregation_period"].eq(period)
    ]

    if not practical.empty:

        row = practical.iloc[0]

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Practical model NRMSE",
            f"{row['nrmse_percent']:.2f}%"
        )

        c2.metric(
            "Aggregated RMSE",
            f"{row['rmse_kwh']:.2f} kWh"
        )

        c3.metric(
            "Total energy bias",
            f"{row['relative_total_bias_percent']:+.2f}%"
        )

        c4.metric(
            "Baseline skill",
            f"{row['baseline_skill_percent']:+.2f}%"
        )

    # ========================================================
    # AGGREGATED PERFORMANCE COMPARISON
    # ========================================================

    st.subheader("Aggregated energy forecasting performance")

    filtered = metrics[
        metrics["aggregation_period"].eq(period)
        & metrics["model"].isin(models)
    ].copy()

    filtered["Horizon"] = filtered[
        "horizon_hours"
    ].map(HORIZON_LABELS)

    fig = px.bar(
        filtered,
        x="Horizon",
        y=metric,
        color="model",
        barmode="group",
        color_discrete_map=MODEL_COLORS,
        category_orders={
            "Horizon": list(HORIZON_LABELS.values())
        }
    )

    if metric in [
        "relative_total_bias_percent",
        "baseline_skill_percent"
    ]:

        fig.add_hline(
            y=0,
            line_dash="dash"
        )

    st.plotly_chart(
        style_figure(
            fig,
            f"Energy performance — {PERIOD_LABELS[period]}",
            height=500
        ),
        use_container_width=True
    )

    # ========================================================
    # AGGREGATION SENSITIVITY HEATMAP
    # ========================================================

    st.subheader("Aggregation sensitivity")

    heatmap_model = st.selectbox(
        "Heatmap forecasting model",
        models
    )

    heatmap = metrics[
        metrics["model"].eq(heatmap_model)
    ]

    matrix = heatmap.pivot_table(
        index="aggregation_period",
        columns="horizon_hours",
        values="nrmse_percent"
    )

    matrix = matrix.reindex(
        index=list(PERIOD_LABELS),
        columns=list(HORIZON_LABELS)
    )

    matrix.columns = [
        HORIZON_LABELS[h]
        for h in matrix.columns
    ]

    matrix.index = [
        PERIOD_LABELS[p]
        for p in matrix.index
    ]

    fig = px.imshow(
        matrix,
        text_auto=".2f",
        color_continuous_scale="RdYlGn_r",
        aspect="auto",
        labels={
            "color": "NRMSE (%)"
        }
    )

    st.plotly_chart(
        style_figure(
            fig,
            "Normalized error across aggregation periods",
            height=400
        ),
        use_container_width=True
    )

    # ========================================================
    # ENERGY WINDOW TIME SERIES
    # ========================================================

    st.subheader("Interactive aggregated energy time series")

    windows = load_parquet(
        "cumulative_energy_windows.parquet"
    )

    windows = windows[
        windows["horizon_hours"].eq(horizon)
        & windows["aggregation_period"].eq(period)
        & windows["model"].isin(models)
    ].copy()

    windows["window_start"] = pd.to_datetime(
        windows["window_start"],
        utc=True
    )

    windows = windows.sort_values(
        "window_start"
    )

    if windows.empty:

        st.warning(
            "No energy windows available."
        )

    else:

        actual = windows.drop_duplicates(
            subset=["window_start"]
        ).sort_values("window_start")

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=actual["window_start"],
                y=actual["actual_kwh"] / 1000,
                mode="lines",
                name="Reference energy",
                line=dict(
                    color="#F8FAFC",
                    width=3
                )
            )
        )

        for model in models:

            model_data = windows[
                windows["model"].eq(model)
            ]

            fig.add_trace(
                go.Scatter(
                    x=model_data["window_start"],
                    y=model_data["predicted_kwh"] / 1000,
                    mode="lines",
                    name=model.replace("_", " "),
                    line=dict(
                        color=MODEL_COLORS.get(
                            model,
                            "#38BDF8"
                        )
                    )
                )
            )

        fig.update_yaxes(
            title="Aggregated energy (MWh)"
        )

        fig.update_xaxes(
            rangeslider_visible=True
        )

        st.plotly_chart(
            style_figure(
                fig,
                "Reference versus predicted energy",
                height=550
            ),
            use_container_width=True
        )

        # ====================================================
        # CUMULATIVE ENERGY TRAJECTORIES
        # ====================================================

        st.subheader("Cumulative energy trajectories")

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=actual["window_start"],
                y=actual["actual_kwh"].cumsum() / 1000,
                mode="lines",
                name="Reference cumulative energy",
                line=dict(
                    color="#F8FAFC",
                    width=3
                )
            )
        )

        for model in models:

            model_data = windows[
                windows["model"].eq(model)
            ].sort_values("window_start")

            fig.add_trace(
                go.Scatter(
                    x=model_data["window_start"],
                    y=(
                        model_data["predicted_kwh"]
                        .cumsum() / 1000
                    ),
                    mode="lines",
                    name=model.replace("_", " "),
                    line=dict(
                        color=MODEL_COLORS.get(
                            model,
                            "#38BDF8"
                        )
                    )
                )
            )

        fig.update_yaxes(
            title="Cumulative energy (MWh)"
        )

        st.plotly_chart(
            style_figure(
                fig,
                "Accumulated energy production",
                height=550
            ),
            use_container_width=True
        )

        st.caption(
            "Cumulative trajectories include complete "
            "aggregation windows only. Weekly and 30-day "
            "windows may exclude trailing hours."
        )

        # ====================================================
        # WINDOW ERROR DISTRIBUTION
        # ====================================================

        st.subheader("Aggregated energy error distribution")

        fig = px.box(
            windows,
            x="model",
            y="error_kwh",
            color="model",
            color_discrete_map=MODEL_COLORS,
            labels={
                "error_kwh": "Energy prediction error (kWh)"
            }
        )

        fig.add_hline(
            y=0,
            line_dash="dash"
        )

        st.plotly_chart(
            style_figure(
                fig,
                "Energy error variability"
            ),
            use_container_width=True
        )

    # ========================================================
    # TOTAL ENERGY BIAS
    # ========================================================

    st.subheader("Total energy prediction bias")

    total_filtered = total[
        total["model"].isin(models)
    ].copy()

    total_filtered["Horizon"] = total_filtered[
        "horizon_hours"
    ].map(HORIZON_LABELS)

    fig = px.bar(
        total_filtered,
        x="Horizon",
        y="relative_error_percent",
        color="model",
        barmode="group",
        color_discrete_map=MODEL_COLORS,
        category_orders={
            "Horizon": list(HORIZON_LABELS.values())
        },
        labels={
            "relative_error_percent":
                "Total energy bias (%)"
        }
    )

    fig.add_hline(
        y=0,
        line_dash="dash"
    )

    st.plotly_chart(
        style_figure(
            fig,
            "Total energy bias across forecast horizons"
        ),
        use_container_width=True
    )

    # ========================================================
    # ANNUAL ENERGY PERFORMANCE
    # ========================================================

    st.subheader("Annual energy and capacity factor")

    annual_filtered = annual[
        annual["horizon_hours"].eq(horizon)
        & annual["model"].isin(models)
    ].copy()

    annual_filtered["Year"] = (
        annual_filtered["year"].astype(str)
    )

    left, right = st.columns(2)

    with left:

        fig = px.bar(
            annual_filtered,
            x="Year",
            y="relative_error_percent",
            color="model",
            barmode="group",
            color_discrete_map=MODEL_COLORS,
            labels={
                "relative_error_percent":
                    "Annual energy bias (%)"
            }
        )

        fig.add_hline(
            y=0,
            line_dash="dash"
        )

        st.plotly_chart(
            style_figure(
                fig,
                "Annual energy prediction error"
            ),
            use_container_width=True
        )

    with right:

        fig = px.bar(
            annual_filtered,
            x="Year",
            y="predicted_capacity_factor_percent",
            color="model",
            barmode="group",
            color_discrete_map=MODEL_COLORS,
            labels={
                "predicted_capacity_factor_percent":
                    "Capacity factor (%)"
            }
        )

        st.plotly_chart(
            style_figure(
                fig,
                "Predicted annual capacity factor"
            ),
            use_container_width=True
        )

    st.dataframe(
        annual_filtered.round(4),
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "The 2024 evaluation covers approximately "
        "91.80% of the calendar year. "
        "The 2025 evaluation covers the complete year."
    )

    # ========================================================
    # DATA EXPORT
    # ========================================================

    st.subheader("Cumulative energy research results")

    tables = {
        "Aggregated performance": filtered,
        "Selected model performance": selected,
        "Energy windows": windows,
        "Annual energy": annual_filtered,
        "Total energy bias": total_filtered
    }

    table = st.selectbox(
        "Research results table",
        list(tables)
    )

    results = tables[table]

    st.dataframe(
        results.tail(1000),
        hide_index=True,
        use_container_width=True
    )

    download_table(
        results,
        "sailung_cumulative_energy_results.csv",
        key="cumulative_energy_download"
    )

    # ========================================================
    # SCIENTIFIC INTERPRETATION
    # ========================================================

    st.subheader("Scientific interpretation")

    st.info(
        "Temporal aggregation reduces normalized "
        "energy prediction errors because positive "
        "and negative hourly errors can partially cancel."
    )

    st.warning(
        "The one-hour persistence baseline performs "
        "particularly well for cumulative energy because "
        "its aggregated errors telescope across "
        "consecutive hourly observations."
    )

    st.warning(
        "Small total energy bias does not guarantee "
        "accurate hourly or annual predictions. "
        "Opposing errors across periods may cancel."
    )

    st.caption(
        "These results aggregate rolling fixed-lead "
        "forecasts from separate historical origins. "
        "They do not represent a single-origin "
        "multi-step energy forecast."
    )

    research_notice()
