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
    TARGET_LABELS,
    TARGET_UNITS,
    HORIZON_LABELS,
    MODEL_COLORS
)


def render():

    page_header(
        "Interactive Forecast Explorer",
        """
        Explore historical out-of-sample forecasts,
        model errors and predictive performance
        during the independent test period.
        """
    )

    st.info(
        "These are precomputed historical forecasts "
        "from 2024–2025, not live weather predictions."
    )

    # ========================================================
    # FORECAST SELECTION
    # ========================================================

    c1, c2 = st.columns(2)

    with c1:

        target = st.selectbox(
            "Forecast target",
            list(TARGET_LABELS),
            format_func=lambda x: TARGET_LABELS[x]
        )

    with c2:

        horizon = st.selectbox(
            "Forecast horizon",
            list(HORIZON_LABELS),
            format_func=lambda x: HORIZON_LABELS[x]
        )

    unit = TARGET_UNITS[target]

    df = load_parquet(
        "historical_forecasts.parquet"
    )

    df = df[
        df["target"].eq(target)
        & df["horizon_hours"].eq(horizon)
    ].copy()

    df["target_timestamp"] = pd.to_datetime(
        df["target_timestamp"],
        utc=True
    )

    df["forecast_origin"] = pd.to_datetime(
        df["forecast_origin"],
        utc=True
    )

    df = df.sort_values(
        "target_timestamp"
    )

    if df.empty:

        st.warning("No forecast records available.")
        return

    # ========================================================
    # PRACTICAL MODEL
    # ========================================================

    selected = load_summary(
        "final_practical_models.csv"
    )

    practical = selected[
        selected["target"].eq(target)
        & selected["horizon_hours"].eq(horizon)
    ].iloc[0]

    practical_name = practical["model"]

    available_models = [
        "Selected_Baseline",
        "Random_Forest",
        "XGBoost",
        "LSTM",
        "GRU"
    ]

    available_models = [
        model for model in available_models
        if model in df.columns
    ]

    practical_column = (
        practical_name
        if practical_name in available_models
        else "Selected_Baseline"
    )

    st.success(
        f"Validation-based practical model: "
        f"{practical_name.replace('_', ' ')}"
    )

    # ========================================================
    # DATE RANGE AND MODELS
    # ========================================================

    minimum = df[
        "target_timestamp"
    ].min().date()

    maximum = df[
        "target_timestamp"
    ].max().date()

    default_start = max(
        minimum,
        maximum - pd.Timedelta(days=14)
    )

    dates = st.date_input(
        "Forecast target date range (UTC)",
        value=(default_start, maximum),
        min_value=minimum,
        max_value=maximum,
        key=f"forecast_dates_{target}_{horizon}"
    )

    if len(dates) != 2:

        st.info("Select a complete date range.")
        return

    start, end = dates

    filtered = df[
        (df["target_timestamp"] >= pd.Timestamp(
            start, tz="UTC"
        ))
        & (df["target_timestamp"] < pd.Timestamp(
            end, tz="UTC"
        ) + pd.Timedelta(days=1))
    ].copy()

    if filtered.empty:

        st.warning("No data in the selected date range.")
        return

    models = st.multiselect(
        "Forecasting models",
        available_models,
        default=list(dict.fromkeys([
            "Selected_Baseline",
            practical_column
        ])),
        format_func=lambda x: x.replace("_", " "),
        key=f"forecast_models_{target}_{horizon}"
    )

    if not models:

        st.warning("Select at least one model.")
        return

    # ========================================================
    # DYNAMIC PERFORMANCE METRICS
    # ========================================================

    actual = filtered["actual"].to_numpy(
        dtype="float64"
    )

    prediction = filtered[
        practical_column
    ].to_numpy(dtype="float64")

    error = prediction - actual

    rmse = np.sqrt(
        np.mean(error**2)
    )

    mae = np.mean(
        np.abs(error)
    )

    denominator = np.sum(
        (actual - actual.mean())**2
    )

    r2 = (
        1 - np.sum(error**2) / denominator
        if denominator > 0
        else np.nan
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Forecast observations",
        f"{len(filtered):,}"
    )

    c2.metric(
        "Practical model RMSE",
        f"{rmse:.3f} {unit}"
    )

    c3.metric(
        "Practical model MAE",
        f"{mae:.3f} {unit}"
    )

    c4.metric(
        "Practical model R²",
        f"{r2:.4f}"
    )

    # ========================================================
    # INTERACTIVE FORECAST TIME SERIES
    # ========================================================

    st.subheader("Reference versus predicted values")

    timezone = st.radio(
        "Display timezone",
        ["UTC", "Asia/Kathmandu"],
        horizontal=True
    )

    filtered["display_time"] = filtered[
        "target_timestamp"
    ].dt.tz_convert(
        timezone
    ).dt.tz_localize(None)

    fig = go.Figure()

    fig.add_trace(
        go.Scattergl(
            x=filtered["display_time"],
            y=filtered["actual"],
            mode="lines",
            name="Reference target",
            line=dict(
                color="#F8FAFC",
                width=2.5
            )
        )
    )

    for model in models:

        fig.add_trace(
            go.Scattergl(
                x=filtered["display_time"],
                y=filtered[model],
                mode="lines",
                name=model.replace("_", " "),
                line=dict(
                    color=MODEL_COLORS.get(
                        model,
                        "#38BDF8"
                    ),
                    width=1.8
                )
            )
        )

    fig.update_xaxes(
        title=f"Target time ({timezone})",
        rangeslider_visible=True
    )

    fig.update_yaxes(
        title=f"{TARGET_LABELS[target]} ({unit})"
    )

    st.plotly_chart(
        style_figure(
            fig,
            f"{HORIZON_LABELS[horizon]} ahead forecast",
            height=600
        ),
        use_container_width=True
    )

    # ========================================================
    # MODEL ERROR TIME SERIES
    # ========================================================

    st.subheader("Forecast error evolution")

    fig = go.Figure()

    for model in models:

        residual = (
            filtered[model]
            - filtered["actual"]
        )

        fig.add_trace(
            go.Scattergl(
                x=filtered["display_time"],
                y=residual,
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

    fig.add_hline(
        y=0,
        line_dash="dash",
        line_color="#FFFFFF"
    )

    fig.update_yaxes(
        title=f"Prediction − reference ({unit})"
    )

    st.plotly_chart(
        style_figure(
            fig,
            "Temporal forecast residuals",
            height=450
        ),
        use_container_width=True
    )

    # ========================================================
    # SCATTER AND RESIDUAL DISTRIBUTION
    # ========================================================

    diagnostic_model = st.selectbox(
        "Diagnostic model",
        models,
        format_func=lambda x: x.replace("_", " ")
    )

    filtered["residual"] = (
        filtered[diagnostic_model]
        - filtered["actual"]
    )

    left, right = st.columns(2)

    with left:

        fig = px.scatter(
            filtered,
            x="actual",
            y=diagnostic_model,
            opacity=0.45,
            render_mode="webgl",
            labels={
                "actual": f"Reference ({unit})",
                diagnostic_model: f"Prediction ({unit})"
            }
        )

        lower = min(
            filtered["actual"].min(),
            filtered[diagnostic_model].min()
        )

        upper = max(
            filtered["actual"].max(),
            filtered[diagnostic_model].max()
        )

        fig.add_trace(
            go.Scatter(
                x=[lower, upper],
                y=[lower, upper],
                mode="lines",
                name="Perfect prediction",
                line=dict(
                    color="#FFFFFF",
                    dash="dash"
                )
            )
        )

        st.plotly_chart(
            style_figure(
                fig,
                "Reference versus prediction"
            ),
            use_container_width=True
        )

    with right:

        fig = px.histogram(
            filtered,
            x="residual",
            nbins=60,
            color_discrete_sequence=[
                "#38BDF8"
            ],
            labels={
                "residual": f"Forecast error ({unit})"
            }
        )

        fig.add_vline(
            x=0,
            line_dash="dash"
        )

        st.plotly_chart(
            style_figure(
                fig,
                "Forecast error distribution"
            ),
            use_container_width=True
        )

    # ========================================================
    # DYNAMIC MODEL COMPARISON
    # ========================================================

    st.subheader("Performance during the selected period")

    records = []

    baseline_error = (
        filtered["Selected_Baseline"]
        .to_numpy(dtype="float64")
        - actual
    )

    baseline_rmse = np.sqrt(
        np.mean(baseline_error**2)
    )

    for model in models:

        pred = filtered[model].to_numpy(
            dtype="float64"
        )

        err = pred - actual

        model_rmse = np.sqrt(
            np.mean(err**2)
        )

        model_r2 = (
            1 - np.sum(err**2) / denominator
            if denominator > 0
            else np.nan
        )

        skill = (
            100 * (
                1 - model_rmse / baseline_rmse
            )
            if baseline_rmse > 0
            else np.nan
        )

        records.append({
            "Model": model.replace("_", " "),
            "Observations": len(filtered),
            "MAE": np.mean(np.abs(err)),
            "RMSE": model_rmse,
            "R²": model_r2,
            "Bias": np.mean(err),
            "Baseline skill (%)": skill
        })

    performance = pd.DataFrame(
        records
    ).sort_values("RMSE")

    st.dataframe(
        performance.round(4),
        hide_index=True,
        use_container_width=True
    )

    fig = px.bar(
        performance,
        x="Model",
        y="RMSE",
        color="Model",
        text_auto=".3f"
    )

    st.plotly_chart(
        style_figure(
            fig,
            f"Selected-period RMSE ({unit})"
        ),
        use_container_width=True
    )

    st.caption(
        "Selected-period rankings are descriptive. "
        "They do not change the validation-based "
        "practical model selection."
    )

    # ========================================================
    # FORECAST DATA EXPORT
    # ========================================================

    st.subheader("Historical forecast records")

    export_columns = [
        "forecast_origin",
        "target_timestamp",
        "actual"
    ] + models

    export = filtered[
        export_columns
    ]

    st.dataframe(
        export.tail(1000),
        hide_index=True,
        use_container_width=True
    )

    download_table(
        export,
        f"sailung_{target}_{horizon}h_forecasts.csv",
        key="forecast_explorer_download"
    )

    st.warning(
        "Each forecast corresponds to a separate historical "
        "forecast origin at the selected fixed lead time. "
        "The displayed series is not a single continuous "
        "multi-step forecast issued at one origin."
    )

    research_notice()
