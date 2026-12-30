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
    HORIZON_LABELS
)


METHOD_COLORS = {
    "Global": "#38BDF8",
    "Seasonal": "#10B981"
}


def render():

    page_header(
        "Probabilistic Forecast Uncertainty",
        """
        Explore empirically calibrated prediction intervals,
        reliability, interval width and seasonal uncertainty
        across multiple forecast horizons.
        """
    )

    # ========================================================
    # SCIENTIFIC FRAMEWORK
    # ========================================================

    st.subheader("Empirical uncertainty calibration")

    st.latex(
        r"e_i=y_i-\hat{y}_i"
    )

    st.latex(
        r"I_{1-\alpha}(x)="
        r"\left["
        r"\hat{y}(x)+Q_{\alpha/2}(e),"
        r"\hat{y}(x)+Q_{1-\alpha/2}(e)"
        r"\right]"
    )

    st.markdown(
        """
        Prediction intervals are constructed using
        residual quantiles from the 2022–2023 validation
        dataset and evaluated on the independent
        2024–2025 test period.
        """
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Calibration methods", "2")
    c2.metric("Nominal coverage levels", "4")
    c3.metric("Forecast horizons", "5")
    c4.metric("Interactive interval levels", "90%, 95%")

    # ========================================================
    # INTERACTIVE CONTROLS
    # ========================================================

    c1, c2, c3, c4 = st.columns(4)

    with c1:

        target = st.selectbox(
            "Prediction target",
            list(TARGET_LABELS),
            format_func=lambda x: TARGET_LABELS[x]
        )

    with c2:

        horizon = st.selectbox(
            "Forecast horizon",
            list(HORIZON_LABELS),
            format_func=lambda x: HORIZON_LABELS[x]
        )

    with c3:

        method = st.selectbox(
            "Calibration method",
            ["Global", "Seasonal"],
            index=1
        )

    with c4:

        level = st.selectbox(
            "Nominal interval coverage",
            [0.90, 0.95],
            format_func=lambda x: f"{100*x:.0f}%"
        )

    unit = TARGET_UNITS[target]

    # ========================================================
    # LOAD PERFORMANCE METRICS
    # ========================================================

    performance = load_summary(
        "uncertainty_selected_models.csv"
    ).copy()

    seasonal = load_summary(
        "uncertainty_seasonal_performance.csv"
    ).copy()

    selected = performance[
        performance["target"].eq(target)
        & performance["horizon_hours"].eq(horizon)
        & performance["method"].eq(method)
        & np.isclose(performance["level"], level)
    ]

    # ========================================================
    # UNCERTAINTY INDICATORS
    # ========================================================

    if not selected.empty:

        row = selected.iloc[0]

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Nominal coverage",
            f"{100 * level:.0f}%"
        )

        c2.metric(
            "Empirical coverage",
            f"{row['empirical_coverage_percent']:.2f}%",
            delta=(
                f"{row['coverage_error_pp']:+.2f} pp"
            ),
            delta_color="off"
        )

        c3.metric(
            "Mean interval width",
            f"{row['mean_interval_width']:.3f} {unit}"
        )

        c4.metric(
            "Mean interval score",
            f"{row['mean_interval_score']:.3f}"
        )

        if row["coverage_error_pp"] < 0:

            st.warning(
                "Empirical coverage is below nominal "
                "coverage for this configuration."
            )

    # ========================================================
    # INTERACTIVE PREDICTION INTERVALS
    # ========================================================

    st.subheader("Interactive prediction interval explorer")

    intervals = load_parquet(
        "forecast_intervals.parquet"
    )

    df = intervals[
        intervals["target"].eq(target)
        & intervals["horizon_hours"].eq(horizon)
        & intervals["method"].eq(method)
        & np.isclose(intervals["level"], level)
    ].copy()

    if df.empty:

        st.warning("No interval records available.")
        return

    df["target_timestamp"] = pd.to_datetime(
        df["target_timestamp"],
        utc=True
    )

    df = df.sort_values("target_timestamp")

    minimum = df["target_timestamp"].min().date()
    maximum = df["target_timestamp"].max().date()

    default_start = max(
        minimum,
        maximum - pd.Timedelta(days=14)
    )

    dates = st.date_input(
        "Prediction interval date range (UTC)",
        value=(default_start, maximum),
        min_value=minimum,
        max_value=maximum,
        key=f"uncertainty_dates_{target}_{horizon}"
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

        st.warning("No observations in this date range.")
        return

    model_name = str(
        filtered["selected_model"].iloc[0]
    )

    st.caption(
        f"Validation-based selected model: "
        f"{model_name.replace('_', ' ')}"
    )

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

    filtered["covered"] = (
        (filtered["actual"] >= filtered["lower"])
        & (filtered["actual"] <= filtered["upper"])
    )

    filtered["interval_width"] = (
        filtered["upper"] - filtered["lower"]
    )

    # ========================================================
    # PREDICTION INTERVAL CHART
    # ========================================================

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=filtered["display_time"],
            y=filtered["lower"],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip"
        )
    )

    fig.add_trace(
        go.Scatter(
            x=filtered["display_time"],
            y=filtered["upper"],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(56,189,248,0.22)",
            name=f"{100*level:.0f}% prediction interval"
        )
    )

    fig.add_trace(
        go.Scatter(
            x=filtered["display_time"],
            y=filtered["prediction"],
            mode="lines",
            name="Point forecast",
            line=dict(
                color="#38BDF8",
                width=2
            )
        )
    )

    fig.add_trace(
        go.Scatter(
            x=filtered["display_time"],
            y=filtered["actual"],
            mode="lines",
            name="Reference target",
            line=dict(
                color="#F8FAFC",
                width=2
            )
        )
    )

    missed = filtered[
        ~filtered["covered"]
    ]

    show_missed = st.checkbox(
        "Highlight observations outside the interval",
        value=True
    )

    if show_missed:

        fig.add_trace(
            go.Scatter(
                x=missed["display_time"],
                y=missed["actual"],
                mode="markers",
                name="Outside interval",
                marker=dict(
                    color="#EF4444",
                    size=5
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
            f"{HORIZON_LABELS[horizon]} ahead — "
            f"{100*level:.0f}% prediction interval",
            height=600
        ),
        use_container_width=True
    )

    # ========================================================
    # SELECTED PERIOD COVERAGE
    # ========================================================

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Selected-period observations",
        f"{len(filtered):,}"
    )

    c2.metric(
        "Selected-period coverage",
        f"{100 * filtered['covered'].mean():.2f}%"
    )

    c3.metric(
        "Mean interval width",
        f"{filtered['interval_width'].mean():.3f} {unit}"
    )

    c4.metric(
        "Outside interval",
        f"{len(missed):,}"
    )

    # ========================================================
    # RELIABILITY DIAGRAM
    # ========================================================

    st.subheader("Prediction interval reliability")

    reliability = performance[
        performance["target"].eq(target)
        & performance["horizon_hours"].eq(horizon)
    ].copy()

    reliability = reliability.sort_values(
        "nominal_coverage_percent"
    )

    fig = px.line(
        reliability,
        x="nominal_coverage_percent",
        y="empirical_coverage_percent",
        color="method",
        markers=True,
        color_discrete_map=METHOD_COLORS,
        labels={
            "nominal_coverage_percent":
                "Nominal coverage (%)",

            "empirical_coverage_percent":
                "Empirical coverage (%)"
        }
    )

    fig.add_trace(
        go.Scatter(
            x=[75, 100],
            y=[75, 100],
            mode="lines",
            name="Perfect calibration",
            line=dict(
                color="#FFFFFF",
                dash="dash"
            )
        )
    )

    st.plotly_chart(
        style_figure(
            fig,
            "Nominal versus empirical coverage",
            height=500
        ),
        use_container_width=True
    )

    st.caption(
        "The reliability diagram includes all four "
        "evaluated coverage levels: 80%, 90%, 95% and 99%."
    )

    # ========================================================
    # COVERAGE AND INTERVAL WIDTH
    # ========================================================

    st.subheader("Coverage and uncertainty across horizons")

    comparison = performance[
        performance["target"].eq(target)
        & np.isclose(performance["level"], level)
    ].copy()

    comparison["Horizon"] = comparison[
        "horizon_hours"
    ].map(HORIZON_LABELS)

    left, right = st.columns(2)

    with left:

        fig = px.bar(
            comparison,
            x="Horizon",
            y="empirical_coverage_percent",
            color="method",
            barmode="group",
            color_discrete_map=METHOD_COLORS,
            category_orders={
                "Horizon": list(HORIZON_LABELS.values())
            },
            labels={
                "empirical_coverage_percent":
                    "Empirical coverage (%)"
            }
        )

        fig.add_hline(
            y=100 * level,
            line_dash="dash",
            line_color="#FFFFFF"
        )

        st.plotly_chart(
            style_figure(
                fig,
                "Prediction interval coverage"
            ),
            use_container_width=True
        )

    with right:

        fig = px.bar(
            comparison,
            x="Horizon",
            y="mean_interval_width",
            color="method",
            barmode="group",
            color_discrete_map=METHOD_COLORS,
            category_orders={
                "Horizon": list(HORIZON_LABELS.values())
            },
            labels={
                "mean_interval_width":
                    f"Mean interval width ({unit})"
            }
        )

        st.plotly_chart(
            style_figure(
                fig,
                "Forecast uncertainty width"
            ),
            use_container_width=True
        )

    # ========================================================
    # INTERVAL SCORE
    # ========================================================

    st.subheader("Prediction interval quality")

    st.latex(
        r"IS_\alpha=(U-L)"
        r"+\frac{2}{\alpha}(L-y)"
        r"\mathbf{1}_{y<L}"
        r"+\frac{2}{\alpha}(y-U)"
        r"\mathbf{1}_{y>U}"
    )

    fig = px.bar(
        comparison,
        x="Horizon",
        y="mean_interval_score",
        color="method",
        barmode="group",
        color_discrete_map=METHOD_COLORS,
        category_orders={
            "Horizon": list(HORIZON_LABELS.values())
        },
        labels={
            "mean_interval_score": "Mean interval score"
        }
    )

    st.plotly_chart(
        style_figure(
            fig,
            "Interval score comparison"
        ),
        use_container_width=True
    )

    st.caption(
        "Lower interval scores are preferable. "
        "The score penalizes both unnecessarily wide "
        "intervals and observations outside the interval."
    )

    # ========================================================
    # SEASONAL CALIBRATION
    # ========================================================

    st.subheader("Seasonal uncertainty performance")

    seasonal_filtered = seasonal[
        seasonal["target"].eq(target)
        & seasonal["horizon_hours"].eq(horizon)
        & np.isclose(seasonal["level"], level)
    ].copy()

    if "model" in seasonal_filtered.columns:

        seasonal_filtered = seasonal_filtered[
            seasonal_filtered["model"].eq(model_name)
        ]

    if seasonal_filtered.empty:

        st.info(
            "Seasonal results for this model label "
            "are not available."
        )

    else:

        fig = px.bar(
            seasonal_filtered,
            x="season",
            y="empirical_coverage_percent",
            color="method",
            barmode="group",
            color_discrete_map=METHOD_COLORS,
            category_orders={
                "season": [
                    "Winter",
                    "Pre-monsoon",
                    "Monsoon",
                    "Post-monsoon"
                ]
            },
            labels={
                "empirical_coverage_percent":
                    "Empirical coverage (%)"
            }
        )

        fig.add_hline(
            y=100 * level,
            line_dash="dash"
        )

        st.plotly_chart(
            style_figure(
                fig,
                "Seasonal prediction interval coverage"
            ),
            use_container_width=True
        )

    # ========================================================
    # UNCERTAINTY RESULTS
    # ========================================================

    st.subheader("Detailed uncertainty results")

    table = st.radio(
        "Results table",
        [
            "Calibration performance",
            "Seasonal performance",
            "Selected prediction intervals"
        ],
        horizontal=True
    )

    tables = {
        "Calibration performance": comparison,
        "Seasonal performance": seasonal_filtered,
        "Selected prediction intervals": filtered
    }

    results = tables[table]

    st.dataframe(
        results.tail(1000),
        hide_index=True,
        use_container_width=True
    )

    download_table(
        results,
        f"sailung_uncertainty_{target}_{horizon}h.csv",
        key="uncertainty_download"
    )

    # ========================================================
    # SCIENTIFIC INTERPRETATION
    # ========================================================

    st.subheader("Scientific interpretation")

    st.info(
        "Seasonal calibration achieved lower mean "
        "interval scores than global calibration in "
        "all fifteen practical target–horizon "
        "comparisons at the 90% nominal level."
    )

    st.warning(
        "Empirical intervals exhibit undercoverage. "
        "Nominal coverage is therefore not guaranteed "
        "for future observations."
    )

    st.caption(
        "These are pointwise empirical prediction intervals, "
        "not simultaneous confidence bands. Temporal "
        "dependence, distribution shifts and reuse of the "
        "validation period for model selection limit "
        "formal coverage guarantees."
    )

    research_notice()
