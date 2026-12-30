import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

from dashboard.utils import (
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
        "Extreme Wind and Energy Forecasting",
        """
        Evaluate the ability of forecasting models to detect
        high-resource events and reproduce their intensity
        across multiple forecast horizons.
        """
    )

    thresholds = load_summary(
        "extreme_event_thresholds.csv"
    )

    detection = load_summary(
        "extreme_event_detection.csv"
    )

    intensity = load_summary(
        "extreme_event_intensity_errors.csv"
    )

    deciles = load_summary(
        "extreme_event_decile_errors.csv"
    )

    # ========================================================
    # INTERACTIVE CONTROLS
    # ========================================================

    c1, c2, c3 = st.columns(3)

    with c1:

        target = st.selectbox(
            "Prediction target",
            list(TARGET_LABELS),
            format_func=lambda x: TARGET_LABELS[x]
        )

    with c2:

        threshold_name = st.selectbox(
            "Extreme-event threshold",
            ["P90", "P95", "P99"],
            index=1
        )

    with c3:

        horizon = st.selectbox(
            "Forecast horizon",
            list(HORIZON_LABELS),
            format_func=lambda x: HORIZON_LABELS[x]
        )

    unit = TARGET_UNITS[target]

    threshold_row = thresholds[
        thresholds["target"].eq(target)
        & thresholds["threshold_name"].eq(threshold_name)
    ]

    if not threshold_row.empty:

        threshold_value = threshold_row.iloc[0][
            "threshold"
        ]

        st.info(
            f"{threshold_name} training threshold: "
            f"{threshold_value:.4f} {unit}"
        )

    models_available = detection[
        "model"
    ].unique().tolist()

    default_models = [
        model for model in [
            "Selected_Baseline",
            "Practical_Selected",
            "GRU"
        ]
        if model in models_available
    ]

    models = st.multiselect(
        "Forecasting models",
        models_available,
        default=default_models or models_available
    )

    if not models:

        st.warning("Select at least one model.")
        return

    filtered = detection[
        detection["target"].eq(target)
        & detection["threshold_name"].eq(threshold_name)
        & detection["model"].isin(models)
    ].copy()

    filtered["Horizon"] = filtered[
        "horizon_hours"
    ].map(HORIZON_LABELS)

    # ========================================================
    # EXTREME EVENT INDICATORS
    # ========================================================

    practical = detection[
        detection["target"].eq(target)
        & detection["threshold_name"].eq(threshold_name)
        & detection["horizon_hours"].eq(horizon)
        & detection["model"].eq("Practical_Selected")
    ]

    if not practical.empty:

        row = practical.iloc[0]

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Reference extreme events",
            f"{int(row['actual_events']):,}"
        )

        c2.metric(
            "Practical model precision",
            f"{100 * row['precision']:.2f}%"
        )

        c3.metric(
            "Practical model recall",
            f"{100 * row['recall']:.2f}%"
        )

        c4.metric(
            "Practical model F1 score",
            f"{row['f1']:.4f}"
        )

    # ========================================================
    # EXTREME EVENT DETECTION
    # ========================================================

    st.subheader("Extreme-event detection performance")

    metric = st.radio(
        "Detection metric",
        ["precision", "recall", "f1"],
        format_func=lambda x: {
            "precision": "Precision",
            "recall": "Recall",
            "f1": "F1 score"
        }[x],
        horizontal=True
    )

    fig = px.bar(
        filtered,
        x="Horizon",
        y=metric,
        color="model",
        barmode="group",
        color_discrete_map=MODEL_COLORS,
        category_orders={
            "Horizon": list(HORIZON_LABELS.values())
        },
        labels={
            metric: metric.title(),
            "model": "Forecasting model"
        }
    )

    fig.update_yaxes(
        range=[0, 1.05]
    )

    st.plotly_chart(
        style_figure(
            fig,
            f"{threshold_name} extreme-event {metric}",
            height=500
        ),
        use_container_width=True
    )

    # ========================================================
    # METRIC DEFINITIONS
    # ========================================================

    with st.expander("Understanding detection metrics"):

        st.latex(
            r"\mathrm{Precision}="
            r"\frac{TP}{TP+FP}"
        )

        st.latex(
            r"\mathrm{Recall}="
            r"\frac{TP}{TP+FN}"
        )

        st.latex(
            r"F_1="
            r"2\frac{\mathrm{Precision}\times\mathrm{Recall}}"
            r"{\mathrm{Precision}+\mathrm{Recall}}"
        )

        st.markdown(
            """
            Precision measures the proportion of predicted
            extreme events that occur in the reference data.

            Recall measures the proportion of reference
            extreme events successfully detected.

            F1 balances precision and recall.
            """
        )

    # ========================================================
    # DETECTION HEATMAP
    # ========================================================

    st.subheader("Extreme-event detection heatmap")

    heatmap_model = st.selectbox(
        "Heatmap model",
        models
    )

    heatmap = detection[
        detection["target"].eq(target)
        & detection["model"].eq(heatmap_model)
    ]

    matrix = heatmap.pivot_table(
        index="threshold_name",
        columns="horizon_hours",
        values=metric
    )

    matrix = matrix.reindex(
        index=["P90", "P95", "P99"],
        columns=list(HORIZON_LABELS)
    )

    matrix.columns = [
        HORIZON_LABELS[h]
        for h in matrix.columns
    ]

    fig = px.imshow(
        matrix,
        text_auto=".3f",
        color_continuous_scale="RdYlGn",
        zmin=0,
        zmax=1,
        aspect="auto"
    )

    st.plotly_chart(
        style_figure(
            fig,
            "Detection skill across event thresholds",
            height=400
        ),
        use_container_width=True
    )

    # ========================================================
    # EVENT FREQUENCY
    # ========================================================

    st.subheader("Reference versus predicted event frequency")

    event_counts = filtered[
        filtered["horizon_hours"].eq(horizon)
    ].copy()

    if not event_counts.empty:

        fig = px.bar(
            event_counts,
            x="model",
            y=[
                "actual_events",
                "predicted_events"
            ],
            barmode="group",
            labels={
                "model": "Forecasting model",
                "value": "Number of events",
                "variable": "Event count"
            }
        )

        st.plotly_chart(
            style_figure(
                fig,
                f"Event frequency — {HORIZON_LABELS[horizon]}"
            ),
            use_container_width=True
        )

    # ========================================================
    # EXTREME EVENT INTENSITY
    # ========================================================

    st.subheader("Extreme-event intensity errors")

    intensity_filtered = intensity[
        intensity["target"].eq(target)
        & intensity["threshold_name"].eq(threshold_name)
        & intensity["model"].isin(models)
    ].copy()

    intensity_filtered["Horizon"] = (
        intensity_filtered["horizon_hours"]
        .map(HORIZON_LABELS)
    )

    fig = px.bar(
        intensity_filtered,
        x="Horizon",
        y="relative_bias_percent",
        color="model",
        barmode="group",
        color_discrete_map=MODEL_COLORS,
        category_orders={
            "Horizon": list(HORIZON_LABELS.values())
        },
        labels={
            "relative_bias_percent":
                "Relative intensity bias (%)"
        }
    )

    fig.add_hline(
        y=0,
        line_dash="dash"
    )

    st.plotly_chart(
        style_figure(
            fig,
            "Conditional bias during extreme events",
            height=500
        ),
        use_container_width=True
    )

    intensity_horizon = intensity_filtered[
        intensity_filtered["horizon_hours"].eq(horizon)
    ]

    fig = px.bar(
        intensity_horizon,
        x="model",
        y=[
            "actual_mean",
            "predicted_mean"
        ],
        barmode="group",
        labels={
            "model": "Forecasting model",
            "value": f"Mean event intensity ({unit})",
            "variable": "Intensity"
        }
    )

    st.plotly_chart(
        style_figure(
            fig,
            "Reference versus predicted event intensity"
        ),
        use_container_width=True
    )

    st.caption(
        "Intensity errors are evaluated conditional on "
        "the reference target exceeding the selected "
        "training-derived threshold."
    )

    # ========================================================
    # INTENSITY-DEPENDENT MODEL RESPONSE
    # ========================================================

    st.subheader("Intensity-dependent forecasting response")

    decile_filtered = deciles[
        deciles["target"].eq(target)
        & deciles["horizon_hours"].eq(horizon)
        & deciles["model"].isin(models)
    ].copy()

    required = {
        "actual_mean",
        "predicted_mean"
    }

    if (
        required.issubset(decile_filtered.columns)
        and not decile_filtered.empty
    ):

        decile_filtered = decile_filtered.sort_values(
            ["model", "actual_mean"]
        )

        fig = px.line(
            decile_filtered,
            x="actual_mean",
            y="predicted_mean",
            color="model",
            markers=True,
            color_discrete_map=MODEL_COLORS,
            labels={
                "actual_mean":
                    f"Mean reference intensity ({unit})",

                "predicted_mean":
                    f"Mean predicted intensity ({unit})"
            }
        )

        lower = min(
            decile_filtered["actual_mean"].min(),
            decile_filtered["predicted_mean"].min()
        )

        upper = max(
            decile_filtered["actual_mean"].max(),
            decile_filtered["predicted_mean"].max()
        )

        fig.add_shape(
            type="line",
            x0=lower,
            y0=lower,
            x1=upper,
            y1=upper,
            line=dict(
                color="#FFFFFF",
                dash="dash"
            )
        )

        st.plotly_chart(
            style_figure(
                fig,
                "Forecast response across intensity bins",
                height=500
            ),
            use_container_width=True
        )

    else:

        st.dataframe(decile_filtered)

    st.caption(
        "Intensity bins are descriptive test-data groups. "
        "They are not used to train or select models."
    )

    # ========================================================
    # RESEARCH RESULTS
    # ========================================================

    st.subheader("Detailed extreme-event results")

    tables = {
        "Training thresholds": thresholds,
        "Event detection": filtered,
        "Event intensity": intensity_filtered,
        "Intensity-dependent errors": decile_filtered
    }

    table = st.selectbox(
        "Extreme-event research table",
        list(tables)
    )

    results = tables[table]

    st.dataframe(
        results.round(4),
        hide_index=True,
        use_container_width=True
    )

    download_table(
        results,
        "sailung_extreme_event_results.csv",
        key="extreme_event_download"
    )

    # ========================================================
    # SCIENTIFIC INTERPRETATION
    # ========================================================

    st.subheader("Scientific interpretation")

    st.info(
        "Short-horizon models demonstrate considerably "
        "better extreme-event detection than long-horizon "
        "climatological forecasts."
    )

    st.warning(
        "High-intensity wind and energy events are "
        "increasingly underestimated at longer forecast "
        "horizons. Average forecasting performance alone "
        "does not capture this limitation."
    )

    st.caption(
        "Extreme events are statistical percentile "
        "exceedances, not meteorological hazard warnings "
        "or turbine safety thresholds."
    )

    research_notice()
