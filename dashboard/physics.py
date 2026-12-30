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
        "Physical Consistency of Machine Learning Forecasts",
        """
        Compare direct machine learning predictions
        with physically derived wind power density
        and turbine energy forecasts.
        """
    )

    comparison = load_summary(
        "physical_forecast_comparison.csv"
    ).copy()

    consistency = load_summary(
        "physical_consistency_metrics.csv"
    ).copy()

    # ========================================================
    # SCIENTIFIC FRAMEWORK
    # ========================================================

    st.subheader("Physics-informed forecasting framework")

    left, right = st.columns(2)

    with left:

        st.markdown("### Wind power density")

        st.latex(
            r"\mathrm{WPD}=\frac{1}{2}\rho v^3"
        )

        st.latex(
            r"\rho=\frac{p}{R_m T}"
        )

        st.markdown(
            """
            Wind power density is derived from predicted
            wind speed and atmospheric density available
            at the forecast origin.
            """
        )

    with right:

        st.markdown("### Turbine energy production")

        st.latex(
            r"v_{\mathrm{eq}}="
            r"v\left(\frac{\rho}{\rho_0}\right)^{1/3}"
        )

        st.latex(
            r"E=P_{\mathrm{net}}\Delta t"
        )

        st.markdown(
            """
            Physically derived energy forecasts use
            density-adjusted wind speed and the hypothetical
            low-wind turbine power curve.
            """
        )

    st.info(
        "Direct forecasts predict wind power density "
        "and energy independently. Physics-derived "
        "forecasts transform predicted wind speed "
        "through atmospheric and turbine equations."
    )

    # ========================================================
    # INTERACTIVE CONTROLS
    # ========================================================

    c1, c2 = st.columns(2)

    with c1:

        target = st.selectbox(
            "Physical prediction target",
            ["power_density", "energy"],
            format_func=lambda x: TARGET_LABELS[x]
        )

    with c2:

        metric = st.selectbox(
            "Comparison metric",
            ["rmse", "mae", "r2", "bias"],
            format_func=lambda x: {
                "rmse": "RMSE",
                "mae": "MAE",
                "r2": "R²",
                "bias": "Prediction bias"
            }[x]
        )

    unit = TARGET_UNITS[target]

    models_available = comparison[
        "model"
    ].unique().tolist()

    defaults = [
        model for model in [
            "Practical_Selected",
            "GRU",
            "Selected_Baseline"
        ]
        if model in models_available
    ]

    models = st.multiselect(
        "Forecasting models",
        models_available,
        default=defaults or models_available
    )

    if not models:

        st.warning("Select at least one model.")
        return

    filtered = comparison[
        comparison["target"].eq(target)
        & comparison["model"].isin(models)
    ].copy()

    filtered["Horizon"] = filtered[
        "horizon_hours"
    ].map(HORIZON_LABELS)

    direct_column = f"direct_{metric}"
    physical_column = f"physical_{metric}"

    metric_label = (
        "R²"
        if metric == "r2"
        else f"{metric.upper()} ({unit})"
    )

    # ========================================================
    # DIRECT VERSUS PHYSICAL PERFORMANCE
    # ========================================================

    st.subheader("Direct versus physics-derived forecasts")

    long = filtered.melt(
        id_vars=[
            "model",
            "Horizon",
            "horizon_hours"
        ],
        value_vars=[
            direct_column,
            physical_column
        ],
        var_name="Forecast method",
        value_name="Performance"
    )

    long["Forecast method"] = long[
        "Forecast method"
    ].map({
        direct_column: "Direct prediction",
        physical_column: "Physics-derived prediction"
    })

    fig = px.bar(
        long,
        x="Horizon",
        y="Performance",
        color="Forecast method",
        facet_col="model",
        facet_col_wrap=2,
        barmode="group",
        color_discrete_map={
            "Direct prediction": "#38BDF8",
            "Physics-derived prediction": "#10B981"
        },
        category_orders={
            "Horizon": list(HORIZON_LABELS.values())
        },
        labels={
            "Performance": metric_label
        }
    )

    fig.for_each_annotation(
        lambda annotation: annotation.update(
            text=annotation.text.replace("model=", "")
        )
    )

    st.plotly_chart(
        style_figure(
            fig,
            "Forecasting method comparison",
            height=max(
                500,
                350 * ((len(models) + 1) // 2)
            )
        ),
        use_container_width=True
    )

    # ========================================================
    # PHYSICAL RMSE IMPROVEMENT
    # ========================================================

    st.subheader("Physics-derived RMSE improvement")

    fig = px.bar(
        filtered,
        x="Horizon",
        y="physical_rmse_improvement_percent",
        color="model",
        barmode="group",
        color_discrete_map=MODEL_COLORS,
        category_orders={
            "Horizon": list(HORIZON_LABELS.values())
        },
        labels={
            "physical_rmse_improvement_percent":
                "Physical RMSE improvement (%)"
        }
    )

    fig.add_hline(
        y=0,
        line_dash="dash"
    )

    st.plotly_chart(
        style_figure(
            fig,
            "Physical transformation versus direct prediction",
            height=500
        ),
        use_container_width=True
    )

    st.caption(
        "Positive improvement indicates lower RMSE "
        "for the physics-derived forecast. Negative "
        "values favor direct prediction."
    )

    # ========================================================
    # PHYSICAL CONSISTENCY DIAGNOSTICS
    # ========================================================

    st.subheader("Physical consistency diagnostics")

    horizon = st.selectbox(
        "Diagnostic forecast horizon",
        list(HORIZON_LABELS),
        format_func=lambda x: HORIZON_LABELS[x]
    )

    diagnostics = consistency[
        consistency["horizon_hours"].eq(horizon)
        & consistency["model"].isin(models)
    ].copy()

    practical = consistency[
        consistency["horizon_hours"].eq(horizon)
        & consistency["model"].eq("Practical_Selected")
    ]

    if not practical.empty:

        row = practical.iloc[0]

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "WPD disagreement MAE",
            f"{row['wpd_disagreement_mae']:.3f} W/m²"
        )

        c2.metric(
            "Energy disagreement MAE",
            f"{row['energy_disagreement_mae']:.3f} kWh"
        )

        c3.metric(
            "Energy above capacity",
            f"{int(row['energy_above_capacity_count']):,}"
        )

        c4.metric(
            "Negative energy predictions",
            f"{int(row['negative_energy_count']):,}"
        )

    disagreement_columns = [
        "wpd_disagreement_mae",
        "energy_disagreement_mae"
    ]

    left, right = st.columns(2)

    for container, column, title, ylabel in [
        (
            left,
            disagreement_columns[0],
            "Wind power density disagreement",
            "MAE (W/m²)"
        ),
        (
            right,
            disagreement_columns[1],
            "Energy disagreement",
            "MAE (kWh)"
        )
    ]:

        with container:

            fig = px.bar(
                diagnostics,
                x="model",
                y=column,
                color="model",
                color_discrete_map=MODEL_COLORS,
                text_auto=".3f",
                labels={
                    column: ylabel
                }
            )

            st.plotly_chart(
                style_figure(fig, title),
                use_container_width=True
            )

    # ========================================================
    # PHYSICAL BOUNDARY CHECKS
    # ========================================================

    st.subheader("Physical boundary checks")

    boundary_columns = [
        "negative_speed_count",
        "negative_wpd_count",
        "negative_energy_count",
        "energy_above_capacity_count",
        "positive_energy_below_cut_in_count",
        "positive_energy_above_cut_out_count"
    ]

    available = [
        column for column in boundary_columns
        if column in diagnostics.columns
    ]

    st.dataframe(
        diagnostics[
            ["model", "observations"] + available
        ],
        hide_index=True,
        use_container_width=True
    )

    st.warning(
        "Positive expected energy below the predicted "
        "mean cut-in wind speed does not necessarily "
        "constitute a physical violation. Nonlinear "
        "transformations of expected wind speed and "
        "expected energy need not agree."
    )

    # ========================================================
    # SCIENTIFIC RESULTS
    # ========================================================

    st.subheader("Detailed physical consistency results")

    table = st.radio(
        "Results table",
        [
            "Direct versus physical comparison",
            "Physical consistency diagnostics"
        ],
        horizontal=True
    )

    results = (
        filtered
        if table == "Direct versus physical comparison"
        else diagnostics
    )

    st.dataframe(
        results.round(4),
        hide_index=True,
        use_container_width=True
    )

    download_table(
        results,
        "sailung_physical_consistency.csv",
        key="physics_download"
    )

    # ========================================================
    # SCIENTIFIC INTERPRETATION
    # ========================================================

    st.subheader("Scientific interpretation")

    st.info(
        "Direct predictions achieved lower test RMSE "
        "than physics-derived predictions in all ten "
        "practical target–horizon comparisons."
    )

    st.markdown(
        """
        Physical transformations provide valuable
        interpretability, but their nonlinear dependence
        on wind speed can amplify forecasting errors.

        The project therefore retains direct predictions
        for its validation-based practical forecasting
        framework.
        """
    )

    st.caption(
        "Atmospheric density at the forecast origin "
        "is used for physical reconstruction. Future "
        "target-time density is not supplied to the model."
    )

    research_notice()
