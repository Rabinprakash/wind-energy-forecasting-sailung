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
        "Machine Learning Forecasting",
        """
        Comparative evaluation of statistical baselines,
        ensemble learning and recurrent neural networks
        for wind energy forecasting.
        """
    )

    metrics = load_summary(
        "final_model_comparison.csv"
    ).copy()

    selected = load_summary(
        "final_practical_models.csv"
    ).copy()

    # ========================================================
    # MODEL PERFORMANCE INDICATORS
    # ========================================================

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("ML architectures", "4")
    c2.metric("Prediction targets", "3")
    c3.metric("Forecast horizons", "5")
    c4.metric("GRU test RMSE wins", "7 / 15")

    st.caption(
        "Training: 2006–2021 | Validation: 2022–2023 "
        "| Independent test period: 2024–2025"
    )

    # ========================================================
    # INTERACTIVE PERFORMANCE COMPARISON
    # ========================================================

    st.subheader("Interactive model comparison")

    c1, c2, c3 = st.columns(3)

    with c1:

        target = st.selectbox(
            "Prediction target",
            list(TARGET_LABELS),
            format_func=lambda x: TARGET_LABELS[x]
        )

    with c2:

        split = st.selectbox(
            "Evaluation dataset",
            ["test", "validation"],
            format_func=str.title
        )

    with c3:

        metric = st.selectbox(
            "Evaluation metric",
            [
                "rmse",
                "mae",
                "r2",
                "bias",
                "baseline_skill_percent"
            ],
            format_func=lambda x: {
                "rmse": "RMSE",
                "mae": "MAE",
                "r2": "R²",
                "bias": "Prediction bias",
                "baseline_skill_percent": "Baseline skill (%)"
            }[x]
        )

    filtered = metrics[
        metrics["target"].eq(target)
        & metrics["split"].eq(split)
    ].copy()

    models = filtered["model"].unique().tolist()

    chosen = st.multiselect(
        "Models to compare",
        models,
        default=models
    )

    filtered = filtered[
        filtered["model"].isin(chosen)
    ].copy()

    filtered["horizon"] = filtered[
        "horizon_hours"
    ].map(HORIZON_LABELS)

    metric_labels = {
        "rmse": f"RMSE ({TARGET_UNITS[target]})",
        "mae": f"MAE ({TARGET_UNITS[target]})",
        "r2": "R²",
        "bias": f"Bias ({TARGET_UNITS[target]})",
        "baseline_skill_percent": "RMSE skill (%)"
    }

    fig = px.bar(
        filtered,
        x="horizon",
        y=metric,
        color="model",
        barmode="group",
        color_discrete_map=MODEL_COLORS,
        category_orders={
            "horizon": list(HORIZON_LABELS.values())
        },
        labels={
            "horizon": "Forecast horizon",
            metric: metric_labels[metric],
            "model": "Forecasting model"
        }
    )

    st.plotly_chart(
        style_figure(
            fig,
            f"{TARGET_LABELS[target]} — "
            f"{metric_labels[metric]}",
            height=550
        ),
        use_container_width=True
    )

    # ========================================================
    # PERFORMANCE HEATMAP
    # ========================================================

    st.subheader("Model performance heatmap")

    if not filtered.empty:

        matrix = filtered.pivot(
            index="model",
            columns="horizon_hours",
            values=metric
        )

        matrix = matrix.reindex(
            columns=list(HORIZON_LABELS)
        )

        matrix.columns = [
            HORIZON_LABELS[h]
            for h in matrix.columns
        ]

        if metric in [
            "r2",
            "baseline_skill_percent"
        ]:

            scale = "RdYlGn"

        elif metric == "bias":

            scale = "RdBu_r"

        else:

            scale = "RdYlGn_r"

        fig = px.imshow(
            matrix,
            text_auto=".3f",
            color_continuous_scale=scale,
            aspect="auto",
            **(
                {"color_continuous_midpoint": 0}
                if metric == "bias"
                else {}
            )
        )

        st.plotly_chart(
            style_figure(
                fig,
                "Performance across forecast horizons",
                height=450
            ),
            use_container_width=True
        )

    # ========================================================
    # PRACTICAL MODEL SELECTION
    # ========================================================

    st.subheader("Validation-based model selection")

    selected_target = selected[
        selected["target"].eq(target)
    ].copy()

    selected_target["Forecast horizon"] = (
        selected_target["horizon_hours"]
        .map(HORIZON_LABELS)
    )

    columns = [
        "Forecast horizon",
        "model",
        "validation_rmse",
        "rmse",
        "mae",
        "r2",
        "baseline_skill_percent"
    ]

    st.dataframe(
        selected_target[columns].round(4),
        hide_index=True,
        use_container_width=True
    )

    st.info(
        "Models are selected using validation RMSE. "
        "The practical selection retains the statistical "
        "baseline when the validation improvement is "
        "less than 1%."
    )

    st.caption(
        "The 1% threshold is a practical selection rule, "
        "not a statistical significance test. "
        "Test performance is not used for model selection."
    )

    # ========================================================
    # MODEL RANKINGS
    # ========================================================

    st.subheader("Overall model rankings")

    rankings = load_summary(
        "final_model_ranking_summary.csv"
    )

    st.dataframe(
        rankings,
        hide_index=True,
        use_container_width=True
    )

    # ========================================================
    # COMPUTATIONAL PERFORMANCE
    # ========================================================

    st.subheader("Computational efficiency")

    computation = load_summary(
        "final_computational_comparison.csv"
    )

    st.dataframe(
        computation,
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "Training runtimes were measured on the local "
        "research computer and are hardware-dependent."
    )

    # ========================================================
    # FEATURE IMPORTANCE
    # ========================================================

    st.subheader("Tree-based model feature importance")

    algorithm = st.radio(
        "Feature importance algorithm",
        ["Random Forest", "XGBoost"],
        horizontal=True
    )

    filename = {
        "Random Forest":
            "random_forest_feature_importance.csv",

        "XGBoost":
            "xgboost_feature_importance.csv"
    }[algorithm]

    importance = load_summary(filename)

    horizon = st.selectbox(
        "Feature importance forecast horizon",
        list(HORIZON_LABELS),
        format_func=lambda x: HORIZON_LABELS[x]
    )

    required = {
        "target",
        "horizon_hours",
        "feature",
        "importance"
    }

    if required.issubset(importance.columns):

        features = importance[
            importance["target"].eq(target)
            & importance["horizon_hours"].eq(horizon)
        ].copy()

        top = features.nlargest(
            20,
            "importance"
        ).sort_values("importance")

        fig = px.bar(
            top,
            x="importance",
            y="feature",
            orientation="h",
            color="importance",
            color_continuous_scale="Viridis"
        )

        st.plotly_chart(
            style_figure(
                fig,
                f"{algorithm} — Top 20 features",
                height=650
            ),
            use_container_width=True
        )

    else:

        st.dataframe(
            importance.head(100),
            use_container_width=True
        )

    st.caption(
        "Feature importance measures model dependence "
        "and should not be interpreted as physical causality."
    )

    # ========================================================
    # SCIENTIFIC RESULTS EXPORT
    # ========================================================

    st.subheader("Detailed evaluation results")

    st.dataframe(
        filtered,
        hide_index=True,
        use_container_width=True
    )

    download_table(
        filtered,
        "sailung_model_comparison.csv",
        key="ml_comparison_download"
    )

    research_notice()
