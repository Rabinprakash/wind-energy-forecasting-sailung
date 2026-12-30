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
        "Temporal Backtesting and Generalization",
        """
        Evaluate forecasting performance across seasons,
        calendar months, years and local hours to identify
        temporal variations in predictive skill.
        """
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Test period", "2024–2025")
    c2.metric("Nepal seasons", "4")
    c3.metric("Forecast horizons", "5")
    c4.metric("Prediction targets", "3")

    st.caption(
        "Fixed trained models evaluated across temporal "
        "subgroups. Models are not retrained during backtesting."
    )

    # ========================================================
    # ANALYSIS CONTROLS
    # ========================================================

    c1, c2, c3 = st.columns(3)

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
            index=2,
            format_func=lambda x: HORIZON_LABELS[x]
        )

    with c3:

        metric = st.selectbox(
            "Performance metric",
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

    unit = TARGET_UNITS[target]

    metric_label = {
        "rmse": f"RMSE ({unit})",
        "mae": f"MAE ({unit})",
        "r2": "R²",
        "bias": f"Bias ({unit})",
        "baseline_skill_percent": "RMSE skill (%)"
    }[metric]

    # ========================================================
    # LOAD BACKTESTING TABLES
    # ========================================================

    monthly = load_summary(
        "backtesting_monthly_metrics.csv"
    ).copy()

    seasonal = load_summary(
        "backtesting_seasonal_metrics.csv"
    ).copy()

    annual = load_summary(
        "backtesting_annual_metrics.csv"
    ).copy()

    hourly = load_summary(
        "backtesting_hourly_metrics.csv"
    ).copy()

    diurnal = load_summary(
        "backtesting_diurnal_metrics.csv"
    ).copy()

    available_models = monthly[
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

    def filter_data(df):

        return df[
            df["target"].eq(target)
            & df["horizon_hours"].eq(horizon)
            & df["model"].isin(models)
        ].copy()

    def period_column(df, candidates):

        return next(
            (
                column for column in candidates
                if column in df.columns
            ),
            None
        )

    # ========================================================
    # MONTHLY PERFORMANCE
    # ========================================================

    st.subheader("Monthly forecasting performance")

    monthly_filtered = filter_data(monthly)

    month_column = period_column(
        monthly_filtered,
        ["month", "month_name", "period"]
    )

    month_names = [
        "Jan", "Feb", "Mar", "Apr",
        "May", "Jun", "Jul", "Aug",
        "Sep", "Oct", "Nov", "Dec"
    ]

    if month_column:

        month_number = pd.to_numeric(
            monthly_filtered[month_column],
            errors="coerce"
        )

        monthly_filtered["Month"] = (
            month_number.map(
                dict(enumerate(month_names, start=1))
            )
            .fillna(
                monthly_filtered[month_column].astype(str)
            )
        )

        fig = px.line(
            monthly_filtered,
            x="Month",
            y=metric,
            color="model",
            markers=True,
            color_discrete_map=MODEL_COLORS,
            category_orders={
                "Month": month_names
            },
            labels={
                metric: metric_label,
                "model": "Forecasting model"
            }
        )

        if metric in [
            "bias",
            "baseline_skill_percent"
        ]:

            fig.add_hline(
                y=0,
                line_dash="dash"
            )

        st.plotly_chart(
            style_figure(
                fig,
                "Monthly forecast performance",
                height=500
            ),
            use_container_width=True
        )

    else:

        st.dataframe(monthly_filtered)

    # ========================================================
    # SEASONAL PERFORMANCE
    # ========================================================

    st.subheader("Seasonal forecasting performance")

    seasonal_filtered = filter_data(seasonal)

    season_column = period_column(
        seasonal_filtered,
        ["season", "period"]
    )

    seasons = [
        "Winter",
        "Pre-monsoon",
        "Monsoon",
        "Post-monsoon"
    ]

    if season_column:

        fig = px.bar(
            seasonal_filtered,
            x=season_column,
            y=metric,
            color="model",
            barmode="group",
            color_discrete_map=MODEL_COLORS,
            category_orders={
                season_column: seasons
            },
            labels={
                season_column: "Season",
                metric: metric_label
            }
        )

        st.plotly_chart(
            style_figure(
                fig,
                "Seasonal model comparison",
                height=500
            ),
            use_container_width=True
        )

    st.caption(
        "Winter: December–February | "
        "Pre-monsoon: March–May | "
        "Monsoon: June–September | "
        "Post-monsoon: October–November."
    )

    # ========================================================
    # SEASONAL SKILL HEATMAP
    # ========================================================

    st.subheader("Seasonal skill across forecast horizons")

    heatmap_model = st.selectbox(
        "Heatmap forecasting model",
        models
    )

    heatmap_data = seasonal[
        seasonal["target"].eq(target)
        & seasonal["model"].eq(heatmap_model)
    ].copy()

    if season_column and not heatmap_data.empty:

        matrix = heatmap_data.pivot_table(
            index=season_column,
            columns="horizon_hours",
            values="baseline_skill_percent"
        )

        matrix = matrix.reindex(
            index=seasons,
            columns=list(HORIZON_LABELS)
        )

        matrix.columns = [
            HORIZON_LABELS[h]
            for h in matrix.columns
        ]

        fig = px.imshow(
            matrix,
            text_auto=".1f",
            color_continuous_scale="RdYlGn",
            color_continuous_midpoint=0,
            aspect="auto",
            labels={
                "color": "RMSE skill (%)"
            }
        )

        st.plotly_chart(
            style_figure(
                fig,
                "Seasonal improvement over baseline",
                height=450
            ),
            use_container_width=True
        )

    # ========================================================
    # HOURLY AND DIURNAL PERFORMANCE
    # ========================================================

    st.subheader("Diurnal forecast variability")

    hourly_filtered = filter_data(hourly)

    hour_column = period_column(
        hourly_filtered,
        ["hour", "local_hour", "period"]
    )

    if hour_column:

        hourly_filtered[hour_column] = pd.to_numeric(
            hourly_filtered[hour_column],
            errors="coerce"
        )

        hourly_filtered = hourly_filtered.sort_values(
            hour_column
        )

        fig = px.line(
            hourly_filtered,
            x=hour_column,
            y=metric,
            color="model",
            markers=True,
            color_discrete_map=MODEL_COLORS,
            labels={
                hour_column: "Local hour in Nepal",
                metric: metric_label
            }
        )

        fig.update_xaxes(dtick=2)

        st.plotly_chart(
            style_figure(
                fig,
                "Hourly forecasting performance"
            ),
            use_container_width=True
        )

    diurnal_filtered = filter_data(diurnal)

    diurnal_column = period_column(
        diurnal_filtered,
        ["time_of_day", "diurnal", "diurnal_period", "period"]
    )

    if diurnal_column:

        fig = px.bar(
            diurnal_filtered,
            x=diurnal_column,
            y=metric,
            color="model",
            barmode="group",
            color_discrete_map=MODEL_COLORS,
            category_orders={
                diurnal_column: [
                    "Night",
                    "Morning",
                    "Afternoon",
                    "Evening"
                ]
            }
        )

        st.plotly_chart(
            style_figure(
                fig,
                "Time-of-day performance comparison"
            ),
            use_container_width=True
        )

    # ========================================================
    # ANNUAL GENERALIZATION
    # ========================================================

    st.subheader("Annual generalization performance")

    annual_filtered = filter_data(annual)

    year_column = period_column(
        annual_filtered,
        ["year", "period"]
    )

    if year_column:

        annual_filtered = annual_filtered[
            pd.to_numeric(
                annual_filtered[year_column],
                errors="coerce"
            ).isin([2024, 2025])
        ].copy()

        annual_filtered["Year"] = (
            annual_filtered[year_column].astype(str)
        )

        fig = px.bar(
            annual_filtered,
            x="Year",
            y=metric,
            color="model",
            barmode="group",
            color_discrete_map=MODEL_COLORS
        )

        st.plotly_chart(
            style_figure(
                fig,
                "Annual forecasting performance"
            ),
            use_container_width=True
        )

    st.caption(
        "Annual comparisons display 2024 and 2025. "
        "Coverage may be incomplete because of forecast "
        "lead times and conversion to Nepal local time. "
        "A few local timestamps in January 2026 are "
        "excluded from this annual chart."
    )

    # ========================================================
    # RESEARCH TABLES
    # ========================================================

    st.subheader("Detailed temporal evaluation results")

    tables = {
        "Monthly": monthly_filtered,
        "Seasonal": seasonal_filtered,
        "Hourly": hourly_filtered,
        "Diurnal": diurnal_filtered,
        "Annual": annual_filtered
    }

    table = st.selectbox(
        "Backtesting results table",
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
        f"sailung_backtesting_{table.lower()}.csv",
        key="backtesting_download"
    )

    st.info(
        "Positive baseline skill indicates improvement "
        "over the selected statistical baseline. "
        "Negative skill indicates poorer performance."
    )

    research_notice()
