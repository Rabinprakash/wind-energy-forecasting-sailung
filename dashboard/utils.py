import json
from pathlib import Path

import pandas as pd
import streamlit as st
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "dashboard_data"
SUMMARIES = DATA / "summaries"

COLORS = {
    "primary": "#38BDF8",
    "secondary": "#10B981",
    "warning": "#F59E0B",
    "danger": "#EF4444",
    "purple": "#A78BFA",
    "reference": "#F8FAFC",
    "background": "#0B1120"
}

MODEL_COLORS = {
    "Selected_Baseline": "#94A3B8",
    "Random_Forest": "#10B981",
    "XGBoost": "#F59E0B",
    "LSTM": "#A78BFA",
    "GRU": "#38BDF8",
    "Practical_Selected": "#22D3EE"
}

TARGET_LABELS = {
    "wind_speed": "Wind speed",
    "power_density": "Wind power density",
    "energy": "Hourly turbine energy"
}

TARGET_UNITS = {
    "wind_speed": "m/s",
    "power_density": "W/m²",
    "energy": "kWh"
}

HORIZON_LABELS = {
    1: "1 hour",
    6: "6 hours",
    24: "24 hours",
    168: "7 days",
    720: "30 days"
}


@st.cache_data(show_spinner=False)
def load_parquet(filename, columns=None):

    return pd.read_parquet(
        DATA / filename,
        columns=columns
    )


@st.cache_data(show_spinner=False)
def load_summary(filename):

    return pd.read_csv(
        SUMMARIES / filename
    )


@st.cache_data(show_spinner=False)
def load_json(filename):

    with open(DATA / filename) as f:

        return json.load(f)


def style_figure(fig, title=None, height=450):

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            color="#E2E8F0",
            size=13
        ),
        title=title,
        height=height,
        margin=dict(
            l=45,
            r=25,
            t=60,
            b=45
        ),
        hovermode="closest",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0
        )
    )

    fig.update_xaxes(
        gridcolor="rgba(148,163,184,0.12)"
    )

    fig.update_yaxes(
        gridcolor="rgba(148,163,184,0.12)"
    )

    return fig


def page_header(title, description):

    st.title(title)

    st.markdown(description)

    st.divider()


def research_notice():

    st.caption(
        "Research application • Historical model evaluation "
        "• Model-derived meteorological data "
        "• Hypothetical turbine generation "
        "• Not a live operational forecast"
    )


def download_table(df, filename, key=None):

    st.download_button(
        label="Download data as CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name=filename,
        mime="text/csv",
        key=key
    )
