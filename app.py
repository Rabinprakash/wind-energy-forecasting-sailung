import streamlit as st

st.set_page_config(
    page_title="Sailung Wind Energy Research",
    page_icon="🌬️",
    layout="wide",
    initial_sidebar_state="expanded"
)

from dashboard import overview
from dashboard import geography
from dashboard import terrain
from dashboard import meteorology
from dashboard import wind_statistics
from dashboard import turbine
from dashboard import machine_learning
from dashboard import forecasts
from dashboard import backtesting
from dashboard import extremes
from dashboard import physics
from dashboard import uncertainty
from dashboard import cumulative_energy
from dashboard import methodology

# ============================================================
# CUSTOM DASHBOARD STYLING
# ============================================================

st.markdown(
    """
    <style>

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1600px;
    }

    [data-testid="stMetric"] {
        background-color: #172033;
        border: 1px solid #263449;
        border-radius: 12px;
        padding: 18px;
    }

    [data-testid="stMetricValue"] {
        color: #38BDF8;
        font-size: 30px;
        font-weight: 700;
    }

    h1 {
        color: #F8FAFC;
        font-weight: 800;
    }

    h2, h3 {
        color: #CBD5E1;
    }

    [data-testid="stSidebar"] {
        border-right: 1px solid #263449;
    }

    </style>
    """,
    unsafe_allow_html=True
)

# ============================================================
# SIDEBAR NAVIGATION
# ============================================================

with st.sidebar:

    st.title("🌬️ SAILUNG")

    st.markdown(
        "**Wind Energy Research Platform**"
    )

    st.caption(
        "Atmospheric Physics · Geospatial Science · AI"
    )

    st.divider()

    page = st.radio(
        "Research navigation",
        [
            "01 · Project Overview",
            "02 · Geographic Resources",
            "03 · Terrain Analysis",
            "04 · Historical Meteorology",
            "05 · Wind Resource Statistics",
            "06 · Turbine Performance",
            "07 · Machine Learning",
            "08 · Forecast Explorer",
            "09 · Seasonal Backtesting",
            "10 · Extreme Events",
            "11 · Physical Consistency",
            "12 · Forecast Uncertainty",
            "13 · Cumulative Energy",
            "14 · Research Methodology"
        ]
    )

    st.divider()

    st.markdown("### Research information")

    st.markdown(
        """
        **Location:** Sailung, Nepal

        **Data:** 2006–2025

        **Forecast evaluation:** 2024–2025

        **Author:** Rabin Prakash Dahal
        """
    )

    st.markdown(
        "[GitHub Profile](https://github.com/Rabinprakash)"
    )

    st.caption(
        "Scientific research prototype · Version 1.0"
    )

# ============================================================
# PAGE ROUTING
# ============================================================

if page.startswith("01"):

    overview.render()

elif page.startswith("02"):

    geography.render()

elif page.startswith("03"):

    terrain.render()

elif page.startswith("04"):

    meteorology.render()

elif page.startswith("05"):

    wind_statistics.render()

elif page.startswith("06"):

    turbine.render()

elif page.startswith("07"):

    machine_learning.render()

elif page.startswith("08"):

    forecasts.render()

elif page.startswith("09"):

    backtesting.render()

elif page.startswith("10"):

    extremes.render()

elif page.startswith("11"):

    physics.render()

elif page.startswith("12"):

    uncertainty.render()

elif page.startswith("13"):

    cumulative_energy.render()

elif page.startswith("14"):

    methodology.render()

else:

    st.title(
        page.split(" · ", 1)[1]
    )

    st.info(
        "This research module will be implemented "
        "in the next development stage."
    )

# ============================================================
# FOOTER
# ============================================================

st.divider()

st.markdown(
    """
    <div style="
        text-align:center;
        color:#94A3B8;
        font-size:13px;
        padding:15px;
    ">
        Sailung Wind Energy Research Platform
        <br>
        Developed by Rabin Prakash Dahal
        <br>
        Physics · Renewable Energy · Machine Learning
    </div>
    """,
    unsafe_allow_html=True
)
