import streamlit as st
import pandas as pd

from dashboard.utils import (
    load_json,
    page_header,
    research_notice,
    DATA
)


def render():

    page_header(
        "Research Methodology and Documentation",
        """
        Scientific foundations, experimental design,
        data processing, reproducibility and limitations
        of the Sailung wind energy research project.
        """
    )

    # ========================================================
    # PROJECT INFORMATION
    # ========================================================

    st.subheader("Research project")

    st.markdown(
        """
        ### Physics-Informed Wind Energy Resource Assessment
        ### and Machine Learning Forecasting in Complex
        ### Mountainous Terrain

        **A Case Study of Sailung, Nepal**

        **Author:** Rabin Prakash Dahal

        **Research disciplines:**

        Atmospheric physics, computational physics,
        renewable energy, geospatial science,
        statistical modelling and machine learning.
        """
    )

    # ========================================================
    # RESEARCH PIPELINE
    # ========================================================

    st.subheader("Scientific research workflow")

    st.graphviz_chart(
        """
        digraph Research {

            rankdir=TB;

            bgcolor="transparent";

            node [
                shape=box,
                style="rounded,filled",
                fillcolor="#172033",
                color="#38BDF8",
                fontcolor="#F8FAFC",
                fontsize=12
            ];

            edge [
                color="#94A3B8",
                arrowsize=0.8
            ];

            NASA [label="NASA POWER"];
            ERA5 [label="ERA5 Reanalysis"];
            GWA [label="Global Wind Atlas"];
            DEM [label="Copernicus DEM GLO-30"];

            QC [label="Data Cleaning and Quality Control"];
            Physics [label="Atmospheric Physics"];
            Terrain [label="Terrain and Spatial Analysis"];

            Energy [label="Turbine Energy Modelling"];
            SpatialML [label="Spatial Machine Learning"];

            Features [label="Temporal Feature Engineering"];

            Baseline [label="Statistical Baselines"];
            RF [label="Random Forest"];
            XGB [label="XGBoost"];
            LSTM [label="LSTM"];
            GRU [label="GRU"];

            Evaluation [label="Validation and Test Evaluation"];

            Extreme [label="Extreme Events"];
            Physical [label="Physical Consistency"];
            Uncertainty [label="Uncertainty Calibration"];
            Cumulative [label="Cumulative Energy"];

            Dashboard [label="Interactive Scientific Dashboard"];

            NASA -> QC;
            ERA5 -> QC;

            QC -> Physics;

            GWA -> Terrain;
            DEM -> Terrain;

            Terrain -> SpatialML;

            Physics -> Energy;
            Physics -> Features;
            Energy -> Features;

            Features -> Baseline;
            Features -> RF;
            Features -> XGB;
            Features -> LSTM;
            Features -> GRU;

            Baseline -> Evaluation;
            RF -> Evaluation;
            XGB -> Evaluation;
            LSTM -> Evaluation;
            GRU -> Evaluation;

            Evaluation -> Extreme;
            Evaluation -> Physical;
            Evaluation -> Uncertainty;
            Evaluation -> Cumulative;

            SpatialML -> Dashboard;
            Terrain -> Dashboard;
            Energy -> Dashboard;
            Extreme -> Dashboard;
            Physical -> Dashboard;
            Uncertainty -> Dashboard;
            Cumulative -> Dashboard;
        }
        """,
        use_container_width=True
    )

    # ========================================================
    # DATA SOURCES
    # ========================================================

    st.subheader("Scientific data sources")

    sources = pd.DataFrame([
        {
            "Dataset": "NASA POWER",
            "Application": "Historical atmospheric conditions",
            "Coverage": "Hourly, 2006–2025",
            "Provider": "NASA"
        },
        {
            "Dataset": "ERA5",
            "Application": "Atmospheric reanalysis comparison",
            "Coverage": "Hourly, 2006–2025",
            "Provider": "ECMWF / Copernicus"
        },
        {
            "Dataset": "Global Wind Atlas",
            "Application": "Spatial wind resource assessment",
            "Coverage": "Climatological resource estimates",
            "Provider": "DTU / World Bank"
        },
        {
            "Dataset": "Copernicus DEM GLO-30",
            "Application": "Topographic and terrain analysis",
            "Coverage": "Approximately 30 m DSM",
            "Provider": "Copernicus"
        }
    ])

    st.dataframe(
        sources,
        hide_index=True,
        use_container_width=True
    )

    st.markdown(
        """
        **Official data portals**

        - [NASA POWER](https://power.larc.nasa.gov/)
        - [Copernicus Climate Data Store](https://cds.climate.copernicus.eu/)
        - [Global Wind Atlas](https://globalwindatlas.info/)
        - [Copernicus Data Space](https://dataspace.copernicus.eu/)
        """
    )

    st.warning(
        "The atmospheric datasets are model-derived "
        "products rather than local meteorological "
        "station measurements."
    )

    # ========================================================
    # GEOGRAPHIC STUDY REGION
    # ========================================================

    st.subheader("Geographic study region")

    locations = pd.DataFrame({
        "Reference": [
            "Provisional Sailung summit",
            "NASA POWER reference",
            "ERA5 nearest selected grid"
        ],
        "Latitude": [
            27.5616,
            27.58296,
            27.50
        ],
        "Longitude": [
            85.9743,
            86.06058,
            86.00
        ]
    })

    st.dataframe(
        locations,
        hide_index=True,
        use_container_width=True
    )

    st.markdown(
        """
        The regional spatial study contains 20,000
        Global Wind Atlas grid cells within:

        - Western longitude: 85.75°
        - Eastern longitude: 86.25°
        - Southern latitude: 27.50°
        - Northern latitude: 27.75°

        Terrain derivatives were calculated from
        Copernicus DEM data projected into UTM Zone 45N.
        """
    )

    st.caption(
        "The summit reference coordinates are provisional. "
        "The NASA and ERA5 locations are not equivalent "
        "to summit-level meteorological measurements."
    )

    # ========================================================
    # ATMOSPHERIC PHYSICS
    # ========================================================

    st.subheader("Atmospheric and wind energy physics")

    with st.expander(
        "1. Moist atmospheric density",
        expanded=True
    ):

        st.latex(
            r"\rho="
            r"\frac{p}{T[(1-q)R_d+qR_v]}"
        )

        st.markdown(
            """
            Atmospheric density is estimated from
            pressure, absolute temperature and
            specific humidity.
            """
        )

    with st.expander(
        "2. Vertical wind shear"
    ):

        st.latex(
            r"\alpha="
            r"\frac{\ln(v_2/v_1)}"
            r"{\ln(z_2/z_1)}"
        )

        st.latex(
            r"v(z)=v(z_0)"
            r"\left(\frac{z}{z_0}\right)^\alpha"
        )

        st.markdown(
            """
            Variable wind shear is estimated from
            the 10 m and 50 m wind speeds.

            The adjusted shear exponent is restricted
            to the range −0.3 to 0.6, with a fallback
            value of 0.14 under low-speed conditions.

            A fixed-shear scenario is also evaluated
            for sensitivity analysis.
            """
        )

    with st.expander(
        "3. Wind power density"
    ):

        st.latex(
            r"\mathrm{WPD}=\frac{1}{2}\rho v^3"
        )

        st.markdown(
            """
            Wind power density represents kinetic
            energy flux per unit area. It is not
            equivalent to electrical turbine output.
            """
        )

    with st.expander(
        "4. Density-adjusted turbine power"
    ):

        st.latex(
            r"v_{\mathrm{eq}}="
            r"v\left(\frac{\rho}{\rho_0}\right)^{1/3}"
        )

        st.latex(
            r"P_{\mathrm{net}}="
            r"P_{\mathrm{gross}}A(1-L)"
        )

        st.latex(
            r"E=P_{\mathrm{net}}\Delta t"
        )

        st.markdown(
            """
            Reference density: 1.225 kg/m³.

            Assumed turbine availability: 97%.

            Assumed electrical losses: 5%.

            Turbine configurations use hypothetical
            cubic power curves rather than certified
            manufacturer-specific curves.
            """
        )

    with st.expander(
        "5. Weibull wind speed distribution"
    ):

        st.latex(
            r"f(v;k,c)=\frac{k}{c}"
            r"\left(\frac{v}{c}\right)^{k-1}"
            r"\exp\left[-\left(\frac{v}{c}\right)^k\right]"
        )

        st.markdown(
            """
            Weibull and Rayleigh distributions are
            fitted to positive historical wind speeds
            using maximum likelihood estimation.
            """
        )

    # ========================================================
    # SPATIAL MACHINE LEARNING
    # ========================================================

    st.subheader("Spatial machine learning")

    st.markdown(
        """
        Spatial models investigate the relationship
        between terrain properties and Global Wind Atlas
        resource estimates.

        Terrain predictors include elevation, slope,
        aspect components, aspect concentration,
        terrain ruggedness, topographic position,
        local relief and gentle-slope fraction.

        Spatial evaluation uses five-fold grouped
        cross-validation with approximately 5 km blocks.
        Sensitivity to 2.5 km and 10 km blocks is
        also evaluated.
        """
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Spatial grid cells",
        "20,000"
    )

    c2.metric(
        "Terrain predictors",
        "10"
    )

    c3.metric(
        "Spatial validation folds",
        "5"
    )

    st.caption(
        "Spatial models reproduce model-derived wind "
        "resource patterns, not independently measured "
        "local wind speeds."
    )

    # ========================================================
    # TEMPORAL FEATURE ENGINEERING
    # ========================================================

    st.subheader("Temporal feature engineering")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Hourly observations",
        "175,152"
    )

    c2.metric(
        "Engineered input features",
        "404"
    )

    c3.metric(
        "Recurrent lookback",
        "48 hours"
    )

    st.markdown(
        """
        Feature groups include:

        - Atmospheric variables from NASA POWER and ERA5.
        - Physically derived density, shear and power density.
        - Hypothetical turbine energy variables.
        - Lagged observations from 1 to 168 hours.
        - Rolling means, standard deviations and extrema.
        - Cyclical calendar and wind direction features.
        - Cross-dataset differences and variability indicators.
        """
    )

    st.latex(
        r"X_t=\{x_t,x_{t-1},\ldots,x_{t-k}\}"
    )

    st.latex(
        r"\widehat{y}_{t+h}=f_h(X_t,C_{t+h})"
    )

    st.caption(
        "Observed predictors are restricted to information "
        "at or before the forecast origin. Future calendar "
        "features are known deterministically."
    )

    # ========================================================
    # TEMPORAL EXPERIMENTAL DESIGN
    # ========================================================

    st.subheader("Chronological experimental design")

    splits = pd.DataFrame({
        "Dataset": [
            "Training",
            "Validation",
            "Independent test"
        ],
        "Start year": [
            2006, 2022, 2024
        ],
        "End year": [
            2021, 2023, 2025
        ],
        "Purpose": [
            "Parameter estimation",
            "Model selection and calibration",
            "Out-of-sample evaluation"
        ]
    })

    st.dataframe(
        splits,
        hide_index=True,
        use_container_width=True
    )

    st.markdown(
        """
        Forecast horizons:

        **1 hour · 6 hours · 24 hours · 7 days · 30 days**

        Prediction targets:

        **Wind speed at 100 m · Wind power density
        at 100 m · Hourly low-wind turbine energy**

        Forecast origins and target timestamps must
        belong to the same chronological split.
        """
    )

    # ========================================================
    # MACHINE LEARNING ARCHITECTURES
    # ========================================================

    st.subheader("Forecasting model architectures")

    with st.expander(
        "Statistical forecasting baselines"
    ):

        st.markdown(
            """
            Six statistical baselines are evaluated:

            - Persistence
            - Daily seasonal persistence
            - Weekly seasonal persistence
            - Global climatology
            - Hourly climatology
            - Monthly-hourly climatology

            The strongest baseline is selected
            using validation performance.
            """
        )

    with st.expander("Random Forest"):

        st.json({
            "n_estimators": 150,
            "max_depth": 18,
            "min_samples_leaf": 5,
            "max_features": 0.5,
            "max_samples": 0.8,
            "random_state": 42
        })

    with st.expander("XGBoost"):

        st.json({
            "n_estimators": 600,
            "max_depth": 6,
            "learning_rate": 0.03,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "min_child_weight": 5,
            "reg_alpha": 0.1,
            "reg_lambda": 2.0,
            "random_state": 42
        })

    with st.expander("LSTM and GRU neural networks"):

        st.code(
            """
48-hour input sequence
        ↓
Recurrent layer: 32 units
        ↓
Dropout: 0.20
        ↓
Recurrent layer: 16 units
        ↓
Concatenate target calendar features
        ↓
Dense layer: 32 units, ReLU
        ↓
Output layer: 3 targets
            """,
            language="text"
        )

        st.json({
            "lookback_hours": 48,
            "batch_size": 512,
            "maximum_epochs": 30,
            "optimizer": "Adam",
            "learning_rate": 0.001,
            "loss": "Standardized MSE",
            "early_stopping_patience": 5,
            "random_seed": 42
        })

    # ========================================================
    # EVALUATION METRICS
    # ========================================================

    st.subheader("Scientific evaluation metrics")

    with st.expander(
        "Mean absolute error"
    ):

        st.latex(
            r"\mathrm{MAE}="
            r"\frac{1}{N}\sum_{i=1}^{N}"
            r"|y_i-\widehat{y}_i|"
        )

    with st.expander(
        "Root mean square error"
    ):

        st.latex(
            r"\mathrm{RMSE}="
            r"\sqrt{\frac{1}{N}"
            r"\sum_{i=1}^{N}"
            r"(y_i-\widehat{y}_i)^2}"
        )

    with st.expander(
        "Coefficient of determination"
    ):

        st.latex(
            r"R^2=1-"
            r"\frac{\sum_i(y_i-\widehat{y}_i)^2}"
            r"{\sum_i(y_i-\overline{y})^2}"
        )

    with st.expander(
        "Forecasting skill relative to baseline"
    ):

        st.latex(
            r"S=100\left("
            r"1-\frac{\mathrm{RMSE}_{model}}"
            r"{\mathrm{RMSE}_{baseline}}"
            r"\right)"
        )

    with st.expander(
        "Normalized root mean square error"
    ):

        st.latex(
            r"\mathrm{NRMSE}="
            r"\frac{\mathrm{RMSE}}{\overline{y}}"
            r"\times100\%"
        )

    # ========================================================
    # ADVANCED SCIENTIFIC EVALUATION
    # ========================================================

    st.subheader("Advanced evaluation framework")

    st.markdown(
        """
        **Temporal backtesting:** Seasonal, monthly,
        annual and diurnal performance assessment.

        **Extreme-event forecasting:** Detection and
        intensity evaluation using training-derived
        P90, P95 and P99 thresholds.

        **Physical consistency:** Comparison of direct
        predictions with physics-derived transformations.

        **Uncertainty calibration:** Global and seasonal
        empirical residual-quantile prediction intervals.

        **Cumulative energy:** Evaluation of daily,
        weekly and 30-day rolling fixed-lead energy
        aggregations.
        """
    )

    # ========================================================
    # PRINCIPAL SCIENTIFIC FINDINGS
    # ========================================================

    st.subheader("Principal scientific findings")

    findings = pd.DataFrame([
        {
            "Research component": "Wind resource",
            "Finding": "Mean NASA-derived 100 m wind speed: 2.29 m/s"
        },
        {
            "Research component": "Wind power density",
            "Finding": "Mean NASA-derived WPD: 10.10 W/m²"
        },
        {
            "Research component": "Spatial screening",
            "Finding": "18 initial candidates; none passed the 15° mean-slope screen"
        },
        {
            "Research component": "Turbine modelling",
            "Finding": "Hypothetical low-wind 1 MW capacity factor: approximately 2%"
        },
        {
            "Research component": "Machine learning",
            "Finding": "GRU achieved the lowest test RMSE in 7 of 15 comparisons"
        },
        {
            "Research component": "Long-range forecasting",
            "Finding": "Climatology retained as the practical 7-day and 30-day baseline"
        },
        {
            "Research component": "Physical consistency",
            "Finding": "Direct forecasts outperformed physical reconstruction in all 10 practical comparisons"
        },
        {
            "Research component": "Uncertainty",
            "Finding": "Seasonal intervals improve interval scores but exhibit undercoverage"
        }
    ])

    st.dataframe(
        findings,
        hide_index=True,
        use_container_width=True
    )

    # ========================================================
    # LIMITATIONS
    # ========================================================

    st.subheader("Scientific limitations")

    st.warning(
        """
        The results should be interpreted within the
        following methodological limitations:

        - No independent on-site wind measurements.
        - Complex terrain is incompletely resolved by
          coarse atmospheric datasets.
        - Provisional summit coordinates and reference
          grid locations are geographically different.
        - NASA POWER and ERA5 are model-derived products.
        - Global Wind Atlas is not independent of
          atmospheric reanalysis modelling.
        - Turbine configurations and power curves
          are hypothetical.
        - No detailed economic, environmental or
          engineering feasibility assessment.
        - No future numerical weather prediction inputs.
        - Historical data availability is assumed
          retrospectively at forecast origins.
        - Prediction intervals have no formal
          future coverage guarantee.
        - Long-horizon forecasts are statistical
          outlooks rather than operational weather forecasts.
        """
    )

    # ========================================================
    # REPRODUCIBILITY
    # ========================================================

    st.subheader("Computational reproducibility")

    st.markdown(
        """
        **Programming language:** Python 3.11

        **Scientific computing:** NumPy, Pandas,
        Scikit-learn and PyArrow

        **Machine learning:** XGBoost, TensorFlow and Keras

        **Visualization:** Matplotlib, Plotly and Streamlit

        **Geospatial processing:** Raster-based terrain
        analysis and spatial cross-validation

        **Training hardware:** Intel Core i7-8550U CPU,
        approximately 16 GB installed RAM

        **Random seed:** 42 for the principal ML experiments
        """
    )

    st.caption(
        "The public dashboard uses optimized precomputed "
        "research datasets. It does not retrain neural "
        "networks or download the complete raw datasets."
    )

    # ========================================================
    # RESEARCH METADATA
    # ========================================================

    st.subheader("Research metadata explorer")

    metadata_directory = DATA / "metadata"

    files = sorted(
        metadata_directory.glob("*.json")
    )

    if files:

        filename = st.selectbox(
            "Scientific metadata file",
            [file.name for file in files]
        )

        metadata = load_json(
            f"metadata/{filename}"
        )

        st.json(metadata)

    # ========================================================
    # AUTHOR
    # ========================================================

    st.subheader("About the author")

    st.markdown(
        """
        **Rabin Prakash Dahal**

        Physics researcher with an academic background
        in physics, geophysics, astrophysics and
        particle physics.

        Research interests include computational physics,
        atmospheric modelling, scientific machine learning,
        renewable energy and numerical simulations.

        [GitHub Profile](https://github.com/Rabinprakash)
        """
    )

    research_notice()
