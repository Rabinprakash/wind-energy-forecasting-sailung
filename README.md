# Physics-Informed Wind Energy Resource Assessment and Machine Learning Forecasting

### A Case Study of Sailung, Nepal

![License](https://img.shields.io/badge/License-MIT-yellow.svg)
![Python](https://img.shields.io/badge/Python-3.11-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15-orange)
![XGBoost](https://img.shields.io/badge/XGBoost-Machine%20Learning-green)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red)
![Research](https://img.shields.io/badge/Research-Computational%20Physics-purple)
![Data](https://img.shields.io/badge/Data-2006--2025-blue)

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://sailung-wind-energy.streamlit.app/)

**Author:** Rabin Prakash Dahal

**Research domains:** Computational Physics | Atmospheric Physics |
Geospatial Analysis | Renewable Energy | Scientific Machine Learning

---

## 1. Project Overview

This project presents an integrated physics-informed and
machine learning framework for wind energy resource assessment
and forecasting in the complex mountainous terrain of Sailung,
Nepal.

The study combines two decades of atmospheric data, spatial
wind resource estimates, digital elevation models, atmospheric
physics, hypothetical turbine performance modelling, statistical
forecasting and advanced machine learning techniques.

The primary objective is to investigate the wind energy potential
of the study region and evaluate the predictability of wind speed,
wind power density and hypothetical turbine energy production
across multiple temporal horizons.

The framework includes deterministic forecasting, extreme-event
assessment, physical consistency diagnostics, probabilistic
uncertainty calibration and cumulative energy evaluation.

This is an independent computational research project, not an
operational wind farm feasibility assessment.

---

## 2. Research Objectives

- Assess long-term wind resource characteristics.
- Investigate atmospheric density and vertical wind shear.
- Quantify wind power density at multiple hub heights.
- Compare NASA POWER and ERA5 atmospheric datasets.
- Identify potential wind resource locations using spatial data.
- Evaluate topographic constraints on resource suitability.
- Investigate terrain–wind relationships using spatial machine learning.
- Model hypothetical wind turbine energy production.
- Develop multi-horizon machine learning forecasts.
- Evaluate seasonal and diurnal forecasting performance.
- Quantify extreme-event prediction limitations.
- Investigate physical consistency of machine learning forecasts.
- Construct empirical prediction intervals.
- Assess cumulative daily, weekly and monthly energy predictions.

---

## 3. Study Region

The study focuses on Sailung and its surrounding mountainous
region in Nepal.

| Reference location | Latitude | Longitude |
|---|---:|---:|
| Provisional Sailung summit | 27.5616 | 85.9743 |
| NASA POWER reference | 27.58296 | 86.06058 |
| ERA5 reference grid | 27.5000 | 86.0000 |

Spatial study boundaries:

- Latitude: 27.50°–27.75° N
- Longitude: 85.75°–86.25° E
- Spatial resource grid cells: 20,000
- Terrain source: Copernicus DEM GLO-30

The atmospheric reference locations are not equivalent to
direct meteorological observations at the Sailung summit.

---

## 4. Data Sources

| Dataset | Application | Coverage |
|---|---|---|
| NASA POWER | Atmospheric conditions | Hourly, 2006–2025 |
| ERA5 | Atmospheric reanalysis | Hourly, 2006–2025 |
| Global Wind Atlas | Spatial wind resource assessment | Climatological estimates |
| Copernicus DEM GLO-30 | Terrain and elevation analysis | Approximately 30 m DSM |

The original historical atmospheric dataset contains 175,320
hourly timestamps.

Following temporal feature engineering, the forecasting dataset
contains 175,152 observations and 404 engineered input features.

### Official Data Providers

- [NASA POWER](https://power.larc.nasa.gov/)
- [Copernicus Climate Data Store](https://cds.climate.copernicus.eu/)
- [Global Wind Atlas](https://globalwindatlas.info/)
- [Copernicus Data Space](https://dataspace.copernicus.eu/)

---

## 5. Research Workflow

```mermaid
flowchart TD

    A[NASA POWER] --> E[Data Quality Control]
    B[ERA5] --> E
    C[Global Wind Atlas] --> F[Spatial Resource Analysis]
    D[Copernicus DEM] --> F

    E --> G[Atmospheric Physics]
    F --> H[Terrain Analysis]
    H --> I[Spatial Machine Learning]

    G --> J[Turbine Energy Modelling]
    G --> K[Temporal Feature Engineering]
    J --> K

    K --> L[Statistical Baselines]
    K --> M[Random Forest]
    K --> N[XGBoost]
    K --> O[LSTM]
    K --> P[GRU]

    L --> Q[Model Evaluation]
    M --> Q
    N --> Q
    O --> Q
    P --> Q

    Q --> R[Temporal Backtesting]
    Q --> S[Extreme Events]
    Q --> T[Physical Consistency]
    Q --> U[Uncertainty Calibration]
    Q --> V[Cumulative Energy]

    I --> W[Interactive Scientific Dashboard]
    R --> W
    S --> W
    T --> W
    U --> W
    V --> W
```

---

## 6. Physical Framework

### Moist Atmospheric Density

Atmospheric density is calculated using pressure,
temperature and specific humidity:

$$
\rho = \frac{p}{T[(1-q)R_d+qR_v]}
$$

where:

- $p$ is atmospheric pressure.
- $T$ is absolute temperature.
- $q$ is specific humidity.
- $R_d$ is the gas constant for dry air.
- $R_v$ is the gas constant for water vapour.

### Vertical Wind Shear

$$
\alpha =
\frac{\ln(v_2/v_1)}
{\ln(z_2/z_1)}
$$

Wind speed at a different height is estimated using:

$$
v(z)=v(z_0)
\left(\frac{z}{z_0}\right)^\alpha
$$

Both variable-shear and fixed-shear scenarios are investigated.

### Wind Power Density

$$
\mathrm{WPD}=\frac{1}{2}\rho v^3
$$

### Density-Equivalent Wind Speed

$$
v_{\mathrm{eq}}=
v\left(\frac{\rho}{\rho_0}\right)^{1/3}
$$

The reference atmospheric density is:

$$
\rho_0=1.225\ \mathrm{kg\,m^{-3}}
$$

### Turbine Energy Production

$$
P_{\mathrm{net}}=P_{\mathrm{gross}}A(1-L)
$$

$$
E=P_{\mathrm{net}}\Delta t
$$

The hypothetical turbine scenarios assume:

- Availability: 97%
- Electrical losses: 5%
- Density-adjusted cubic power curves

### Capacity Factor

$$
CF=
\frac{E_{\mathrm{actual}}}
{P_{\mathrm{rated}}T}
\times100\%
$$

---

## 7. Wind Resource Assessment

### Historical Atmospheric Comparison

| Parameter | NASA POWER-derived | ERA5-derived |
|---|---:|---:|
| Mean wind speed at 100 m | 2.294 m/s | 1.349 m/s |
| Mean wind power density | 10.102 W/m² | 2.613 W/m² |
| Mean atmospheric density | 0.954 kg/m³ | 1.015 kg/m³ |

The substantial differences between atmospheric products
highlight the importance of terrain representation, spatial
resolution and independent local validation.

### Wind Speed Distribution

The fitted Weibull distribution is:

$$
f(v;k,c)=
\frac{k}{c}
\left(\frac{v}{c}\right)^{k-1}
\exp\left[-\left(\frac{v}{c}\right)^k\right]
$$

| Weibull parameter | Estimated value |
|---|---:|
| Shape parameter, k | 2.2082 |
| Scale parameter, c | 2.5913 m/s |

The Weibull distribution provides a better descriptive fit
than the Rayleigh distribution for the positive NASA-derived
100 m wind speeds.

### Seasonal Wind Resource

| Season | Mean wind speed | Mean WPD |
|---|---:|---:|
| Winter | 2.175 m/s | 8.268 W/m² |
| Pre-monsoon | 2.630 m/s | 15.088 W/m² |
| Monsoon | 2.387 m/s | 10.654 W/m² |
| Post-monsoon | 1.777 m/s | 4.191 W/m² |

The pre-monsoon season exhibits the strongest average
wind energy resource in the NASA-derived dataset.

---

## 8. Terrain and Spatial Analysis

Terrain variables include:

- Elevation
- Slope
- Aspect
- Aspect concentration
- Terrain ruggedness index
- Topographic position index
- Local relief
- Gentle-slope fraction

### Resource Screening

Initial resource screening thresholds:

- Wind speed at 100 m ≥ 5 m/s
- Wind power density ≥ 100 W/m²

| Mean-slope threshold | Remaining candidate cells |
|---|---:|
| No slope restriction | 18 |
| ≤ 15° | 0 |
| ≤ 20° | 2 |
| ≤ 25° | 8 |
| ≤ 30° | 17 |
| ≤ 40° | 18 |

These thresholds are illustrative resource-screening criteria,
not engineering or construction suitability standards.

### Spatial Machine Learning

Five-fold grouped spatial cross-validation is performed using
approximately 5 km spatial blocks.

| Target | Best evaluated model | RMSE | R² |
|---|---|---:|---:|
| Wind speed | XGBoost | 0.5724 m/s | 0.4590 |
| Wind power density | Random Forest | 15.3361 W/m² | 0.3759 |

The models investigate terrain relationships with Global Wind
Atlas estimates rather than independent measured wind resources.

---

## 9. Hypothetical Turbine Performance

Four hypothetical turbine configurations are evaluated.

| Configuration | Rated capacity | Estimated annual energy | Capacity factor |
|---|---:|---:|---:|
| Conventional turbine | 1 MW | 25.69 MWh | 0.293% |
| Low-wind turbine | 1 MW | 175.22 MWh | 1.999% |
| Distributed turbine | 100 kW | 7.02 MWh | 0.801% |
| Micro turbine | 10 kW | 1.53 MWh | 1.750% |

Values correspond to the NASA-derived variable-shear scenario.

These results indicate weak wind energy potential at the
selected atmospheric reference location under the assumed
turbine configurations.

They do not establish the feasibility of a real wind farm.

---

## 10. Machine Learning Framework

### Forecasting Targets

1. Wind speed at 100 m
2. Wind power density at 100 m
3. Hourly hypothetical turbine energy

### Forecast Horizons

| Horizon | Lead time |
|---|---:|
| Very short term | 1 hour |
| Short term | 6 hours |
| Day ahead | 24 hours |
| Weekly outlook | 168 hours |
| Monthly outlook | 720 hours |

### Chronological Data Splitting

| Dataset | Period | Purpose |
|---|---|---|
| Training | 2006–2021 | Parameter estimation |
| Validation | 2022–2023 | Model selection and calibration |
| Independent test | 2024–2025 | Out-of-sample evaluation |

Forecast origins and target timestamps are restricted to
their respective chronological data partitions.

### Statistical Baselines

- Persistence
- Daily seasonal persistence
- Weekly seasonal persistence
- Global climatology
- Hourly climatology
- Monthly-hourly climatology

### Machine Learning Models

- Random Forest
- Extreme Gradient Boosting (XGBoost)
- Long Short-Term Memory (LSTM)
- Gated Recurrent Unit (GRU)

### Recurrent Neural Network Architecture

```text
48-hour historical sequence
            |
Recurrent layer: 32 units
            |
Dropout: 0.20
            |
Recurrent layer: 16 units
            |
Target calendar feature concatenation
            |
Dense layer: 32 units, ReLU
            |
Three-target linear output
```

Input and target standardization parameters are estimated
from training data.

---

## 11. Independent Test Performance

### GRU Forecasting Results

| Horizon | Wind RMSE (m/s) | WPD RMSE (W/m²) | Energy RMSE (kWh) |
|---|---:|---:|---:|
| 1 hour | 0.2210 | 3.4814 | 10.2220 |
| 6 hours | 0.6839 | 12.6195 | 37.0000 |
| 24 hours | 0.7902 | 14.5211 | 42.3283 |
| 7 days | 0.8905 | 16.7574 | 48.9967 |
| 30 days | 0.8987 | 17.1653 | 50.0341 |

### GRU Coefficient of Determination

| Horizon | Wind speed R² | WPD R² | Energy R² |
|---|---:|---:|---:|
| 1 hour | 0.9627 | 0.9673 | 0.9659 |
| 6 hours | 0.6428 | 0.5708 | 0.5539 |
| 24 hours | 0.5235 | 0.4322 | 0.4167 |
| 7 days | 0.3974 | 0.2490 | 0.2240 |
| 30 days | 0.3907 | 0.2324 | 0.2131 |

GRU achieved the lowest independent test RMSE in seven
of the fifteen target–horizon comparisons.

However, practical forecasting models are selected using
validation performance rather than test performance.

### Practical Model Selection

| Horizon | Wind speed | Power density | Energy |
|---|---|---|---|
| 1 hour | LSTM | GRU | GRU |
| 6 hours | GRU | GRU | GRU |
| 24 hours | GRU | GRU | GRU |
| 7 days | Climatology | Climatology | Climatology |
| 30 days | Climatology | Climatology | Climatology |

The statistical baseline is retained when the best
machine learning model improves validation RMSE by less
than 1%.

This threshold is a practical selection rule, not a
statistical significance test.

---

## 12. Extreme-Event Forecasting

Extreme events are defined using percentiles calculated
exclusively from training observations.

| Threshold | Wind speed (m/s) | WPD (W/m²) | Energy (kWh) |
|---|---:|---:|---:|
| P90 | 3.7347 | 24.4707 | 58.4203 |
| P95 | 4.2938 | 36.9713 | 95.7360 |
| P99 | 5.5445 | 79.4686 | 222.5948 |

### P95 Extreme-Event F1 Scores

| Horizon | Wind speed | Power density | Energy |
|---|---:|---:|---:|
| 1 hour | 0.9122 | 0.9106 | 0.9126 |
| 6 hours | 0.5123 | 0.5410 | 0.5368 |
| 24 hours | 0.3882 | 0.4422 | 0.4401 |
| 7 days | 0.1490 | 0.2743 | 0.2743 |
| 30 days | 0.1490 | 0.2743 | 0.2743 |

Extreme-event detection deteriorates substantially with
increasing forecast horizon.

High-intensity events are increasingly underestimated by
long-horizon statistical forecasts.

These percentile exceedances are not meteorological
hazard or turbine safety warnings.

---

## 13. Physical Consistency

Direct machine learning forecasts are compared against
predictions reconstructed from forecast wind speed and
forecast-origin atmospheric density.

$$
\widehat{\mathrm{WPD}}_{\mathrm{physical}}
=
\frac{1}{2}\rho_t\widehat{v}_{t+h}^{\,3}
$$

Direct predictions achieved lower test RMSE in all ten
practical target–horizon comparisons involving wind power
density and turbine energy.

This illustrates the challenges of nonlinear physical
transformations under predictive uncertainty.

The framework is physics-informed through its features,
targets and diagnostics. It does not impose physical
equations as hard neural network training constraints.

---

## 14. Forecast Uncertainty

Empirical prediction intervals are constructed using
validation residual quantiles.

$$
e_i=y_i-\widehat{y}_i
$$

$$
I_{1-\alpha}=
\left[
\widehat{y}+Q_{\alpha/2}(e),
\widehat{y}+Q_{1-\alpha/2}(e)
\right]
$$

Two calibration methods are investigated:

- Global residual calibration
- Seasonal residual calibration

Four nominal coverage levels are evaluated:

- 80%
- 90%
- 95%
- 99%

### Seasonal Calibration: 95% Nominal Coverage

| Horizon | Wind speed | Power density | Energy |
|---|---:|---:|---:|
| 1 hour | 94.29% | 92.72% | 92.71% |
| 6 hours | 93.30% | 93.02% | 92.90% |
| 24 hours | 92.70% | 92.63% | 92.49% |
| 7 days | 92.62% | 93.08% | 93.23% |
| 30 days | 92.50% | 93.05% | 93.22% |

Seasonal calibration improves mean interval scores at the
90% nominal level but exhibits empirical undercoverage.

The intervals are pointwise empirical prediction intervals,
not simultaneous confidence bands or guaranteed future
coverage intervals.

---

## 15. Cumulative Energy Assessment

Hourly predictions are aggregated into non-overlapping
daily, weekly and 30-day energy windows.

$$
\widehat{E}_{W,h}
=
\sum_{t\in W}\widehat{E}_{t|t-h}
$$

### Normalized RMSE

| Horizon | Daily | Weekly | 30-day |
|---|---:|---:|---:|
| 1 hour | 11.69% | 4.92% | 2.86% |
| 6 hours | 92.04% | 41.85% | 27.50% |
| 24 hours | 124.98% | 57.18% | 34.74% |
| 7 days | 148.20% | 84.37% | 54.21% |
| 30 days | 148.20% | 84.37% | 54.21% |

### Total Energy Prediction

Common evaluation period: 31 January 2024 to
31 December 2025, UTC.

| Horizon | Total energy | Relative bias |
|---|---:|---:|
| Reference | 376.43 MWh | — |
| 1 hour | 372.77 MWh | -0.97% |
| 6 hours | 370.18 MWh | -1.66% |
| 24 hours | 376.78 MWh | +0.09% |
| 7 days | 341.02 MWh | -9.41% |
| 30 days | 341.02 MWh | -9.41% |

Temporal aggregation can reduce normalized errors through
partial cancellation of hourly prediction errors.

The one-hour persistence baseline remains particularly
competitive for cumulative energy because its aggregated
errors telescope across consecutive observations.

These are rolling fixed-lead forecasts from separate
historical forecast origins, not single-origin trajectories.

---

## 16. Interactive Scientific Dashboard

The Streamlit application contains fourteen research modules:

| Module | Description |
|---|---|
| 01 | Project overview |
| 02 | Geographic resources |
| 03 | Terrain analysis |
| 04 | Historical meteorology |
| 05 | Wind resource statistics |
| 06 | Turbine performance |
| 07 | Machine learning |
| 08 | Forecast explorer |
| 09 | Seasonal backtesting |
| 10 | Extreme events |
| 11 | Physical consistency |
| 12 | Forecast uncertainty |
| 13 | Cumulative energy |
| 14 | Research methodology |

The dashboard supports interactive scientific visualizations,
forecast exploration, model comparisons and CSV exports.

**Public dashboard:** [Launch Interactive Dashboard](https://sailung-wind-energy.streamlit.app/)

The application displays precomputed historical forecasts,
not live meteorological predictions.

---

## 17. Installation and Usage

### Clone the Repository

```bash
git clone https://github.com/Rabinprakash/wind-energy-forecasting-sailung.git

cd wind-energy-forecasting-sailung
```

### Create a Python Environment

```bash
conda create -n sailung_dashboard python=3.11 -y

conda activate sailung_dashboard
```

### Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Launch the Dashboard

```bash
streamlit run app.py
```

Open the local Streamlit address displayed in the terminal.

The dashboard uses optimized precomputed research datasets
and does not require neural network retraining.

---

## 18. Computational Environment

| Component | Configuration |
|---|---|
| Python | 3.11 |
| Processor | Intel Core i7-8550U |
| Training device | CPU |
| NumPy | 1.26.4 |
| Pandas | 2.3.3 |
| Scikit-learn | 1.6.1 |
| XGBoost | 2.1.4 |
| TensorFlow | 2.15.0 |
| Keras | 2.15.0 |
| Streamlit | 1.50.0 |
| Plotly | 6.6.0 |
| PyArrow | 19.0.1 |

### Temporal Model Training Runtime

| Model | Total runtime |
|---|---:|
| Random Forest | 102.47 minutes |
| XGBoost | 7.51 minutes |
| LSTM | 55.85 minutes |
| GRU | 53.38 minutes |

Training runtimes are hardware-dependent and include
model-specific processing and evaluation overheads.

---

## 19. Scientific Limitations

- No independent on-site meteorological measurements.
- Complex mountainous terrain is incompletely represented
  by coarse atmospheric datasets.
- Reference atmospheric locations differ from the summit.
- Global Wind Atlas estimates are not independent of
  atmospheric reanalysis modelling.
- Turbine power curves and operating assumptions are hypothetical.
- No detailed economic or engineering feasibility assessment.
- No operational numerical weather prediction inputs.
- Historical predictor availability is assumed retrospectively.
- Long-range forecasts are statistical outlooks.
- Extreme-event forecasts exhibit substantial long-horizon bias.
- Empirical prediction intervals do not guarantee future coverage.

---

## 20. Future Research Directions

- On-site meteorological validation.
- Higher-resolution atmospheric downscaling.
- Numerical weather prediction integration.
- Physics-constrained neural network architectures.
- Probabilistic multi-horizon forecasting.
- Wind and solar hybrid energy modelling.
- Economic feasibility and energy storage optimization.
- Operational forecasting with real-time data availability.
- Spatial uncertainty quantification.

---

## 21. Citation

If you use this project, please cite:

Dahal, R. P. (2026).
Physics-Informed Wind Energy Resource Assessment and Machine
Learning Forecasting in Complex Mountainous Terrain:
A Case Study of Sailung, Nepal.
Independent computational research project.

---

## 22. License and Data Attribution

Original project code and third-party data products are
subject to separate licensing conditions.

See `DATA_SOURCES.md` for data attribution and redistribution
information.

---

## 23. Author

**Rabin Prakash Dahal**

Academic background in physics, geophysics, astrophysics
and particle physics.

Research interests:

- Computational physics
- Scientific machine learning
- Atmospheric modelling
- Renewable energy
- Numerical simulations
- Geospatial data science

GitHub: [Rabinprakash](https://github.com/Rabinprakash)

---

*Developed as an independent scientific research and
computational machine learning project.*

---

## Scientific Visualization Gallery

Selected visualizations from the computational research pipeline.

### Spatial Wind Resource

![Spatial Wind Resource](assets/figures/01_spatial_wind_resource.png)

### Terrain Analysis

![Terrain Analysis](assets/figures/02_terrain_analysis.png)

### Wind Distribution

![Wind Distribution](assets/figures/03_wind_distribution.png)

### Wind Rose

![Wind Rose](assets/figures/04_wind_rose.png)

### Turbine Power Curve

![Turbine Power Curve](assets/figures/05_turbine_power_curve.png)

### Temporal Model Comparison

![Temporal Model Comparison](assets/figures/07_temporal_model_comparison.png)

### Seasonal Backtesting

![Seasonal Backtesting](assets/figures/08_seasonal_backtesting.png)

### Extreme Events

![Extreme Events](assets/figures/09_extreme_events.png)

### Physical Consistency

![Physical Consistency](assets/figures/10_physical_consistency.png)

### Prediction Uncertainty

![Prediction Uncertainty](assets/figures/11_prediction_uncertainty.png)

### Uncertainty Reliability

![Uncertainty Reliability](assets/figures/12_uncertainty_reliability.png)

### Cumulative Energy

![Cumulative Energy](assets/figures/13_cumulative_energy.png)

### Energy Aggregation

![Energy Aggregation](assets/figures/14_energy_aggregation.png)

