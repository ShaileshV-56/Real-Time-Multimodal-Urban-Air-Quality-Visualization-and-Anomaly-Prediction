# Tamil Nadu Weather & Climate Analytics

A Streamlit weather intelligence dashboard focused on Tamil Nadu cities, towns, villages, hill regions and coastal areas. It uses Open-Meteo's free, no-key forecast and geocoding APIs by default, with OpenWeather as an optional fallback.

## Features

- Current temperature, feels-like temperature, condition, humidity, pressure, wind, visibility, clouds, sunrise and sunset
- Seven-day forecast view from Open-Meteo hourly and daily forecast data
- Temperature, precipitation, humidity and wind Plotly charts
- Comparison of 2–5 Tamil Nadu locations in a table and interactive chart
- District-aware location selector with preset cities, towns, villages and hill stations
- Preset searchable places for all 38 Tamil Nadu districts, with at least two locations per district
- Open-Meteo geocoding for additional towns and villages, without an API key
- Tamil Nadu-focused interactive map
- Agriculture weather indicators clearly labelled as derived forecast analytics
- API-backed condition alerts without inventing unsupported warnings
- Pollution source identification using explainable pollutant-pattern heuristics
- Pollution event classification for traffic, dust, combustion and industrial patterns
- Personalized health alerts for asthma/respiratory conditions, elderly people, children, joggers and the general public
- Age-aware precautionary health guidance for young children, school-age children, adults, older adults, pregnancy, chronic conditions, and outdoor activity
- English/தமிழ் toggle for navigation, primary dashboard labels, and personalized health guidance
- What-if decision support for traffic and wind changes with projected PSI
- Modelled six-pollutant air-quality estimates and forecast analysis using Open-Meteo, with optional OpenWeather fallback
- Isolation Forest anomaly detection, pollutant heatmaps and PSI trend analysis
- Model-assisted PM2.5 forecasting with Prophet when enough API observations are available
- Local SHAP feature contributions for an in-window PM2.5 surrogate using aligned pollutant and weather forecast features; contributions are associations, not causal effects or access to provider internals
- CPCB/data.gov.in historical station loading with local CSV caching
- Synthetic-vs-real evaluation and mobility-time correlation analysis
- Current multi-location pollution sensitivity map for Tamil Nadu
- Wind-aware, nearby-location-aware rule explanations for likely pollution sources
- Profile-specific health thresholds using predicted scenario scores
- Inverse-distance-weighted hyperlocal PSI estimation from nearby selected locations
- Resilient error handling and clearly labelled fallback estimates when the API is unavailable
- No real API key stored in source code

## Architecture

- `app.py`: Streamlit dashboard entry point, page composition and tab workflows
- `ui/common.py`: shared formatting, location, chart and cached data/evaluation helpers
- `ui/`: reusable tab-rendering components; `app.py` remains the active dashboard composition
- `data_ingest.py`: Tamil Nadu location catalog, secrets lookup, Open-Meteo and optional OpenWeather requests, normalization and fallback data
- `forecasting.py`, `anomaly.py`, `evaluation.py`, `explain.py`, `index.py`: forecasting, anomaly detection, evaluation, explainability and PSI calculations
- `tests/`: core normalization, metric, and synthetic-data checks

API responses are cached with `st.cache_data` for ten minutes. Open-Meteo supplies current conditions and seven days of hourly/daily weather data without requiring an API key. OpenWeather is retained as an optional fallback when `OPENWEATHER_API_KEY` is configured. Open-Meteo must be attributed; the dashboard links to Open-Meteo, and its air-quality API values are model outputs rather than station measurements.

The **Air Quality Research** tab combines provider-generated pollutant estimates with weather, Isolation Forest, Prophet, PSI and SHAP modules. SHAP explains a Random Forest surrogate for the custom PSI score, not the Isolation Forest detector; it does not infer causal effects or explain the provider's internal forecasting model. When SHAP is unavailable or there are too few complete observations, the fallback chart shows standardized pollutant deviations from the observed median and excludes missing measurements. The tab can animate pollutant estimates at multiple preset Tamil Nadu coordinates over shared hourly timestamps. These are model-grid estimates at city/town coordinates, not station observations. Flow vectors are intentionally omitted because the app has no validated station-to-station transport observations. A CPCB station anomaly map appears only when enough real station rows have source-provided coordinates and all six pollutants.

The Pollution tab reports availability separately for PM2.5, PM10, NO2, SO2, CO and O3. Missing values remain missing rather than being converted to zero. Its custom PSI score uses available valid nonnegative measurements and renormalizes their weights; it is not official AQI, and is unavailable when no valid measurements exist. Open-Meteo/OpenWeather air-quality responses are provider/API outputs; only CPCB/data.gov.in rows are labeled station observations. Synthetic values are limited to the explicitly labeled reproducible experiment. CPCB anomaly-map points use coordinates present in source records; city-center presets are not substituted for monitoring-station locations.

The location selector includes preset cities and towns across all 38 Tamil Nadu districts; choose a district to filter its available locations, or type a place name into the selector to find a preset. The Model Evaluation tab also offers all 38 districts and evaluates the selected district using its representative preset city or town. Newly added secondary-town coordinates are approximate city-center coordinates and should be treated as location estimates.

The current source-identification layer is intentionally rule-based: NO2 + PM patterns suggest traffic, SO2 + NO2 suggest industrial emissions, coarse particles with low wind suggest dust, and PM2.5 + CO suggest combustion. `correlation_analysis.py` reports correlations with transparent hour/day and commute-period proxies; these support the traffic heuristic statistically but do not prove a physical source. Wind speed, wind direction and nearby reference locations are included in the explanation context. Hyperlocal estimates use inverse-distance weighting across selected Tamil Nadu points; they are derived estimates, not direct sensor readings.

Forecast metrics compare Prophet, naive persistence and fixed ARIMA on identical chronological cutoff timestamps for each pollutant. The fallback Prophet path uses the same configured 168-hour initial window, 72-hour cutoff period and 24-hour horizon; model fallback folds are explicit in the output table. Real anomaly metrics, when labels and complete station rows exist, fit on the first 70% of timestamps and score the final 30%. If labels, both test classes, or complete pollutant data are missing, the result is marked unavailable instead of reported as a synthetic substitute.

## Model Evaluation

Run the reproducible sample evaluation from the project root:

```powershell
python evaluation.py
```

The command evaluates deterministic synthetic hourly pollution data using rolling chronological holdouts and runs the controlled injected-anomaly experiment. These results are reproducible software checks, not evidence of field performance. It creates:

- `evaluation_outputs/evaluation_metrics_full.csv`: forecast metrics for six pollutants and three models.
- `evaluation_outputs/evaluation_metrics_table.tex`: LaTeX table generated from that same metrics CSV, with the lowest RMSE bolded per pollutant.
- `evaluation_outputs/forecast_pm25_rolling_comparison.csv`: the PM2.5 actuals, predictions and fold cutoffs shown in Figure 1; each fold is plotted separately so the unevaluated gaps remain unconnected.
- `evaluation_outputs/significance_test_results.csv`: paired forecast-error tests.
- `evaluation_outputs/anomaly_ablation_results.csv`: injected-anomaly sensitivity across configurations.
- `evaluation_outputs/synthetic_vs_real_comparison.csv`: synthetic scores alongside real-source scores when observations are available; blank real columns mean no real evaluation was possible.
- `evaluation_outputs/pollution_traffic_correlations.csv`: correlations only when real station observations are available; a header-only file means no correlation results were computed.
- `evaluation_outputs/evaluation_notes.txt`: synthetic/real data availability and fold/fallback notes.
- `evaluation_outputs/Figure_1_PM25_rolling_forecast_comparison.png`: chronological forecast folds plotted as separate segments; the time gaps between folds are intentionally not connected.
- `evaluation_outputs/Figure_2_six_pollutant_RMSE_comparison.png`: plotted directly from `evaluation_metrics_full.csv`.
- `evaluation_outputs/Figure_3_anomaly_confusion_matrix.png`
- `evaluation_outputs/Figure_4_anomaly_ablation.png`

### Reproducing the saved evaluation

The paper evaluation pins the synthetic series to hourly timestamps from `2026-10-09 19:00` through `2026-10-23 19:00` (337 samples) with NumPy seed 42. The generator uses pollutant-specific baseline and Gaussian-noise scales, AR(1) residuals with coefficient 0.75, commute peaks around 09:00 and 19:00, a Sunday factor of 0.80, and clips negative concentrations to zero. Normal dashboard/synthetic-data calls retain their time-relative endpoint; only the standalone evaluation fixes its endpoint.

Forecasts use the same chronological cutoffs per model: Prophet cross-validation with a 168-hour initial training window, 72-hour cutoff period, and 24-hour forecast horizon. With three cutoffs, this yields 72 scored values per pollutant-model pair. Test values are matched by timestamp. Each 24-hour test window is followed by 48 hours not scored before the next cutoff, so the forecast plot deliberately leaves those genuine gaps unconnected. Prophet uses additive seasonality, yearly off, weekly and daily on. ARIMA is fixed at (1,0,0) with a constant; no order search is performed. The naive comparator repeats the final training value.

The anomaly test selects `max(1, int(337 * 0.10))` points without replacement using seed 42 and adds twice each pollutant's median to the selected values. Isolation Forest uses contamination 0.10, 200 trees, and random state 42. Its precision, recall, F1, and confusion matrix measure detection of injected synthetic spikes only; they are not measurements of verified pollution events. `evaluation_notes.txt` records the actual generated metrics, confusion-matrix counts, data availability, and package versions for each run.

The running application exposes the existing synthetic results in the **Model Evaluation** tab. The evaluation now calls the live CPCB/data.gov.in Real Time Air Quality Index resource first, then falls back to a local CPCB historical CSV. It writes `evaluation_outputs/synthetic_vs_real_comparison.csv` and `evaluation_outputs/pollution_traffic_correlations.csv`. API failures remain explicitly unavailable; synthetic observations are never substituted into the real-data path.

## Obtain CPCB historical data

For an offline manual setup, create a data.gov.in account, register for an API key under the profile/API access page, find a CPCB historical air-quality/station resource containing Tamil Nadu observations, and download its CSV. Save it as `data/cpcb_tamil_nadu_air_quality.csv`. The loader recognizes common headings including `From Date`, `Station`, `City`, `AQI`, `PM2.5`, `PM10`, `NO2`, `SO2`, `CO`, and `O3`.

For API access, add `DATA_GOV_IN_API_KEY` to `.streamlit/secrets.toml` or set it in the environment, then run `python evaluation.py`. The configured resource is `3b01bcb8-0b14-4abf-b6f2-c1bfd384ba69`; the request filters `state=Tamil Nadu` and optionally the selected city, and paginates with `offset`. The response is one row per station/pollutant pair and is pivoted into the project schema. This feed is real-time/current data, not deep history: it can validate current observations and support live anomaly inspection, but it cannot produce a valid rolling forecast backtest from one snapshot. Use accumulated snapshots or CPCB CCR historical CSVs for forecasting claims. If the API fails or returns no records, the evaluation reports an explicit unavailable real-data section rather than inventing observations.

## Data Provenance

### Open-Meteo API data

- Weather current conditions and forecasts come from the Open-Meteo Forecast API.
- Pollutant concentrations and forecasts come from the Open-Meteo Air Quality API and are model-derived estimates.
- Location search results come from the Open-Meteo Geocoding API.
- The free API is for non-commercial use, rate-limited to 10,000 calls/day, and has no uptime guarantee. Attribution is required under CC BY 4.0.

### Optional OpenWeather fallback

- Set `OPENWEATHER_API_KEY` in `.streamlit/secrets.toml` or the environment to enable OpenWeather weather and air-quality fallbacks.
- Open-Meteo remains the primary provider; the dashboard does not require the OpenWeather key for its default weather, geocoding, or modelled air-quality paths.

### Live CPCB/data.gov.in data

- Source: data.gov.in Real Time Air Quality Index resource `3b01bcb8-0b14-4abf-b6f2-c1bfd384ba69`.
- Credential: `DATA_GOV_IN_API_KEY`, read from `.streamlit/secrets.toml` first and then the environment.
- Scope: current Tamil Nadu station readings filtered by state and city.
- Limitation: current readings are suitable for validating the ingestion and live anomaly workflow, but forecasting backtests require accumulated snapshots or CPCB CCR historical exports.

### Synthetic and fallback data

- The standalone evaluation uses deterministic synthetic hourly pollution data by default. The live dashboard does not substitute synthetic data for air-quality readings; when model API data is unavailable, it shows the source error and leaves the real/modelled pollution values unavailable.
- The standalone evaluation script intentionally uses this synthetic data by default so faculty demonstrations and screenshots are reproducible without consuming API quota.
- Fallback weather values keep the interface usable during network failures, but are labelled estimates rather than observations.

### Validation limitations

- Synthetic fallback data is not a substitute for calibrated monitoring-station observations and should not support claims about real-world pollutant performance.
- Forecast metrics are a controlled software evaluation on a chronological holdout; publication results should be rerun on a verified historical station dataset.
- Synthetic anomaly metrics measure recovery of injected spikes, not detection of naturally labelled pollution events.
- Open-Meteo forecast coverage and model resolution, as well as optional OpenWeather endpoint coverage and plan limits, affect reproducibility.

## Related Work

The following short summaries identify the research context to cite and verify before submission. Replace each placeholder with the actual paper reference you select.

- AQI forecasting studies commonly compare statistical and machine-learning methods, including Prophet-style seasonal models and recurrent networks such as LSTM, for short-horizon pollutant prediction. [CITATION]
- LSTM-based air-quality research models temporal dependencies across pollutant and meteorological variables, often improving nonlinear sequence modelling when enough historical data is available. [CITATION]
- Environmental anomaly-detection studies use unsupervised methods such as Isolation Forest to flag unusual multivariate sensor patterns when reliable anomaly labels are scarce. [CITATION]
- Explainable environmental machine-learning work uses SHAP to attribute predictions to pollutant and weather features, helping domain experts inspect model behavior rather than relying only on a single AQI score. [CITATION]
- Spatio-temporal air-quality research combines monitoring stations, meteorological context, interpolation, and sometimes graph or deep-learning models to estimate pollution movement across locations. [CITATION]

This project positions its contribution as an integrated Tamil Nadu-focused prototype that combines forecast evaluation, controlled anomaly validation, PSI interpretation, source-pattern heuristics, hyperlocal interpolation, and explainability in one reproducible dashboard. These claims should be tested against a verified multi-station dataset before being presented as generalizable findings.

## API configuration

Open-Meteo weather, geocoding and air-quality endpoints do not require an API key for non-commercial use. To enable optional OpenWeather fallbacks and data.gov.in historical/current readings, create `.streamlit/secrets.toml` locally:

```toml
OPENWEATHER_API_KEY = "YOUR_API_KEY"
DATA_GOV_IN_API_KEY = "YOUR_DATA_GOV_IN_API_KEY"
```

Alternatively set environment variables named `OPENWEATHER_API_KEY` and/or `DATA_GOV_IN_API_KEY`. The application reads Streamlit secrets first and never includes a real key in Python source. Do not commit `secrets.toml` or expose keys in screenshots, logs or public repositories.

Never commit or share `.streamlit/secrets.toml`; it may contain OpenWeather or data.gov.in credentials. Use environment variables or the deployment platform's secret manager.

## Run locally

```powershell
C:\Users\hp\AppData\Local\Programs\Python\Python314\python.exe -m pip install -r requirements.txt
& "C:\Users\hp\AppData\Local\Programs\Python\Python314\python.exe" -m streamlit run app.py
```

The `&` before a quoted executable path is required by PowerShell. The app is normally available at `http://localhost:8501`.

## Deployment

Deploy the repository to Streamlit Community Cloud or another Streamlit-compatible host. No key is needed for the default Open-Meteo provider. Add optional OpenWeather or data.gov.in keys under the deployment's secrets manager. Do not add the local `.streamlit/secrets.toml` file to Git.

## Data notes and limitations

- Current and forecast weather are provided by Open-Meteo by default; OpenWeather is an optional fallback.
- Open-Meteo's free API is for non-commercial use, rate-limited to 10,000 requests/day, and has no uptime guarantee. Attribution is required under CC BY 4.0.
- Open-Meteo air-quality estimates are model outputs, not direct sensor measurements. Use CPCB/data.gov.in observations or verified station records for measurement-based conclusions.
- The application does not pretend forecast values are historical climate data. Historical and seasonal climate statistics are disabled until a verified historical dataset is supplied.
- Fallback estimates are for keeping the interface usable during missing-key, network, timeout or API-limit failures. They are labelled and must not be treated as live observations.
- Agriculture indicators summarize forecast temperature, rainfall probability, precipitation, humidity and wind. They are not crop, irrigation or safety recommendations.
- Pollution source and event labels are heuristic estimates from current pollutant concentrations and weather context; they do not prove the responsible emission source.
- What-if PSI results are scenario estimates, not causal predictions or regulatory forecasts.
- Weather alerts reflect provider weather-condition codes. The app does not manufacture warnings.

## Example screenshots

Add deployment screenshots here after configuring a valid API key, including the overview, forecast, comparison and Tamil Nadu map tabs.
