# Real Time Multimodal Urban Air Quality Visualization and Anomaly Prediction

## Abstract

This project presents a Tamil Nadu-focused multimodal air-quality visualization and anomaly-prediction system. The platform combines live OpenWeather pollutant observations, meteorological context, rolling-origin pollutant forecasting, unsupervised anomaly detection, Pollution Sensitivity Index interpretation, and model explainability. Forecast evaluation compares Prophet with a naive last-value baseline and ARIMA across PM2.5, PM10, NO2, SO2, CO, and O3 using multiple chronological cutoffs. A paired significance test compares Prophet and naive absolute errors. Because naturally labelled pollution events are unavailable, controlled synthetic spikes are injected to evaluate Isolation Forest precision, recall, F1, and sensitivity to contamination and ensemble size. The Streamlit interface presents the results alongside Tamil Nadu location selection, comparison maps, source-pattern heuristics, personalized health thresholds, and scenario analysis. The evaluation runner exports tables and figures for reproducible reporting. Results generated from synthetic fallback data are treated as software-validation evidence rather than claims about real-world atmospheric performance. Future work will replace synthetic evaluation inputs with calibrated multi-station historical observations, validate source labels with domain experts, and investigate spatio-temporal models for hyperlocal prediction.

**Keywords:** air quality, Tamil Nadu, Prophet, ARIMA, Isolation Forest, SHAP, anomaly detection, AQI forecasting, environmental analytics

## Introduction

Air pollution changes over time because of traffic, industry, combustion, dust, meteorology, and seasonal conditions. Static dashboards do not sufficiently support prediction or inspection of unusual events. This project develops an integrated prototype for real-time visualization and defensible model evaluation across six pollutants. [CITATION]

## Related Work

Prior research has investigated Prophet and LSTM models for short-horizon AQI forecasting, Isolation Forest for unsupervised environmental anomaly detection, and SHAP for interpreting environmental machine-learning predictions. Spatio-temporal studies combine monitoring stations and meteorological variables for location-aware estimation. [CITATION]

## Methodology

The dashboard can display real-time API measurements or model-derived API estimates, but the standalone quantitative experiment below uses a separate synthetic hourly series and must not be interpreted as CPCB validation. The evaluation series contains 337 observations from 2026-10-09 19:00 through 2026-10-23 19:00, generated with NumPy seed 42. Pollutant baselines for PM2.5, PM10, NO2, SO2, CO, and O3 are 34, 58, 29, 9, 1.1, and 42, respectively; Gaussian innovation scales are 7, 10, 5, 2, 0.25, and 8. Independent AR(1) residuals use coefficient 0.75. Two Gaussian commute peaks are centered at 09:00 and 19:00 with a 1.5-hour standard deviation; Sunday values receive a 0.80 multiplier, and concentrations are clipped at zero.

Forecast evaluation uses Prophet's rolling-origin cutoffs with a 168-hour initial training window, 72-hour cutoff period, and 24-hour horizon. Three cutoffs yield 72 evaluated timestamps per pollutant and model. Predictions are matched to observations by timestamp; no duplicate timestamps were present. Since successive cutoffs are 72 hours apart but each test window is 24 hours, 48 hours between test windows are intentionally unscored. Each fold is plotted as a separate segment, so these real evaluation gaps are not joined by misleading line segments. The naive baseline repeats the last training observation. Prophet is configured with additive seasonality, yearly seasonality off, and weekly and daily seasonality on. ARIMA uses the prespecified ARIMA(1,0,0) with a constant; no order-selection search was performed. MAE, RMSE, and MAPE (excluding zero actuals) are computed over the pooled rolling-origin predictions.

For anomaly evaluation, `max(1, int(n * 0.10))` rows are selected without replacement using NumPy seed 42. Each selected pollutant value receives an additive spike equal to twice that pollutant's median. Isolation Forest uses 200 estimators, contamination 0.10, and random state 42. The confusion matrix and precision, recall, and F1 are measured against these injected synthetic labels, not verified real pollution events. Software versions used to generate each saved result are listed in `evaluation_outputs/evaluation_notes.txt`. [FIGURE]

When available, CPCB anomaly labels are evaluated separately using a chronological holdout: Isolation Forest is fitted on the first 70% of fully labeled rows and scored on the final 30%, with a fixed 0.05 contamination setting. The split is by timestamp, so same-time station records are not separated between train and test. Documented event labels take precedence; otherwise AQI $\geq 201$ is reported as an exceedance proxy and not as verified event ground truth. Missing pollutant features or a test period with only one class make the real anomaly score unavailable rather than being imputed or replaced by synthetic values.

The Air Quality Research tab's weather explanation uses SHAP on a random-forest surrogate fitted to aligned provider-forecast data. It explains that surrogate's PM2.5 estimate from other pollutant forecasts and available temperature, humidity, precipitation, and wind features. This local surrogate is not the provider's underlying model; its attribution values describe within-window associations and are not causal effects.

The anomaly explanation view uses SHAP for a separate Random Forest surrogate of the dashboard's custom PSI score; it does not explain Isolation Forest decisions. If SHAP is unavailable or there are too few complete rows, the fallback plots standardized pollutant deviations from the observed median, excluding missing measurements. The custom PSI includes only valid, nonnegative pollutant readings and renormalizes the corresponding weights; with no usable readings, PSI is unavailable. It is a project-specific score, not official AQI.

The saved experiment environment was Python 3.13.4, pandas 2.3.3, NumPy 2.3.2, Matplotlib 3.10.6, Prophet 1.4.0, scikit-learn 1.7.2, statsmodels 0.15.0, SciPy 1.16.2, and Streamlit 1.64.0. The evaluation script records these versions again with each output generation.

## System Architecture

The architecture is:

```mermaid
flowchart LR
    A[OpenWeather API and geocoding] --> B[Data ingestion and caching]
    B --> C[Weather and pollutant processing]
    C --> D[Prophet and ARIMA forecasting]
    C --> E[Isolation Forest anomaly detection]
    D --> F[Metrics and significance testing]
    E --> G[SHAP explainability and ablation]
    F --> H[Streamlit dashboard and paper outputs]
    G --> H
```

Draw the corresponding `architecture_diagram.png` separately using the flow above. [FIGURE]

## Results

The evaluation runner creates `evaluation_outputs/evaluation_metrics_full.csv`, `evaluation_outputs/evaluation_metrics_table.tex`, `significance_test_results.csv`, and `anomaly_ablation_results.csv`. The LaTeX RMSE table and six-pollutant chart are both generated from the persisted metrics CSV. The current RMSE table is:

| Pollutant | Prophet | Naive | ARIMA |
|---|---:|---:|---:|
| PM2.5 | 13.0206 | 16.4196 | **10.8068** |
| PM10 | 17.5616 | 31.9600 | **14.9090** |
| NO2 | **7.5225** | 9.6178 | 8.5607 |
| SO2 | 4.3063 | **3.2700** | 3.4820 |
| CO | **0.3513** | 0.5489 | 0.3676 |
| O3 | 14.7805 | 21.1139 | **13.6426** |

These are synthetic-experiment results only: ARIMA has the lowest RMSE for PM2.5, PM10, and O3; Prophet for NO2 and CO; and the naive baseline for SO2. Each model is scored on the same chronological test timestamps per pollutant. The forecast plot has 48-hour unscored gaps between 24-hour test folds, as explained in the methodology. The confusion-matrix evaluation has 303 true negatives, 1 false positive, 0 false negatives, and 33 true positives (precision 0.9706, recall 1.0000, F1 0.9851). These labels are injected synthetic anomalies, not verified pollution events. The run reported zero ARIMA and Prophet fallback folds; software versions are recorded in `evaluation_outputs/evaluation_notes.txt`.

Suggested forecast figure caption: *Synthetic PM2.5 rolling-origin forecasts. Each 24-hour test window begins at a cutoff 72 hours after the previous cutoff, leaving 48-hour intervals intentionally unscored and unconnected. Forecasts are timestamp-aligned with unique actual observations. These controlled synthetic results do not represent real station performance.*

*Footnote: The saved evaluation reports zero Prophet and ARIMA fallback folds; the listed forecast metrics came from fitted models or the explicit naive baseline.*

## Discussion

The three-model comparison makes model behavior measurable rather than relying on a single forecast trace. Rolling-origin evaluation is more informative than one split because it tests multiple historical deployment points. The anomaly ablation shows whether Isolation Forest behavior is stable across plausible hyperparameters. The paired test describes evidence of error differences, but statistical significance should not be interpreted as universal model superiority.

On this synthetic dataset, the fixed ARIMA model had the lowest RMSE for three pollutants, Prophet for two, and the naive baseline for one. These relative results are specific to a short-memory synthetic process with no fitted long-term trend or genuine atmospheric seasonality; they do not establish that any model is generally superior for Tamil Nadu air quality.

### Real vs Synthetic Data Validation

The evaluation runner keeps the controlled synthetic experiment separate from CPCB/data.gov.in historical station observations and writes `synthetic_vs_real_comparison.csv`. Forecast metrics use the same rolling-origin procedure when station records support the required fields. Real anomaly evaluation uses the chronological labeled holdout described above. If source data, complete pollutants, labels, both test classes, or station coordinates are unavailable, the corresponding score/map remains unavailable rather than being replaced by synthetic data. AQI exceedance scores are a proxy validity check subject to station coverage, missingness, and label quality, not verified event detection. No numerical real-data claim should be made until valid station data has been loaded and the exported comparison populated.

## Limitations

The default evaluation dataset is deterministic synthetic fallback data. It is useful for reproducibility and software validation but cannot establish field performance. OpenWeather coverage and API-plan limits affect completeness. Injected anomalies are controlled spikes rather than naturally labelled events. Rule-based source identification is not causal attribution. Hyperlocal estimates use inverse-distance weighting until multi-station historical data is available.

## Future Work

Future work should use calibrated Tamil Nadu monitoring-station records, evaluate multiple cities and seasons, add confidence intervals and corrected multiple-comparison tests, validate anomaly labels with domain experts, and compare graph-based spatio-temporal models where station density permits.

## References

1. [CITATION] Prophet forecasting and time-series cross-validation.
2. [CITATION] AQI forecasting with LSTM or comparable sequence models.
3. [CITATION] Isolation Forest for environmental anomaly detection.
4. [CITATION] SHAP explainability for environmental machine learning.
5. [CITATION] Spatio-temporal air-quality interpolation or graph learning.
