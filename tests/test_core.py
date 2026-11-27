from __future__ import annotations

import numpy as np
import pandas as pd

import data_ingest
import explain
import forecasting
from anomaly import detect_anomalies, evaluate_real_anomalies, evaluate_synthetic_anomalies
from data_ingest import (
    CITY_LOCATIONS,
    TAMIL_NADU_LOCATIONS,
    _open_meteo_weather_bundle,
    evaluation_location_for_district,
    generate_synthetic_air_quality,
    geocode_location,
    load_air_quality_forecast,
    load_air_quality_snapshot,
    load_weather_bundle,
    pollutant_availability_report,
)
from explain import explain_anomaly, explain_forecast_drivers
from evaluation import (
    _plot_fold_comparison,
    _plot_rmse_comparison,
    _write_rmse_latex_table,
    build_comparison_table,
)
from forecasting import _regression_metrics
from index import compute_psi
from ui.common import build_pollution_animation_data, fmt, location_record
from ui.health_alerts import (
    build_health_alert,
    conservative_alert_score,
)


def test_psi_known_weighted_input() -> None:
    row = pd.Series({"pm2_5": 15.0, "pm10": 45.0, "no2": 25.0, "so2": 40.0, "co": 4.0, "o3": 100.0})
    assert compute_psi(row) == 1.0


def test_psi_zero_input() -> None:
    row = pd.Series({"pm2_5": 0.0, "pm10": 0.0, "no2": 0.0, "so2": 0.0, "co": 0.0, "o3": 0.0})
    assert compute_psi(row) == 0.0


def test_psi_renormalizes_weights_over_available_measurements() -> None:
    row = pd.Series({"pm2_5": 15.0, "pm10": np.nan, "no2": "invalid"})
    assert compute_psi(row) == 1.0


def test_psi_is_unavailable_when_no_measurements_are_valid() -> None:
    row = pd.Series({"pm2_5": np.nan, "pm10": -1.0, "no2": "invalid", "so2": np.inf})
    assert np.isnan(compute_psi(row))


def test_psi_category_and_recommendation_handle_unavailable_score() -> None:
    from index import psi_category, psi_recommendation

    assert psi_category(np.nan) == "Unavailable"
    assert "unavailable" in psi_recommendation(np.nan)


def test_anomaly_explanation_fallback_uses_observed_values_without_zero_imputation(monkeypatch) -> None:
    import matplotlib.pyplot as plt

    monkeypatch.setattr(explain, "shap", None)
    frame = pd.DataFrame({
        "pm2_5": [10.0, 20.0, 30.0],
        "pm10": [20.0, 40.0, np.nan],
        "psi": [0.2, 0.4, 0.6],
        "is_anomaly": [False, False, True],
    })

    summary_fig, contribution_fig, message = explain_anomaly(
        frame,
        pollutant_cols=["pm2_5", "pm10"],
        anomaly_index=2,
    )

    assert "standardized deviations" in message
    assert "Isolation Forest" in message
    assert [tick.get_text() for tick in contribution_fig.axes[0].get_xticklabels()] == ["pm2_5"]
    expected_deviation = 10 / np.sqrt(200 / 3)
    assert np.isclose(contribution_fig.axes[0].patches[0].get_height(), expected_deviation)
    plt.close(summary_fig)
    plt.close(contribution_fig)


def test_shared_ui_helpers() -> None:
    assert fmt(12.34, " °C") == "12.3 °C"
    assert fmt(np.nan) == "Unavailable"
    assert location_record("Chennai")["name"] == "Chennai"


def test_health_alert_thresholds_are_age_aware() -> None:
    child_alert = build_health_alert(0.30, "Children 5–17")
    adult_alert = build_health_alert(0.30, "Adults 18–59")
    assert child_alert["level"] == "watch"
    assert adult_alert["level"] == "low"
    assert child_alert["threshold"] < adult_alert["threshold"]


def test_health_alert_tamil_translation_and_missing_data() -> None:
    alert = build_health_alert(0.65, "Older adults 60+", language="தமிழ்")
    unavailable = build_health_alert(None, "Older adults 60+", language="தமிழ்")
    assert alert["level"] == "high"
    assert "உடல்நல எச்சரிக்கை" in alert["title"]
    assert alert["symptoms"]
    assert unavailable["level"] == "unavailable"
    assert "கிடைக்கவில்லை" in unavailable["title"]


def test_health_alert_uses_highest_current_or_next_24_hour_psi() -> None:
    start = pd.Timestamp("2026-10-18 12:00")
    forecast = pd.DataFrame({
        "timestamp": [start, start + pd.Timedelta(hours=6), start + pd.Timedelta(hours=30)],
        "pm2_5": [5.0, 50.0, 100.0],
        "pm10": [10.0, 90.0, 150.0],
        "no2": [5.0, 50.0, 100.0],
        "so2": [2.0, 50.0, 80.0],
        "co": [0.5, 5.0, 10.0],
        "o3": [20.0, 120.0, 150.0],
    })
    score = conservative_alert_score(
        0.10,
        forecast,
        now=start,
    )
    assert score is not None
    assert score == compute_psi(forecast.iloc[1])


def test_location_catalog_covers_38_districts_with_two_places_each() -> None:
    district_counts = pd.Series(
        [location["district"] for location in TAMIL_NADU_LOCATIONS.values()]
    ).value_counts()
    assert len(district_counts) == 38
    assert district_counts.min() >= 2
    assert {
        TAMIL_NADU_LOCATIONS[evaluation_location_for_district(district)]["district"]
        for district in district_counts.index
    } == set(district_counts.index)


def test_open_meteo_weather_normalization(monkeypatch) -> None:
    payload = {
        "current": {
            "temperature_2m": 31.0,
            "relative_humidity_2m": 60,
            "apparent_temperature": 34.0,
            "weather_code": 3,
            "cloud_cover": 75,
            "pressure_msl": 1008,
            "wind_speed_10m": 3.5,
            "wind_direction_10m": 180,
            "visibility": 10000,
        },
        "hourly": {
            "time": ["2026-10-18T12:00", "2026-10-18T13:00"],
            "temperature_2m": [31.0, 32.0],
            "relative_humidity_2m": [60, 58],
            "wind_speed_10m": [3.5, 4.0],
            "precipitation": [0.0, 1.0],
            "precipitation_probability": [10, 40],
            "weather_code": [3, 61],
        },
        "daily": {
            "time": ["2026-10-18"],
            "temperature_2m_min": [25.0],
            "temperature_2m_max": [33.0],
            "precipitation_sum": [1.0],
            "precipitation_probability_max": [40],
            "wind_speed_10m_max": [5.0],
            "weather_code": [3],
            "sunrise": ["2026-10-18T06:00"],
            "sunset": ["2026-10-18T18:00"],
        },
    }

    class MockResponse:
        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict:
            return payload

    monkeypatch.setattr(data_ingest.requests, "get", lambda *args, **kwargs: MockResponse())
    result = load_weather_bundle(
        {"name": "Chennai", "district": "Chennai", "lat": 13.08, "lon": 80.27},
        api_key="",
    )
    assert result["source"] == "Open-Meteo Forecast API"
    assert result["current"]["temperature"] == 31.0
    assert result["current"]["condition"] == "Overcast"
    assert result["current"]["visibility"] == 10.0
    assert result["daily"].loc[0, "humidity"] == 59.0
    assert result["daily"].loc[0, "precipitation"] == 1.0


def test_open_meteo_air_quality_requires_no_key_and_converts_co_units(monkeypatch) -> None:
    payload = {
        "current": {
            "time": "2026-10-18T12:00",
            "pm2_5": 20.0,
            "pm10": 40.0,
            "nitrogen_dioxide": 10.0,
            "sulphur_dioxide": 5.0,
            "carbon_monoxide": 8500.0,
            "ozone": 30.0,
            "us_aqi": 60,
        },
        "hourly": {
            "time": ["2026-10-18T12:00"],
            "pm2_5": [20.0],
            "pm10": [40.0],
            "nitrogen_dioxide": [10.0],
            "sulphur_dioxide": [5.0],
            "carbon_monoxide": [8500.0],
            "ozone": [30.0],
            "us_aqi": [60],
        },
    }

    class MockResponse:
        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict:
            return payload

    monkeypatch.setattr(data_ingest.requests, "get", lambda *args, **kwargs: MockResponse())
    location = {"name": "Chennai", "lat": 13.08, "lon": 80.27}
    current = load_air_quality_snapshot(location, api_key="")
    forecast = load_air_quality_forecast(location, api_key="")
    assert current["source"] == "Open-Meteo modelled Air Quality API"
    assert current["pollutants"] == {
        "pm2_5": 20.0,
        "pm10": 40.0,
        "no2": 10.0,
        "so2": 5.0,
        "co": 8.5,
        "o3": 30.0,
    }
    assert current["pollutants"]["co"] == 8.5
    assert current["aqi"] == 60
    assert forecast["source"] == "Open-Meteo modelled Air Quality Forecast API"
    assert {"pm2_5", "pm10", "no2", "so2", "co", "o3"}.issubset(forecast["forecast"].columns)
    assert forecast["forecast"].loc[0, "co"] == 8.5


def test_pollutant_coverage_reports_missing_fields_without_zero_imputation() -> None:
    report = pollutant_availability_report({
        "pm2_5": 10.0,
        "pm10": None,
        "no2": "bad value",
        "so2": 5.0,
        "co": 0.2,
        "o3": 12.0,
    })
    assert report.set_index("Pollutant").loc["PM2.5", "Status"] == "Complete"
    assert report.set_index("Pollutant").loc["PM10", "Status"] == "Unavailable"
    assert report.set_index("Pollutant").loc["NO2", "Status"] == "Unavailable"


def test_open_meteo_forecast_keeps_missing_pollutants_as_missing(monkeypatch) -> None:
    payload = {
        "hourly": {
            "time": ["2026-10-18T12:00", "2026-10-18T13:00"],
            "pm2_5": [12.0, 13.0],
            "pm10": [20.0, 21.0],
            "nitrogen_dioxide": [5.0, 6.0],
            "sulphur_dioxide": [2.0, 3.0],
            "carbon_monoxide": [1000.0, 1100.0],
        }
    }

    class MockResponse:
        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict:
            return payload

    monkeypatch.setattr(data_ingest.requests, "get", lambda *args, **kwargs: MockResponse())
    result = load_air_quality_forecast(
        {"name": "Chennai", "lat": 13.08, "lon": 80.27},
        api_key="",
    )
    assert result["forecast"]["pm2_5"].tolist() == [12.0, 13.0]
    assert result["forecast"]["o3"].isna().all()
    availability = pollutant_availability_report(result["forecast"])
    assert availability.set_index("Pollutant").loc["O3", "Missing"] == 2


def test_openweather_air_quality_fallback_preserves_missing_pollutants(monkeypatch) -> None:
    class MockResponse:
        def __init__(self, payload: dict) -> None:
            self.payload = payload

        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict:
            return self.payload

    def fake_get(url: str, **kwargs):
        if url == data_ingest.OPEN_METEO_AIR_QUALITY_URL:
            raise data_ingest.requests.ConnectionError("mock Open-Meteo outage")
        return MockResponse({
            "list": [{
                "dt": 1792324800,
                "main": {"aqi": 2},
                "components": {"pm2_5": 18.0, "pm10": 32.0},
            }]
        })

    monkeypatch.setattr(data_ingest.requests, "get", fake_get)
    result = load_air_quality_snapshot(
        {"name": "Chennai", "lat": 13.08, "lon": 80.27},
        api_key="test-key",
    )
    assert result["source"] == "OpenWeather Air Pollution API (fallback)"
    assert result["pollutants"]["pm2_5"] == 18.0
    assert pd.isna(result["pollutants"]["no2"])


def test_open_meteo_geocoding_requires_no_key_and_normalizes_district(monkeypatch) -> None:
    class MockResponse:
        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict:
            return {
                "results": [{
                    "name": "Chennai",
                    "country": "India",
                    "country_code": "IN",
                    "admin1": "Tamil Nadu",
                    "admin2": "Chennai",
                    "latitude": 13.08,
                    "longitude": 80.27,
                }]
            }

    monkeypatch.setattr(data_ingest.requests, "get", lambda *args, **kwargs: MockResponse())
    result = geocode_location("Chennai", api_key="")
    assert len(result) == 1
    assert result[0]["district"] == "Chennai"
    assert result[0]["lat"] == 13.08


def test_realtime_cpcb_normalization_converts_pollutant_rows_to_station_rows() -> None:
    records = [
        {"city": "Chennai", "station": "Central Station", "last_update": "2024-05-01 09:00:00", "pollutant_id": "pm2.5", "pollutant_avg": 34.5},
        {"city": "Chennai", "station": "Central Station", "last_update": "2024-05-01 09:00:00", "pollutant_id": "no2", "pollutant_avg": 18.0},
        {"city": "Coimbatore", "station": "Town Hall", "last_update": "2024-05-01 09:00:00", "pollutant_id": "pm10", "pollutant_avg": 74.0},
    ]
    normalized = data_ingest._normalise_realtime_cpcb_records(records)
    assert not normalized.empty
    assert {"pm2_5", "no2", "pm10"}.issubset(normalized.columns)
    assert normalized.loc[(normalized["city"] == "Chennai") & (normalized["station"] == "Central Station"), "pm2_5"].iat[0] == 34.5
    assert normalized.loc[(normalized["city"] == "Chennai") & (normalized["station"] == "Central Station"), "no2"].iat[0] == 18.0
    assert normalized["lat"].isna().all()


def test_realtime_cpcb_only_keeps_source_provided_station_coordinates() -> None:
    records = [
        {"city": "Chennai", "station": "Central Station", "latitude": "13.01", "longitude": "80.22", "last_update": "2024-05-01 09:00:00", "pollutant_id": "pm2.5", "pollutant_avg": 34.5},
        {"city": "Chennai", "station": "Central Station", "latitude": "13.01", "longitude": "80.22", "last_update": "2024-05-01 09:00:00", "pollutant_id": "pm10", "pollutant_avg": 74.0},
    ]
    normalized = data_ingest._normalise_realtime_cpcb_records(records)
    assert normalized.loc[0, "lat"] == 13.01
    assert normalized.loc[0, "lon"] == 80.22


def test_fetch_cpcb_realtime_reports_missing_key_fallback() -> None:
    original = data_ingest.get_data_gov_api_key
    try:
        data_ingest.get_data_gov_api_key = lambda: ""
        response = data_ingest.fetch_cpcb_realtime(city="Chennai")
    finally:
        data_ingest.get_data_gov_api_key = original
    assert response["source"] == "No API key"
    assert "DATA_GOV_IN_API_KEY" in response["error"]


def test_anomaly_injection_count() -> None:
    frame = pd.DataFrame({
        "timestamp": pd.date_range("2026-01-01", periods=20, freq="h"),
        "pm2_5": np.linspace(10, 20, 20),
        "pm10": np.linspace(20, 40, 20),
        "no2": np.linspace(5, 10, 20),
        "so2": np.linspace(2, 4, 20),
        "co": np.linspace(0.5, 1.0, 20),
        "o3": np.linspace(20, 30, 20),
    })
    result = evaluate_synthetic_anomalies(frame, anomaly_fraction=0.10)
    assert len(result["injected_indices"]) == 2
    assert int(result["labeled_data"]["injected_anomaly"].sum()) == 2


def test_anomaly_detection_does_not_impute_missing_pollutants_to_zero() -> None:
    frame = pd.DataFrame({
        "pm2_5": [10.0, 12.0, np.nan, 11.0],
        "pm10": [20.0, 22.0, 21.0, 19.0],
    })
    result = detect_anomalies(frame, pollutant_cols=["pm2_5", "pm10"])
    assert pd.isna(result.loc[2, "anomaly_score"])
    assert not result.loc[2, "is_anomaly"]


def test_real_anomaly_metrics_use_chronological_labeled_holdout() -> None:
    timestamps = pd.date_range("2026-01-01", periods=100, freq="h")
    frame = pd.DataFrame({
        "timestamp": timestamps,
        "documented_event": ["no"] * 70 + ["yes" if index % 2 else "no" for index in range(30)],
    })
    for index, pollutant in enumerate(["pm2_5", "pm10", "no2", "so2", "co", "o3"]):
        frame[pollutant] = np.linspace(10 + index, 20 + index, len(frame))
    result = evaluate_real_anomalies(frame.sample(frac=1, random_state=5))
    assert result["status"] == "ok"
    assert result["training_rows"] == 70
    assert result["test_rows"] == 30
    assert result["labeled_data"]["timestamp"].min() == timestamps[70]


def test_forecast_fallbacks_use_same_configured_chronological_test_periods(monkeypatch) -> None:
    monkeypatch.setattr(forecasting, "Prophet", None)
    monkeypatch.setattr(forecasting, "cross_validation", None)
    monkeypatch.setattr(forecasting, "performance_metrics", None)
    monkeypatch.setattr(forecasting, "ttest_rel", None)
    monkeypatch.setattr(
        forecasting,
        "_fit_prophet_predictions",
        lambda train, stamps: (_ for _ in ()).throw(RuntimeError("Mock Prophet failure")),
    )
    monkeypatch.setattr(
        forecasting,
        "_fit_arima_predictions",
        lambda train, periods: np.repeat(float(train.iloc[-1]), periods),
    )
    frame = generate_synthetic_air_quality(
        {"Chennai": CITY_LOCATIONS["Chennai"]},
        days=14,
        end_time=pd.Timestamp("2026-10-23 19:00"),
    )
    result = forecasting.evaluate_forecast_models(
        frame,
        pollutants=["pm2_5", "pm10"],
        initial="168 hours",
        period="72 hours",
        horizon="24 hours",
    )
    first = result["comparisons"]["pm2_5"]
    second = result["comparisons"]["pm10"]
    pd.testing.assert_frame_equal(first[["ds", "cutoff"]], second[["ds", "cutoff"]])
    assert len(first) == 72
    assert first.groupby("cutoff").size().tolist() == [24, 24, 24]
    assert first.groupby("cutoff").size().index.to_series().diff().dropna().eq(pd.Timedelta(hours=72)).all()
    assert result["prophet_fallbacks"] == 6
    assert result["metrics"].loc[result["metrics"]["Model"] == "Prophet", "Fallback folds"].eq(3).all()


def test_forecast_driver_shap_explanation_includes_weather_features() -> None:
    timestamps = pd.date_range("2026-01-01", periods=72, freq="h")
    rng = np.random.default_rng(42)
    temperature = rng.normal(28, 3, len(timestamps))
    humidity = rng.uniform(40, 90, len(timestamps))
    rainfall = rng.uniform(0, 5, len(timestamps))
    weather = pd.DataFrame({
        "timestamp": timestamps,
        "temperature": temperature,
        "humidity": humidity,
        "precipitation": rainfall,
        "wind_speed": rng.uniform(0, 8, len(timestamps)),
    })
    forecast = pd.DataFrame({"timestamp": timestamps})
    for pollutant in ["pm2_5", "pm10", "no2", "so2", "co", "o3"]:
        forecast[pollutant] = rng.uniform(1, 100, len(timestamps))
    forecast["pm2_5"] = 30 + temperature * 0.5 - humidity * 0.08 + rainfall * 0.2 + rng.normal(0, 1, len(timestamps))

    result = explain_forecast_drivers(forecast, weather)

    assert result["status"] == "ok"
    assert {"temperature", "humidity", "precipitation"}.issubset(result["feature_names"])
    assert len(result["contributions"]) >= 3
    import matplotlib.pyplot as plt
    plt.close(result["figure"])


def test_animated_pollution_map_uses_only_shared_timestamps() -> None:
    first = pd.DataFrame({
        "timestamp": pd.date_range("2026-01-01", periods=3, freq="h"),
        "pm2_5": [10.0, 12.0, 14.0],
    })
    second = pd.DataFrame({
        "timestamp": pd.date_range("2026-01-01 01:00", periods=3, freq="h"),
        "pm2_5": [20.0, 22.0, 24.0],
    })
    result = build_pollution_animation_data(
        {
            "First": (13.0, 80.0, first),
            "Second": (12.0, 79.0, second),
        },
        "pm2_5",
    )
    assert result["Location"].nunique() == 2
    assert result["timestamp"].nunique() == 2
    assert result.groupby("timestamp").size().eq(2).all()


def test_regression_metrics_hand_computed() -> None:
    actual = pd.Series([1.0, 2.0, 3.0])
    predicted = pd.Series([2.0, 2.0, 1.0])
    metrics = _regression_metrics(actual, predicted)
    assert metrics["MAE"] == 1.0
    assert np.isclose(metrics["RMSE"], np.sqrt(5 / 3))
    assert np.isclose(metrics["MAPE (%)"], (100 + 0 + (2 / 3 * 100)) / 3)


def test_synthetic_generator_has_commute_seasonality_and_ar1_noise() -> None:
    frame = generate_synthetic_air_quality({"Chennai": CITY_LOCATIONS["Chennai"]}, days=30, seed=7)
    frame["hour"] = frame["timestamp"].dt.hour
    morning = frame.loc[frame["hour"].isin([8, 9, 10]), "pm2_5"].mean()
    midday = frame.loc[frame["hour"].isin([13, 14, 15]), "pm2_5"].mean()
    autocorrelation = frame["pm2_5"].autocorr(lag=1)
    assert morning > midday
    assert autocorrelation > 0.35


def test_synthetic_generator_is_repeatable_for_fixed_endpoint() -> None:
    end_time = pd.Timestamp("2026-10-23 19:00:00")
    location = {"Chennai": CITY_LOCATIONS["Chennai"]}

    first = generate_synthetic_air_quality(location, days=14, seed=42, end_time=end_time)
    second = generate_synthetic_air_quality(location, days=14, seed=42, end_time=end_time)

    pd.testing.assert_frame_equal(first, second)
    assert len(first) == 337
    assert first["timestamp"].min() == pd.Timestamp("2026-10-09 19:00:00")
    assert first["timestamp"].max() == end_time


def test_rmse_chart_uses_values_from_metrics_csv(tmp_path) -> None:
    import matplotlib.pyplot as plt

    rows = [
        {"Pollutant": pollutant, "Model": model, "RMSE": pollutant_index + model_index / 10}
        for pollutant_index, pollutant in enumerate(["pm2_5", "pm10", "no2", "so2", "co", "o3"], start=1)
        for model_index, model in enumerate(["Prophet", "Naive", "ARIMA"], start=1)
    ]
    metrics_path = tmp_path / "evaluation_metrics_full.csv"
    pd.DataFrame(rows).to_csv(metrics_path, index=False)
    table_path = tmp_path / "evaluation_metrics_table.tex"
    figure, axis = plt.subplots()

    _plot_rmse_comparison(metrics_path, axis)
    _write_rmse_latex_table(metrics_path, table_path)

    assert [container.get_label() for container in axis.containers] == ["Prophet", "Naive", "ARIMA"]
    for model_index, container in enumerate(axis.containers, start=1):
        expected = [index + model_index / 10 for index in range(1, 7)]
        assert np.allclose([bar.get_height() for bar in container], expected)
    assert [tick.get_text() for tick in axis.get_xticklabels()] == ["PM2.5", "PM10", "NO₂", "SO2", "CO", "O₃"]
    assert r"PM2.5 & \textbf{1.1000} & 1.2000 & 1.3000\\" in table_path.read_text(encoding="utf-8")
    plt.close(figure)


def test_real_comparison_has_stable_shape_when_source_unavailable() -> None:
    synthetic_forecast = {"metrics": pd.DataFrame([{"Pollutant": "pm2_5", "Model": "ARIMA", "MAE": 1.0, "RMSE": 1.2, "MAPE (%)": 3.0}])}
    empty_real = {"metrics": pd.DataFrame(), "status": "unavailable"}
    synthetic_anomaly = {"precision": 0.8, "recall": 0.7, "f1": 0.75, "status": "ok"}
    unavailable_real_anomaly = {"status": "unavailable"}
    comparison = build_comparison_table(synthetic_forecast, empty_real, synthetic_anomaly, unavailable_real_anomaly)
    assert not comparison.empty
    assert {"Synthetic MAE", "Real MAE", "Synthetic Precision", "Real Precision"}.issubset(comparison.columns)


def test_forecast_comparison_plot_keeps_rolling_folds_disconnected() -> None:
    import matplotlib.pyplot as plt

    cutoffs = pd.to_datetime(["2026-01-01", "2026-01-04", "2026-01-07"])
    rows = []
    for cutoff in cutoffs:
        for hour in range(1, 25):
            rows.append({
                "ds": cutoff + pd.Timedelta(hours=hour),
                "actual": float(hour),
                "Prophet": float(hour) + 1,
                "Naive": 1.0,
                "ARIMA": float(hour) - 1,
                "cutoff": cutoff,
            })
    comparison = pd.DataFrame(rows).sample(frac=1, random_state=4)
    figure, axis = plt.subplots()

    _plot_fold_comparison(comparison, axis)

    assert len(axis.lines) == 12
    assert [len(line.get_xdata()) for line in axis.lines] == [24] * 12
    assert len({line.get_label() for line in axis.lines[:4]}) == 4
    plt.close(figure)
