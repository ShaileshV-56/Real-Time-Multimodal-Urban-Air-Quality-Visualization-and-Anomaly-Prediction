from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

try:
    from scipy.stats import ttest_rel
except Exception:  # pragma: no cover - optional evaluation dependency
    ttest_rel = None

try:
    from prophet import Prophet
except Exception:  # pragma: no cover - fallback for environments without Prophet
    Prophet = None

try:
    from prophet.diagnostics import cross_validation, performance_metrics
except Exception:  # pragma: no cover - fallback for environments without Prophet
    cross_validation = None
    performance_metrics = None

try:
    from statsmodels.tsa.arima.model import ARIMA
except Exception:  # pragma: no cover - optional evaluation dependency
    ARIMA = None


def _regression_metrics(actual: pd.Series, predicted: pd.Series) -> dict[str, float]:
    """Calculate error metrics used in the paper evaluation.

    MAE is the average absolute error, RMSE penalizes larger errors more strongly,
    and MAPE expresses average error as a percentage of the observed value.
    Zero actual values are excluded from MAPE because percentage error is undefined.
    """
    actual_values = np.asarray(actual, dtype=float)
    predicted_values = np.asarray(predicted, dtype=float)
    errors = predicted_values - actual_values
    nonzero = actual_values != 0
    mape = np.mean(np.abs(errors[nonzero] / actual_values[nonzero])) * 100 if nonzero.any() else np.nan
    return {
        "MAE": float(np.mean(np.abs(errors))),
        "RMSE": float(np.sqrt(np.mean(errors ** 2))),
        "MAPE (%)": float(mape),
    }


def _fit_prophet_predictions(train: pd.DataFrame, timestamps: pd.Series) -> np.ndarray:
    """Fit Prophet on train and predict the supplied held-out timestamps."""
    if Prophet is None:
        raise RuntimeError("Prophet is unavailable in this environment.")
    model = Prophet(
        yearly_seasonality=False,
        weekly_seasonality=True,
        daily_seasonality=True,
        seasonality_mode="additive",
    )
    model.fit(train)
    future = pd.DataFrame({"ds": pd.to_datetime(timestamps).dt.tz_localize(None)})
    return model.predict(future)["yhat"].to_numpy(dtype=float)


def _fit_arima_predictions(train: pd.Series, periods: int) -> np.ndarray:
    """Fit a small ARIMA(1, 0, 0) model for a comparable baseline."""
    if ARIMA is None:
        raise RuntimeError("statsmodels is unavailable in this environment.")
    model = ARIMA(train.astype(float).to_numpy(), order=(1, 0, 0), trend="c", enforce_stationarity=False, enforce_invertibility=False)
    fitted = model.fit()
    predictions = np.asarray(fitted.forecast(steps=periods), dtype=float)
    if not np.isfinite(predictions).all():
        raise RuntimeError("ARIMA produced non-finite predictions.")
    return predictions


def _rolling_cutoffs(
    model_df: pd.DataFrame,
    horizon: str = "24 hours",
    period: str = "72 hours",
    initial: str = "168 hours",
) -> list[pd.Timestamp]:
    """Choose chronological cutoffs using the configured CV windows."""
    horizon_delta = pd.Timedelta(horizon)
    initial_delta = pd.Timedelta(initial)
    period_delta = pd.Timedelta(period)
    if horizon_delta <= pd.Timedelta(0) or initial_delta <= pd.Timedelta(0) or period_delta <= pd.Timedelta(0):
        raise ValueError("Forecast initial, period, and horizon windows must be positive.")
    latest = model_df["ds"].max() - horizon_delta
    start = model_df["ds"].min() + initial_delta
    if latest <= start:
        fallback_cutoff = model_df["ds"].iloc[max(1, len(model_df) // 2)]
        return [pd.Timestamp(fallback_cutoff)]
    cutoffs = []
    cutoff = start
    while cutoff <= latest:
        cutoffs.append(cutoff)
        cutoff += period_delta
    return cutoffs


def evaluate_forecast_models(
    df: pd.DataFrame,
    pollutants: list[str] | None = None,
    horizon: str = "24 hours",
    period: str = "72 hours",
    initial: str = "168 hours",
) -> dict[str, Any]:
    """Run rolling-origin Prophet, naive, and ARIMA evaluation for all pollutants.

    Prophet's built-in cross_validation creates several historical cutoffs. The
    naive and ARIMA predictions are generated at those same cutoffs so every
    model is compared on matching timestamps. A paired t-test compares the
    absolute Prophet and naive errors at each shared prediction point.
    """
    if df is None or df.empty:
        raise ValueError("Forecast evaluation requires a non-empty DataFrame.")
    pollutants = pollutants or ["pm2_5", "pm10", "no2", "so2", "co", "o3"]
    metrics_rows: list[dict[str, Any]] = []
    significance_rows: list[dict[str, Any]] = []
    comparisons: dict[str, pd.DataFrame] = {}
    arima_fallbacks = 0
    prophet_fallbacks = 0

    for pollutant in pollutants:
        if pollutant not in df.columns:
            continue
        model_df = df[["timestamp", pollutant]].copy().rename(columns={"timestamp": "ds", pollutant: "y"})
        model_df["ds"] = pd.to_datetime(model_df["ds"]).dt.tz_localize(None)
        model_df = model_df.dropna().sort_values("ds").reset_index(drop=True)
        if len(model_df) < 48:
            continue

        prophet_cv = None
        if Prophet is not None and cross_validation is not None and performance_metrics is not None:
            try:
                model = Prophet(yearly_seasonality=False, weekly_seasonality=True, daily_seasonality=True, seasonality_mode="additive")
                model.fit(model_df)
                prophet_cv = cross_validation(model, initial=initial, period=period, horizon=horizon, parallel=None)
                # This call is intentional: it validates Prophet's own rolling
                # performance pipeline and provides standard horizon metrics.
                performance_metrics(prophet_cv, rolling_window=1)
            except Exception:
                prophet_cv = None

        if prophet_cv is None or prophet_cv.empty:
            # Fallback rolling-origin path retains comparable cutoffs when
            # CmdStan or Prophet diagnostics are unavailable.
            rows = []
            for cutoff in _rolling_cutoffs(model_df, horizon, period, initial):
                train = model_df[model_df["ds"] <= cutoff]
                test = model_df[(model_df["ds"] > cutoff) & (model_df["ds"] <= cutoff + pd.Timedelta(horizon))]
                if test.empty:
                    continue
                used_fallback = False
                try:
                    predictions = _fit_prophet_predictions(train, test["ds"])
                except Exception:
                    predictions = np.repeat(float(train["y"].iloc[-1]), len(test))
                    used_fallback = True
                    prophet_fallbacks += 1
                rows.extend({"ds": stamp, "y": actual, "yhat": prediction, "cutoff": cutoff, "prophet_fallback": used_fallback} for stamp, actual, prediction in zip(test["ds"], test["y"], predictions))
            prophet_cv = pd.DataFrame(rows)

        if prophet_cv.empty:
            continue
        if "prophet_fallback" not in prophet_cv:
            prophet_cv["prophet_fallback"] = False
        prophet_cv["naive"] = prophet_cv["cutoff"].map(lambda cutoff: float(model_df.loc[model_df["ds"] <= cutoff, "y"].iloc[-1]))
        arima_predictions = []
        arima_fold_fallbacks = 0
        for cutoff, group in prophet_cv.groupby("cutoff", sort=False):
            train = model_df[model_df["ds"] <= cutoff]["y"]
            try:
                prediction = _fit_arima_predictions(train, len(group))
            except Exception:
                prediction = np.repeat(float(train.iloc[-1]), len(group))
                arima_fallbacks += 1
                arima_fold_fallbacks += 1
            arima_predictions.extend(prediction)
        prophet_cv["arima"] = arima_predictions
        comparisons[pollutant] = prophet_cv[["ds", "y", "yhat", "naive", "arima", "cutoff", "prophet_fallback"]].rename(columns={"y": "actual", "yhat": "Prophet", "naive": "Naive", "arima": "ARIMA"})

        prophet_fold_fallbacks = int(
            prophet_cv.groupby("cutoff")["prophet_fallback"].first().sum()
        )
        for model_name, prediction_column in (("Prophet", "yhat"), ("Naive", "naive"), ("ARIMA", "arima")):
            values = _regression_metrics(prophet_cv["y"], prophet_cv[prediction_column])
            fallback_folds = (
                prophet_fold_fallbacks
                if model_name == "Prophet"
                else arima_fold_fallbacks
                if model_name == "ARIMA"
                else 0
            )
            metrics_rows.append({"Pollutant": pollutant, "Model": model_name, "CV points": len(prophet_cv), "Fallback folds": fallback_folds, **values})

        prophet_errors = np.abs(prophet_cv["y"].to_numpy() - prophet_cv["yhat"].to_numpy())
        naive_errors = np.abs(prophet_cv["y"].to_numpy() - prophet_cv["naive"].to_numpy())
        if ttest_rel is not None and len(prophet_errors) > 1:
            test_result = ttest_rel(prophet_errors, naive_errors, nan_policy="omit")
            statistic, p_value = float(test_result.statistic), float(test_result.pvalue)
        else:
            statistic, p_value = np.nan, np.nan
        significance_rows.append({"Pollutant": pollutant, "Paired points": len(prophet_errors), "t-statistic": statistic, "p-value": p_value, "alpha": 0.05, "significant_at_0.05": bool(p_value < 0.05) if not np.isnan(p_value) else False})

    return {
        "metrics": pd.DataFrame(metrics_rows),
        "significance": pd.DataFrame(significance_rows),
        "comparisons": comparisons,
        "arima_fallbacks": arima_fallbacks,
        "prophet_fallbacks": prophet_fallbacks,
    }


def evaluate_forecast(df: pd.DataFrame, pollutant: str = "pm2_5", test_fraction: float = 0.20) -> dict[str, Any]:
    """Evaluate Prophet against a naive last-value baseline on a chronological holdout.

    The final 20% is never used for training. This mirrors a real forecasting
    deployment and avoids random shuffling across time.
    """
    if df is None or df.empty or pollutant not in df.columns:
        raise ValueError(f"Evaluation requires a non-empty DataFrame with '{pollutant}'.")
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1.")

    model_df = df[["timestamp", pollutant]].copy().rename(columns={"timestamp": "ds", pollutant: "y"})
    model_df["ds"] = pd.to_datetime(model_df["ds"]).dt.tz_localize(None)
    model_df = model_df.dropna().sort_values("ds").reset_index(drop=True)
    split_index = max(2, int(len(model_df) * (1 - test_fraction)))
    if split_index >= len(model_df) or split_index < 2:
        raise ValueError("Not enough observations for a train/test split.")

    train = model_df.iloc[:split_index].copy()
    test = model_df.iloc[split_index:].copy()
    naive_predictions = np.repeat(float(train["y"].iloc[-1]), len(test))
    prophet_fallback = False
    try:
        prophet_predictions = _fit_prophet_predictions(train, test["ds"])
    except Exception:
        # The evaluation remains runnable when CmdStan/Prophet is unavailable,
        # but the result is labelled so it is not mistaken for a Prophet score.
        prophet_predictions = naive_predictions.copy()
        prophet_fallback = True

    comparison = pd.DataFrame({
        "timestamp": test["ds"],
        "actual": test["y"].to_numpy(dtype=float),
        "Prophet prediction": prophet_predictions,
        "Naive prediction": naive_predictions,
    })
    metrics = pd.DataFrame([
        {"Model": "Prophet (fallback: naive)" if prophet_fallback else "Prophet", **_regression_metrics(comparison["actual"], comparison["Prophet prediction"])},
        {"Model": "Naive last-value baseline", **_regression_metrics(comparison["actual"], comparison["Naive prediction"])},
    ])
    return {
        "metrics": metrics,
        "comparison": comparison,
        "train": train,
        "test": test,
        "split_index": split_index,
        "prophet_fallback": prophet_fallback,
    }


def forecast_pollutant(df: pd.DataFrame, pollutant: str = "pm2_5", periods: int = 24) -> pd.DataFrame:
    """Use Facebook Prophet to predict the next 24 hours for one pollutant and city."""
    if df is None or df.empty:
        raise ValueError("Forecast requires a non-empty DataFrame.")
    if pollutant not in df.columns:
        raise ValueError(f"Pollutant '{pollutant}' is not available in the data.")

    model_df = df[["timestamp", pollutant]].copy().rename(columns={"timestamp": "ds", pollutant: "y"})
    model_df["ds"] = pd.to_datetime(model_df["ds"]).dt.tz_localize(None)
    model_df = model_df.dropna().sort_values("ds").reset_index(drop=True)

    if model_df.empty or model_df["y"].nunique() <= 1:
        latest_value = float(model_df["y"].iloc[-1]) if not model_df.empty else 0.0
        future_ds = pd.date_range(start=pd.Timestamp.utcnow().floor("h"), periods=periods, freq="h")
        forecast = pd.DataFrame({
            "ds": future_ds,
            "yhat": [latest_value for _ in range(periods)],
            "yhat_lower": [latest_value for _ in range(periods)],
            "yhat_upper": [latest_value for _ in range(periods)],
        })
        return forecast

    # Prophet captures the daily/weekly seasonality of air pollution well, but the app keeps
    # a safe fallback so it still works in restricted environments where the Prophet package is absent.
    if Prophet is None:
        last_values = model_df["y"].tail(12).tolist()
        trend = pd.Series(last_values).pct_change().fillna(0.0)
        future_ds = pd.date_range(start=model_df["ds"].iloc[-1] + pd.Timedelta(hours=1), periods=periods, freq="h")
        forecast_values = []
        for idx in range(periods):
            base = last_values[-1] * (1 + trend.mean())
            forecast_values.append(max(base, 0.0))
        forecast = pd.DataFrame({
            "ds": future_ds,
            "yhat": forecast_values,
            "yhat_lower": [max(v * 0.9, 0.0) for v in forecast_values],
            "yhat_upper": [v * 1.1 for v in forecast_values],
        })
        return forecast

    model = Prophet(
        yearly_seasonality=False,
        weekly_seasonality=True,
        daily_seasonality=True,
        seasonality_mode="additive",
    )
    model.fit(model_df)

    future = model.make_future_dataframe(periods=periods, freq="h")
    prediction = model.predict(future)
    forecast = prediction[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(periods).reset_index(drop=True)
    return forecast
