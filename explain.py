from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    import shap
except Exception:  # pragma: no cover - fallback when SHAP is unavailable
    shap = None

from sklearn.ensemble import RandomForestRegressor


WEATHER_DRIVER_COLUMNS = {
    "temperature": "Temperature",
    "humidity": "Relative humidity",
    "precipitation": "Rainfall",
    "wind_speed": "Wind speed",
}


def explain_forecast_drivers(
    forecast: pd.DataFrame,
    weather: pd.DataFrame,
    target: str = "pm2_5",
) -> dict[str, object]:
    """Explain an in-window PM2.5 surrogate prediction with local SHAP values.

    The surrogate is fitted to provider forecast rows; it does not expose the
    provider's internal model and its feature attributions are not causal.
    """
    pollutant_columns = ["pm2_5", "pm10", "no2", "so2", "co", "o3"]
    if forecast.empty or weather.empty or target not in pollutant_columns:
        return {"status": "unavailable", "reason": "Pollutant and weather forecast rows are required."}

    weather_columns = [column for column in WEATHER_DRIVER_COLUMNS if column in weather.columns]
    if not weather_columns:
        return {"status": "unavailable", "reason": "No aligned weather forecast features are available."}
    if shap is None:
        return {"status": "unavailable", "reason": "SHAP is not installed in this environment."}
    selected_pollutants = [column for column in pollutant_columns if column != target and column in forecast.columns]
    forecast_features = forecast[["timestamp", target, *selected_pollutants]].copy()
    weather_features = weather[["timestamp", *weather_columns]].copy()
    forecast_features["timestamp"] = pd.to_datetime(forecast_features["timestamp"], errors="coerce")
    weather_features["timestamp"] = pd.to_datetime(weather_features["timestamp"], errors="coerce")
    merged = forecast_features.merge(
        weather_features,
        on="timestamp",
        how="inner",
        validate="one_to_one",
    )
    feature_columns = [*selected_pollutants, *weather_columns]
    working = merged[["timestamp", target, *feature_columns]].replace([np.inf, -np.inf], np.nan).dropna()
    feature_columns = [column for column in feature_columns if working[column].nunique() > 1]
    if len(working) < 24 or not feature_columns:
        return {
            "status": "unavailable",
            "reason": "At least 24 complete aligned forecast rows with varying features are required.",
            "aligned_rows": len(working),
        }

    model = RandomForestRegressor(
        n_estimators=200,
        min_samples_leaf=2,
        random_state=42,
    )
    model.fit(working[feature_columns], working[target])
    sample = working[feature_columns].iloc[[-1]]
    explanation = shap.TreeExplainer(model)(sample)
    contribution_values = np.asarray(explanation.values, dtype=float).reshape(-1)
    contributions = pd.Series(contribution_values, index=feature_columns).sort_values()

    figure, axis = plt.subplots(figsize=(8, max(3.5, len(contributions) * 0.34)))
    axis.barh(
        [WEATHER_DRIVER_COLUMNS.get(name, name.upper()) for name in contributions.index],
        contributions.values,
        color=["#d95d39" if value > 0 else "#087f8c" for value in contributions.values],
    )
    axis.axvline(0, color="#526a74", linewidth=0.8)
    axis.set_title(f"Local SHAP contributions to surrogate PM2.5 prediction")
    axis.set_xlabel("Contribution to predicted concentration")
    axis.grid(axis="x", alpha=0.2)
    figure.tight_layout()
    return {
        "status": "ok",
        "figure": figure,
        "contributions": contributions,
        "aligned_rows": len(working),
        "timestamp": working["timestamp"].iloc[-1],
        "predicted": float(model.predict(sample)[0]),
        "forecast_value": float(working[target].iloc[-1]),
        "feature_names": feature_columns,
    }


def explain_anomaly(df: pd.DataFrame, pollutant_cols: list[str] | None = None, anomaly_index: int | None = None):
    """Explain a random-forest PSI surrogate or show observed-median deviations."""
    if df is None or df.empty:
        fig = plt.figure(figsize=(6, 4))
        fig.text(0.5, 0.5, "No anomaly data available", ha="center", va="center")
        bar_fig = plt.figure(figsize=(6, 4))
        bar_fig.text(0.5, 0.5, "No feature contributions", ha="center", va="center")
        return fig, bar_fig, "No anomaly data is available for explanation."

    pollutant_cols = pollutant_cols or [col for col in df.columns if col not in {"timestamp", "city", "lat", "lon", "is_anomaly", "anomaly_score", "psi", "psi_category"}]
    if anomaly_index is None:
        anomaly_index = len(df) - 1
    anomaly_index = max(0, min(anomaly_index, len(df) - 1))
    available_columns = [column for column in pollutant_cols if column in df.columns]
    observations = df[available_columns].apply(pd.to_numeric, errors="coerce")
    observations = observations.replace([np.inf, -np.inf], np.nan)
    sample_values = observations.iloc[anomaly_index]
    feature_columns = sample_values.index[sample_values.notna()].tolist()

    summary_fig, summary_axis = plt.subplots(figsize=(7, 4))
    bar_fig, bar_axis = plt.subplots(figsize=(8, 4))
    if not feature_columns:
        summary_axis.text(0.5, 0.5, "No valid pollutant measurements for this observation.", ha="center", va="center")
        summary_axis.set_axis_off()
        bar_axis.set_axis_off()
        return summary_fig, bar_fig, "No valid pollutant measurements are available to explain this observation."

    target = pd.to_numeric(df.get("psi", pd.Series(index=df.index, dtype=float)), errors="coerce")
    training = observations[feature_columns].copy()
    training["psi"] = target
    training = training.dropna()
    explanation = "This chart explains a Random Forest surrogate for the custom PSI score; it does not explain the Isolation Forest anomaly detector."

    if shap is not None and len(training) >= 2:
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(training[feature_columns], training["psi"])
        sample = sample_values[feature_columns].to_frame().T
        shap_values = shap.TreeExplainer(model)(sample).values
        contribution_values = np.asarray(shap_values, dtype=float).reshape(-1)
        contributions = pd.Series(contribution_values, index=feature_columns).sort_values()
        summary_axis.barh(
            contributions.index,
            contributions.values,
            color=["#d95d39" if value > 0 else "#087f8c" for value in contributions.values],
        )
        summary_axis.axvline(0, color="#526a74", linewidth=0.8)
        summary_axis.set_title("SHAP values: Random Forest surrogate for custom PSI")
        summary_axis.set_xlabel("Contribution to surrogate PSI prediction")
        bar_axis.bar(
            contributions.index,
            contributions.values,
            color=["#d95d39" if value > 0 else "#087f8c" for value in contributions.values],
        )
        bar_axis.axhline(0, color="#526a74", linewidth=0.8)
        bar_axis.set_title("Local surrogate PSI contributions (SHAP)")
        bar_axis.set_ylabel("SHAP value")
        bar_axis.tick_params(axis="x", rotation=30)
        explanation += " SHAP values are surrogate associations, not causal effects."
    else:
        medians = observations[feature_columns].median()
        standard_deviations = observations[feature_columns].std(ddof=0).replace(0, np.nan)
        deviations = ((sample_values[feature_columns] - medians) / standard_deviations).dropna().sort_values()
        if deviations.empty:
            summary_axis.text(0.5, 0.5, "No variable pollutant measurements for deviation analysis.", ha="center", va="center")
            summary_axis.set_axis_off()
            bar_axis.set_axis_off()
            return summary_fig, bar_fig, "A PSI surrogate explanation is unavailable; the observed measurements have no variable baseline for comparison."
        colors = ["#d95d39" if value > 0 else "#087f8c" for value in deviations.values]
        summary_axis.barh(deviations.index, deviations.values, color=colors)
        summary_axis.axvline(0, color="#526a74", linewidth=0.8)
        summary_axis.set_title("Pollutant deviations from observed median")
        summary_axis.set_xlabel("Standard deviations from observed median")
        bar_axis.bar(deviations.index, deviations.values, color=colors)
        bar_axis.axhline(0, color="#526a74", linewidth=0.8)
        bar_axis.set_title("Measured pollutant deviations (SHAP unavailable)")
        bar_axis.set_ylabel("Standard deviations from observed median")
        bar_axis.tick_params(axis="x", rotation=30)
        explanation = "SHAP is unavailable or there are too few complete observations for the PSI surrogate. These are standardized deviations from each pollutant's observed median, not Isolation Forest explanations."

    summary_fig.tight_layout()
    bar_fig.tight_layout()
    return summary_fig, bar_fig, explanation
