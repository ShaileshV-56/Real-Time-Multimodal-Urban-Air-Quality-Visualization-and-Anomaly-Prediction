from __future__ import annotations

import math
from typing import Dict

import pandas as pd

WHO_LIMITS: Dict[str, float] = {
    "pm2_5": 15.0,
    "pm10": 45.0,
    "no2": 25.0,
    "so2": 40.0,
    "co": 4.0,
    "o3": 100.0,
}

DEFAULT_WEIGHTS: Dict[str, float] = {
    "pm2_5": 0.30,
    "pm10": 0.20,
    "no2": 0.20,
    "so2": 0.10,
    "co": 0.10,
    "o3": 0.10,
}


def normalize_pollutant(value: float, threshold: float) -> float:
    """Convert pollutant concentration to a 0-1 normalized severity score based on WHO limits."""
    if threshold <= 0:
        return 0.0
    return min(float(value) / float(threshold), 1.0)


def compute_psi(row: pd.Series, weights: Dict[str, float] | None = None) -> float:
    """Compute a custom Pollution Sensitivity Index (PSI) for a single observation."""
    weights = weights or DEFAULT_WEIGHTS
    numerator = 0.0
    denominator = 0.0

    for pollutant, threshold in WHO_LIMITS.items():
        if pollutant not in row:
            continue
        raw_value = pd.to_numeric(pd.Series([row[pollutant]]), errors="coerce").iloc[0]
        if pd.isna(raw_value) or not math.isfinite(float(raw_value)) or raw_value < 0:
            continue
        weight = pd.to_numeric(pd.Series([weights.get(pollutant, 1.0)]), errors="coerce").iloc[0]
        if pd.isna(weight) or not math.isfinite(float(weight)) or weight <= 0:
            continue
        normalized = normalize_pollutant(raw_value, threshold)
        numerator += float(weight) * normalized
        denominator += float(weight)

    if denominator == 0:
        return float("nan")
    return max(0.0, min(1.0, numerator / denominator))


def psi_category(score: float) -> str:
    """Convert the normalized PSI to a public-facing category label."""
    if pd.isna(score):
        return "Unavailable"
    if score < 0.20:
        return "Good"
    if score < 0.40:
        return "Moderate"
    if score < 0.60:
        return "Unhealthy for Sensitive Groups"
    if score < 0.80:
        return "Unhealthy"
    return "Hazardous"


def psi_recommendation(score: float) -> str:
    """Return a simple health recommendation string based on current PSI score."""
    category = psi_category(score)
    if category == "Unavailable":
        return "A custom PSI recommendation is unavailable because no valid pollutant measurements were reported."
    if category == "Good":
        return "Air quality is acceptable for most people. Outdoor activities are generally safe."
    if category == "Moderate":
        return "Sensitive groups should reduce prolonged outdoor exertion, especially children and older adults."
    if category == "Unhealthy for Sensitive Groups":
        return "Children, older adults, and people with asthma should limit strenuous outdoor activity."
    if category == "Unhealthy":
        return "Everyone should reduce outdoor exertion and keep any respiratory symptoms in check."
    return "Avoid outdoor exposure whenever possible. Seek cleaner air and follow local public health alerts."


def add_psi_column(df: pd.DataFrame, weights: Dict[str, float] | None = None) -> pd.DataFrame:
    """Attach the PSI score to a pollution DataFrame."""
    output = df.copy()
    output["psi"] = output.apply(lambda row: compute_psi(row, weights), axis=1)
    output["psi_category"] = output["psi"].apply(psi_category)
    return output
