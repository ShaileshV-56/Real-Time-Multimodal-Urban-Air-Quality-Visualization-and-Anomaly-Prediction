from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from scipy.stats import pearsonr
except Exception:  # pragma: no cover - optional reporting dependency
    pearsonr = None

from anomaly import DEFAULT_POLLUTANT_COLUMNS


def build_traffic_proxies(df: pd.DataFrame) -> pd.DataFrame:
    """Add transparent time-based mobility proxies to hourly station data.

    These proxies are not traffic counts. They encode expected human mobility
    timing and therefore provide statistical support for, rather than proof of,
    the dashboard's traffic-pattern heuristic.
    """
    output = df.copy()
    timestamps = pd.to_datetime(output["timestamp"], errors="coerce")
    output["hour_of_day"] = timestamps.dt.hour
    output["day_of_week"] = timestamps.dt.dayofweek
    output["is_sunday"] = (timestamps.dt.dayofweek == 6).astype(int)
    output["commute_period"] = timestamps.dt.hour.isin([8, 9, 10, 18, 19, 20]).astype(int)
    return output


def analyze_pollution_correlations(
    df: pd.DataFrame,
    pollutant_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Return pollutant correlations with hour, weekday and commute proxies."""
    if df is None or df.empty or "timestamp" not in df.columns:
        return pd.DataFrame(columns=["pollutant", "proxy", "correlation", "p_value", "n"])
    working = build_traffic_proxies(df)
    pollutants = pollutant_cols or [column for column in DEFAULT_POLLUTANT_COLUMNS if column in working.columns]
    proxies = ["hour_of_day", "day_of_week", "is_sunday", "commute_period"]
    rows: list[dict[str, Any]] = []
    for pollutant in pollutants:
        for proxy in proxies:
            pair = working[[pollutant, proxy]].apply(pd.to_numeric, errors="coerce").dropna()
            if len(pair) < 3 or pair[pollutant].nunique() < 2 or pair[proxy].nunique() < 2:
                correlation, p_value = np.nan, np.nan
            elif pearsonr is not None:
                result = pearsonr(pair[pollutant], pair[proxy])
                correlation, p_value = float(result.statistic), float(result.pvalue)
            else:
                correlation, p_value = float(pair[pollutant].corr(pair[proxy])), np.nan
            rows.append({"pollutant": pollutant, "proxy": proxy, "correlation": correlation, "p_value": p_value, "n": len(pair)})
    return pd.DataFrame(rows)


def plot_correlation_table(correlations: pd.DataFrame) -> plt.Figure:
    """Create a compact heatmap suitable for paper or dashboard output."""
    figure, axis = plt.subplots(figsize=(8, 4.5))
    if correlations.empty:
        axis.text(0.5, 0.5, "No observations available", ha="center", va="center")
        axis.set_axis_off()
        return figure
    matrix = correlations.pivot(index="pollutant", columns="proxy", values="correlation")
    image = axis.imshow(matrix.fillna(0).to_numpy(), cmap="RdYlBu_r", vmin=-1, vmax=1, aspect="auto")
    axis.set_xticks(range(len(matrix.columns)), matrix.columns, rotation=30, ha="right")
    axis.set_yticks(range(len(matrix.index)), matrix.index)
    axis.set_title("Pollutant association with mobility-time proxies")
    figure.colorbar(image, ax=axis, label="Pearson correlation")
    figure.tight_layout()
    return figure
