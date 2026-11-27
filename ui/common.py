from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data_ingest import (
    TAMIL_NADU_LOCATIONS,
    fetch_cpcb_realtime,
    geocode_location,
    load_air_quality_forecast,
    load_air_quality_snapshot,
    load_weather_bundle,
)
from evaluation import run_evaluation


def fmt(value: Any, suffix: str = "", digits: int = 1) -> str:
    if value is None or pd.isna(value):
        return "Unavailable"
    return f"{float(value):.{digits}f}{suffix}"


def metric_card(label: str, value: str) -> None:
    st.markdown(
        f"<div class='metric-card'><div class='metric-label'>{label}</div><div class='metric-value'>{value}</div></div>",
        unsafe_allow_html=True,
    )


def clean_chart(fig: go.Figure, height: int = 330) -> go.Figure:
    """Apply a compact, consistent visual treatment to analytics charts."""
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin={"l": 12, "r": 12, "t": 48, "b": 12},
        font={"family": "Arial, sans-serif", "color": "#294752", "size": 12},
        colorway=["#087f8c", "#e9a72f", "#d95d39", "#3b6ea5", "#6b4f9b", "#3c8d68"],
        title={"font": {"size": 16, "color": "#142f43"}, "x": 0.02, "xanchor": "left"},
        legend={"orientation": "h", "y": 1.02, "x": 0, "yanchor": "bottom"},
        paper_bgcolor="rgba(255,255,255,0)",
        plot_bgcolor="#ffffff",
        hoverlabel={"bgcolor": "#142f43", "font": {"color": "#ffffff"}},
    )
    fig.update_xaxes(
        showgrid=False,
        zeroline=False,
        linecolor="#c9d9dc",
        tickfont={"color": "#48626c"},
        title_font={"color": "#294752"},
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor="#e7eff0",
        zeroline=False,
        linecolor="#c9d9dc",
        tickfont={"color": "#48626c"},
        title_font={"color": "#294752"},
    )
    return fig


def location_record(name: str) -> dict[str, Any]:
    record = dict(TAMIL_NADU_LOCATIONS[name])
    record["name"] = name
    return record


@st.cache_data(ttl=600, show_spinner=False)
def cached_bundle(
    name: str,
    lat: float,
    lon: float,
    district: str,
    kind: str,
    api_key: str,
) -> dict[str, Any]:
    return load_weather_bundle(
        {"name": name, "lat": lat, "lon": lon, "district": district, "kind": kind},
        api_key,
    )


@st.cache_data(ttl=600, show_spinner=False)
def cached_geocode(query: str, api_key: str) -> list[dict[str, Any]]:
    return geocode_location(query, api_key)


@st.cache_data(ttl=600, show_spinner=False)
def cached_air_quality(
    name: str,
    lat: float,
    lon: float,
    api_key: str,
) -> dict[str, Any]:
    return load_air_quality_snapshot({"name": name, "lat": lat, "lon": lon}, api_key)


@st.cache_data(ttl=600, show_spinner=False)
def cached_air_quality_forecast(
    name: str,
    lat: float,
    lon: float,
    api_key: str,
) -> dict[str, Any]:
    return load_air_quality_forecast({"name": name, "lat": lat, "lon": lon}, api_key)


@st.cache_data(ttl=900, show_spinner=False)
def cached_cpcb_realtime(state: str = "Tamil Nadu") -> dict[str, Any]:
    return fetch_cpcb_realtime(state=state)


def build_pollution_animation_data(
    forecasts: dict[str, tuple[float, float, pd.DataFrame]],
    pollutant: str,
) -> pd.DataFrame:
    """Combine provider forecasts only at timestamps shared by all locations."""
    valid_frames = {}
    for name, (latitude, longitude, frame) in forecasts.items():
        if pollutant not in frame or frame.empty:
            continue
        local = frame[["timestamp", pollutant]].copy()
        local["timestamp"] = _normalize_tamil_nadu_timestamps(local["timestamp"])
        local[pollutant] = pd.to_numeric(local[pollutant], errors="coerce")
        local = local.dropna(subset=["timestamp", pollutant]).drop_duplicates("timestamp")
        if not local.empty:
            local["Location"] = name
            local["Latitude"] = latitude
            local["Longitude"] = longitude
            valid_frames[name] = local
    if len(valid_frames) < 2:
        return pd.DataFrame()

    shared_times = set.intersection(
        *(set(frame["timestamp"]) for frame in valid_frames.values())
    )
    if not shared_times:
        return pd.DataFrame()
    result = pd.concat(valid_frames.values(), ignore_index=True)
    result = result[result["timestamp"].isin(shared_times)].copy()
    result["Time"] = result["timestamp"].dt.strftime("%Y-%m-%d %H:%M")
    return result.sort_values(["timestamp", "Location"]).reset_index(drop=True)


def _normalize_tamil_nadu_timestamps(values: pd.Series) -> pd.Series:
    timestamps = pd.to_datetime(values, errors="coerce")
    if timestamps.dt.tz is None:
        return timestamps.dt.tz_localize("Asia/Kolkata")
    return timestamps.dt.tz_convert("Asia/Kolkata")


@st.cache_data(ttl=3600, show_spinner=False)
def cached_evaluation(city: str) -> dict[str, Any]:
    return run_evaluation(city)


def pollution_row(snapshot: dict[str, Any]) -> pd.Series:
    return pd.Series(snapshot.get("pollutants", {}), dtype="float64")
