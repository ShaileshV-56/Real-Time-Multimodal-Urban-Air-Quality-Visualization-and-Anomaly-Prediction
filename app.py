from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from anomaly import detect_anomalies
from data_ingest import (
    POLLUTANT_COLUMNS,
    TAMIL_NADU_LOCATIONS,
    evaluation_location_for_district,
    get_api_key,
    pollutant_availability_report,
)
from explain import explain_anomaly, explain_forecast_drivers
from forecasting import forecast_pollutant
from index import compute_psi, psi_category
from ui.common import (
    cached_air_quality,
    cached_air_quality_forecast,
    cached_bundle,
    cached_cpcb_realtime,
    cached_evaluation,
    cached_geocode,
    build_pollution_animation_data,
    clean_chart,
    fmt,
    location_record,
    metric_card,
    pollution_row,
)
from ui.health_alerts import (
    AGE_GROUPS,
    age_group_label,
    build_health_alert,
    conservative_alert_score,
    translate,
)

MAJOR_CITY_ORDER = [
    "Chennai", "Coimbatore", "Madurai", "Tiruchirappalli", "Salem", "Tirunelveli",
    "Erode", "Vellore", "Thoothukudi", "Thanjavur", "Dindigul", "Hosur", "Nagercoil",
    "Kanchipuram", "Tiruppur", "Cuddalore", "Villupuram", "Karur", "Namakkal", "Sivakasi",
    "Ramanathapuram", "Pudukkottai", "Dharmapuri", "Krishnagiri", "Virudhunagar",
    "Nagapattinam", "Mayiladuthurai", "Tenkasi", "Ariyalur", "Perambalur", "Ranipet",
    "Tirupattur", "Kallakurichi", "Chengalpattu",
]

st.set_page_config(page_title="Real Time Multimodal Urban Air Quality Visualization and Anomaly Prediction", page_icon="🌤️", layout="wide")
language = st.sidebar.radio(
    "Language / மொழி",
    ["English", "தமிழ்"],
    horizontal=True,
    key="dashboard_language",
)
tr = lambda key: translate(key, language)

st.markdown("""
<style>
:root { --ink: #142f43; --teal: #087f8c; --teal-dark: #075d68; --line: #d5e2e5; --muted: #526a74; --gold: #e9a72f; --surface: #ffffff; --canvas: #f3f6f7; }
.stApp, .main { background: var(--canvas); color: #18313f; }
.block-container { padding: 1.75rem 2.5rem 3rem; max-width: 1500px; }
[data-testid="stAppViewContainer"] { background: var(--canvas); }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] { background: #12394a; border-right: 1px solid #0d2d3a; }
[data-testid="stSidebar"] * { color: #effafa; }
[data-testid="stSidebar"] [data-baseweb="select"] > div, [data-testid="stSidebar"] input { background: #214f5d; border-color: #76aab1; color: #ffffff; }
[data-testid="stSidebar"] [data-baseweb="select"] span, [data-testid="stSidebar"] input::placeholder { color: #e7f7f6; }
[data-testid="stSidebar"] [data-baseweb="select"] svg { fill: #e7f7f6; }
[data-testid="stSidebar"] hr { border-color: #376572; }
.hero { position: relative; overflow: hidden; padding: 1.65rem 1.9rem; border-radius: 12px; background: #0d5967; box-shadow: 0 10px 26px rgba(20, 67, 77, .14); }
.hero h1 { position: relative; z-index: 1; color: white; letter-spacing: 0; margin: 0 0 .35rem; font-size: clamp(1.8rem, 3vw, 2.8rem); }
.hero p { position: relative; z-index: 1; color: #d9f2f1; font-size: 1.02rem; margin: 0; }
.section-kicker { color: #075d68; font-size: .74rem; font-weight: 800; letter-spacing: .12em; text-transform: uppercase; margin: 1.6rem 0 .15rem; }
.location-strip { display: flex; justify-content: space-between; gap: 1rem; flex-wrap: wrap; align-items: center; margin: 1rem 0 1.35rem; padding: .75rem 1rem; background: #ffffff; border: 1px solid var(--line); border-radius: 9px; color: #526b75; font-size: .86rem; }
.location-strip strong { color: var(--ink); }
.metric-card { background: var(--surface); border: 1px solid var(--line); border-radius: 8px; padding: .8rem .9rem; min-height: 84px; box-shadow: 0 3px 12px rgba(20, 67, 77, .05); }
.metric-label { color: #48626c; font-size: .76rem; font-weight: 700; }
.metric-value { color: var(--ink); font-size: 1.32rem; font-weight: 750; line-height: 1.2; margin-top: .42rem; }
.source-note { color: #4d6872; font-size: .78rem; margin-top: .55rem; }
.stTabs [data-baseweb="tab-list"] { gap: .2rem; border-bottom: 1px solid var(--line); }
.stTabs [data-baseweb="tab"] { height: 40px; padding: 0 .75rem; color: #48626c; }
.stTabs [aria-selected="true"] { color: var(--teal-dark); font-weight: 750; }
.stPlotlyChart, [data-testid="stDataFrame"] { background: var(--surface); border: 1px solid var(--line); border-radius: 8px; padding: .15rem; }
.stButton > button { border-radius: 7px; border: 0; background: var(--gold); color: #182d38; font-weight: 750; }
.stButton > button:hover { background: #d99a19; color: #142f43; }
h1, h2, h3, h4 { color: var(--ink); letter-spacing: 0; }
[data-testid="stMarkdownContainer"], [data-testid="stMarkdownContainer"] p, [data-testid="stCaptionContainer"], label { color: #294752; }
[data-testid="stAlert"] { border-radius: 7px; }
[data-testid="stAlert"] p, [data-testid="stAlert"] strong { color: #18313f; }
[data-testid="stDataFrame"] { color: #18313f; }
[data-baseweb="popover"], [role="listbox"] { background: #ffffff; color: #18313f; }
[data-baseweb="popover"] *, [role="listbox"] * { color: #18313f; }
.stSelectbox [data-baseweb="select"] > div, .stMultiSelect [data-baseweb="select"] > div, .stTextInput input, .stNumberInput input { background: #ffffff; color: #18313f; border-color: #b9cdd1; }
[data-baseweb="select"] span, [data-baseweb="input"] input { color: #18313f; }
.stSlider [data-baseweb="slider"] div { color: #18313f; }
[data-testid="stDataFrame"] th { background: #e7f1f2; color: #17313f; }
[data-testid="stDataFrame"] td { color: #17313f; background: #ffffff; }
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3, [data-testid="stSidebar"] h4,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] [data-testid="stWidgetLabel"],
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
[data-testid="stSidebar"] label { color: #effafa; }
[data-testid="stMarkdownContainer"] .hero p { color: #d9f2f1; }
</style>
""", unsafe_allow_html=True)


def pollution_source_estimate(pollutants: pd.Series, weather: dict[str, Any], nearby_locations: list[str] | None = None) -> tuple[str, int, str]:
    """Estimate a likely pattern, not a confirmed physical emission source."""
    pm25, pm10 = pollutants.get("pm2_5"), pollutants.get("pm10")
    no2, so2, co, o3 = (pollutants.get(name) for name in ("no2", "so2", "co", "o3"))
    if any(pd.isna(value) for value in (pm25, pm10, no2, so2, co, o3)):
        return "Insufficient data", 0, "The API did not return all pollutant components."
    wind_speed = weather.get("wind_speed") or 0
    wind_direction = weather.get("wind_direction")
    nearby_text = f" Nearby reference locations: {', '.join(nearby_locations[:3])}." if nearby_locations else ""
    wind_text = f" Wind is {wind_speed:.1f} m/s" + (f" from {wind_direction:.0f}°" if wind_direction is not None else "") + "."
    if pm25 > 150 and co > 12:
        return "Fire / biomass-burning pattern", 72, f"High fine particles and carbon monoxide are consistent with a combustion plume.{wind_text}{nearby_text}"
    if pm10 > max(pm25 * 1.8, 80) and wind_speed < 5:
        return "Dust / construction pattern", 76, f"Coarse particles dominate while wind is relatively low.{wind_text}{nearby_text}"
    if no2 > 45 and pm25 > 35:
        return "Heavy-traffic pattern", 78, f"Nitrogen dioxide and fine particles are elevated together.{wind_text}{nearby_text}"
    if so2 > 35 and no2 > 30:
        return "Industrial-emission pattern", 70, f"Sulfur dioxide and nitrogen dioxide are elevated together.{wind_text}{nearby_text}"
    if o3 > 100 and no2 < 20:
        return "Photochemical-ozone pattern", 64, "Ozone is elevated while nitrogen dioxide is comparatively lower."
    return "Mixed / no dominant pattern", 45, "The current pollutant mix does not support a stronger heuristic attribution."


def pollution_event_classification(pollutants: pd.Series, weather: dict[str, Any]) -> tuple[str, int, str]:
    source, confidence, explanation = pollution_source_estimate(pollutants, weather)
    if source.startswith("Fire"):
        return "Combustion event", confidence, explanation
    if source.startswith("Dust"):
        return "Dust event", confidence, explanation
    if source.startswith("Industrial"):
        return "Industrial-pattern event", confidence, explanation
    if source.startswith("Heavy"):
        return "Traffic-pattern event", confidence, explanation
    if source == "Insufficient data":
        return "Unclassified", confidence, explanation
    return "No classified event", confidence, explanation


def simulated_psi(pollutants: pd.Series, traffic_change: float, wind_change: float) -> float:
    adjusted = pollutants.copy()
    traffic_factor = max(0.2, 1.0 + traffic_change * 0.45)
    dispersion_factor = max(0.35, 1.0 - max(wind_change, -0.8) * 0.20)
    for pollutant in ("pm2_5", "pm10", "no2"):
        adjusted[pollutant] = adjusted[pollutant] * traffic_factor * dispersion_factor
    return compute_psi(adjusted)


def hyperlocal_idw_psi(points: pd.DataFrame, latitude: float, longitude: float) -> float | None:
    """Estimate PSI at a target coordinate using inverse-distance weighting."""
    valid_points = points.loc[
        pd.to_numeric(points["PSI"], errors="coerce").notna()
        & np.isfinite(pd.to_numeric(points["PSI"], errors="coerce"))
    ].copy()
    if valid_points.empty:
        return None
    distances = ((valid_points["Latitude"] - latitude) ** 2 + (valid_points["Longitude"] - longitude) ** 2) ** 0.5
    if (distances == 0).any():
        return float(valid_points.loc[distances.idxmin(), "PSI"])
    weights = 1 / distances.clip(lower=0.001) ** 2
    return float((valid_points["PSI"] * weights).sum() / weights.sum())


def normalize_tamil_nadu_timestamps(values: pd.Series) -> pd.Series:
    timestamps = pd.to_datetime(values, errors="coerce")
    if timestamps.dt.tz is None:
        return timestamps.dt.tz_localize("Asia/Kolkata")
    return timestamps.dt.tz_convert("Asia/Kolkata")


st.markdown(
    f"<div class='hero'><h1>{tr('hero_title')}</h1><p>{tr('hero_caption')}</p></div>",
    unsafe_allow_html=True,
)

api_key = get_api_key()
if not api_key:
    st.info("Weather, geocoding and modelled air-quality data use Open-Meteo without an API key. Add OPENWEATHER_API_KEY only if you want OpenWeather as a fallback.")

with st.sidebar:
    st.header(tr("location_explorer"))
    districts = [tr("district_all")] + sorted({item["district"] for item in TAMIL_NADU_LOCATIONS.values()})
    district = st.selectbox(tr("district"), districts)
    district_locations = [name for name, item in TAMIL_NADU_LOCATIONS.items() if district == tr("district_all") or item["district"] == district]
    available_names = [name for name in MAJOR_CITY_ORDER if name in district_locations]
    available_names += sorted(name for name in district_locations if name not in available_names)
    if district == tr("district_all"):
        district_major_cities = ", ".join(MAJOR_CITY_ORDER[:10])
    else:
        district_major_cities = ", ".join(name for name in MAJOR_CITY_ORDER if name in district_locations) or "No major city preset; towns and rural locations are available."
    st.caption(f"{tr('major_cities')}: {district_major_cities}")
    selected_name = st.selectbox(tr("location"), available_names, index=available_names.index("Chennai") if "Chennai" in available_names else 0)
    st.divider()
    st.subheader(tr("search_heading"))
    search_query = st.text_input(tr("search"), placeholder="Katpadi, Vellore")
    if st.button(tr("resolve"), use_container_width=True):
        if not search_query.strip():
            st.info("Enter a location to search.")
        else:
            try:
                st.session_state["geo_results"] = cached_geocode(search_query, api_key)
            except Exception as exc:
                st.error(f"Location search failed: {exc}")
    geo_results = st.session_state.get("geo_results", [])
    if geo_results:
        geo_labels = [f"{item.get('name', 'Unknown')}, {item.get('district', item.get('state', 'Tamil Nadu'))} ({item.get('lat', 0):.4f}, {item.get('lon', 0):.4f})" for item in geo_results]
        geo_choice = st.selectbox(tr("resolved_locations"), geo_labels)
        resolved = geo_results[geo_labels.index(geo_choice)]
        selected_location = {"name": resolved.get("name", search_query), "district": resolved.get("district", resolved.get("state", "Tamil Nadu")), "lat": resolved["lat"], "lon": resolved["lon"], "kind": "Geocoded location"}
    else:
        selected_location = location_record(selected_name)

with st.spinner("Loading current weather and forecast..."):
    bundle = cached_bundle(selected_location["name"], float(selected_location["lat"]), float(selected_location["lon"]), selected_location.get("district", "Tamil Nadu"), selected_location.get("kind", "Location"), api_key)
current = bundle["current"]
daily = bundle["daily"].copy()
pollution = cached_air_quality(selected_location["name"], float(selected_location["lat"]), float(selected_location["lon"]), api_key)
pollutants = pollution_row(pollution)
pollution_score = compute_psi(pollutants)
if pd.isna(pollution_score):
    pollution_score = None
pollution_forecast = cached_air_quality_forecast(selected_location["name"], float(selected_location["lat"]), float(selected_location["lon"]), api_key)

if bundle.get("error"):
    st.info(f"Live data unavailable for this view. Showing labelled fallback estimates. Details: {bundle['error']}")

st.markdown(f"<div class='location-strip'><strong>{current['location']}</strong><span>{current['district']} · {selected_location.get('kind', 'Location')}</span><span>{current['lat']:.4f}, {current['lon']:.4f}</span></div>", unsafe_allow_html=True)

st.markdown(f"<div class='section-kicker'>{tr('live_conditions')}</div>", unsafe_allow_html=True)
st.subheader(tr("current"))
metric_values = [
    (tr("temperature"), fmt(current["temperature"], " °C")),
    (tr("condition"), current["condition"]),
    (tr("humidity"), fmt(current["humidity"], " %", 0)),
    (tr("wind"), fmt(current["wind_speed"], " m/s")),
    (tr("pollution_estimate"), f"{pollution_score * 100:.0f}%" if pollution_score is not None else tr("unavailable")),
]
cols = st.columns(5)
for col, (label, value) in zip(cols, metric_values):
    with col:
        metric_card(label, value)

st.caption(f"{tr('source')}: {bundle['source']}")
st.markdown('Weather and modelled air-quality data by [Open-Meteo](https://open-meteo.com/), based on data from national weather services. Air-quality estimates are model output, not monitoring-station measurements.')


def forecast_chart_data(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["label"] = pd.to_datetime(frame["date"]).dt.strftime("%a %d %b")
    return frame


tabs = st.tabs([
    tr("overview"),
    tr("forecast"),
    tr("compare"),
    tr("map"),
    tr("agriculture"),
    tr("pollution"),
    tr("research"),
    tr("evaluation"),
    tr("analytics"),
])

with tabs[0]:
    st.subheader(tr("weather_alerts"))
    condition = current["condition"].lower()
    if bundle["source"] in {"Open-Meteo Forecast API", "OpenWeather API (fallback)"}:
        if any(word in condition for word in ("rain", "thunderstorm", "snow", "drizzle")):
            st.warning(f"API-reported condition: {current['condition']}.")
        elif any(word in condition for word in ("storm", "squall")):
            st.warning(f"API-reported condition: {current['condition']}.")
        else:
            st.success(f"API-reported condition: {current['condition']}.")
    else:
        st.info("No live API alert is displayed because this view is using fallback estimates.")
    st.subheader(tr("location_context"))
    st.write(f"{current['location']} · {selected_location.get('kind', 'location')} · {current['district']}")

with tabs[1]:
    st.subheader(tr("forecast_title"))
    forecast = forecast_chart_data(daily)
    if forecast.empty:
        st.warning("No forecast rows were returned by the API.")
    else:
        st.dataframe(forecast[["label", "temp_min", "temp_max", "rain_probability", "precipitation", "humidity", "wind_speed", "condition"]].rename(columns={"label": "Day", "temp_min": "Min °C", "temp_max": "Max °C", "rain_probability": "Rain probability %", "precipitation": "Precipitation mm", "humidity": "Humidity %", "wind_speed": "Wind m/s", "condition": "Condition"}), hide_index=True, width="stretch")
        temp_fig = go.Figure()
        temp_fig.add_trace(go.Scatter(x=forecast["label"], y=forecast["temp_min"], mode="lines+markers", name="Minimum temperature"))
        temp_fig.add_trace(go.Scatter(x=forecast["label"], y=forecast["temp_max"], mode="lines+markers", name="Maximum temperature"))
        temp_fig.update_layout(title="Temperature trend", yaxis_title="°C", xaxis_title="Forecast day")
        st.plotly_chart(clean_chart(temp_fig), width="stretch")
        chart_cols = st.columns(3)
        with chart_cols[0]:
            st.plotly_chart(clean_chart(px.bar(forecast, x="label", y="precipitation", title="Expected precipitation", labels={"precipitation": "mm", "label": "Day"}), 250), width="stretch")
        with chart_cols[1]:
            st.plotly_chart(clean_chart(px.line(forecast, x="label", y="humidity", title="Humidity trend", labels={"humidity": "%", "label": "Day"}), 250), width="stretch")
        with chart_cols[2]:
            st.plotly_chart(clean_chart(px.line(forecast, x="label", y="wind_speed", title="Wind-speed trend", labels={"wind_speed": "m/s", "label": "Day"}), 250), width="stretch")

with tabs[2]:
    st.subheader(tr("comparison_title"))
    comparison_names = st.multiselect(tr("comparison_select"), list(TAMIL_NADU_LOCATIONS), default=["Chennai", "Coimbatore", "Madurai", "Vellore"], max_selections=5)
    if len(comparison_names) < 2:
        st.info("Select at least two locations to compare.")
    else:
        comparison_rows = []
        comparison_bundles = {}
        with st.spinner("Loading comparison locations..."):
            for name in comparison_names:
                item = location_record(name)
                comparison_bundles[name] = cached_bundle(name, item["lat"], item["lon"], item["district"], item["kind"], api_key)
                weather = comparison_bundles[name]["current"]
                days = comparison_bundles[name]["daily"]
                comparison_rows.append({"Location": name, "Temperature °C": weather["temperature"], "Feels-like °C": weather["feels_like"], "Humidity %": weather["humidity"], "Wind m/s": weather["wind_speed"], "Pressure hPa": weather["pressure"], "Rain probability %": days["rain_probability"].max() if not days.empty else None, "Precipitation mm": days["precipitation"].sum() if not days.empty else None})
        comparison_df = pd.DataFrame(comparison_rows)
        st.dataframe(comparison_df.round(1), hide_index=True, width="stretch")
        metric = st.selectbox("Comparison metric", [column for column in comparison_df.columns if column != "Location"])
        st.plotly_chart(clean_chart(px.bar(comparison_df, x="Location", y=metric, color="Location", title=f"{metric} by location")), width="stretch")

with tabs[3]:
    st.subheader(tr("map_title"))
    map_names = list(dict.fromkeys(comparison_names if len(comparison_names) >= 2 else [selected_location["name"]]))
    map_rows = []
    for name in map_names:
        item = location_record(name) if name in TAMIL_NADU_LOCATIONS else selected_location
        weather_bundle = comparison_bundles.get(name) if "comparison_bundles" in locals() else None
        if weather_bundle is None:
            weather_bundle = cached_bundle(item["name"], item["lat"], item["lon"], item.get("district", "Tamil Nadu"), item.get("kind", "Location"), api_key)
        map_weather = weather_bundle["current"]
        map_rows.append({"Location": name, "Latitude": item["lat"], "Longitude": item["lon"], "Temperature °C": map_weather["temperature"], "Condition": map_weather["condition"], "Humidity %": map_weather["humidity"]})
    map_df = pd.DataFrame(map_rows)
    map_fig = px.scatter_map(map_df, lat="Latitude", lon="Longitude", hover_name="Location", hover_data=["Temperature °C", "Condition", "Humidity %"], color="Temperature °C", color_continuous_scale="YlOrRd", zoom=5.2, center={"lat": 10.8, "lon": 78.5}, map_style="carto-positron", title="Selected Tamil Nadu locations")
    map_fig.update_layout(height=560, margin={"r": 0, "t": 45, "l": 0, "b": 0})
    st.plotly_chart(map_fig, width="stretch")

with tabs[4]:
    st.subheader(tr("agriculture_title"))
    st.caption(tr("agriculture_note"))
    if daily.empty:
        st.info("Agriculture indicators need forecast rows.")
    else:
        rain_days = int((daily["rain_probability"] >= 40).sum())
        dry_days = int((daily["rain_probability"] < 20).sum())
        agriculture_cols = st.columns(4)
        for col, label, value in zip(agriculture_cols, ["Forecast rain-likely days", "Forecast dry days", "Mean temperature", "Total forecast rain"], [str(rain_days), str(dry_days), fmt(daily["temp_max"].mean(), " °C"), fmt(daily["precipitation"].sum(), " mm")]):
            with col:
                metric_card(label, value)
        st.write("Dry days use forecast rain probability below 20%; this is not a historical drought measure.")

with tabs[5]:
    st.subheader(tr("pollution_title"))
    st.caption("PSI is this dashboard's custom weighted estimate, not official AQI.")
    st.caption(
        f"{tr('pollution_source_notice')} "
        f"{tr('source')}: {pollution.get('source', tr('unavailable'))}."
    )
    pollutant_quality = pollutant_availability_report(pollution.get("pollutants", {}))
    st.subheader("Six-pollutant API coverage")
    st.dataframe(pollutant_quality, hide_index=True, width="stretch")
    st.caption("Unavailable pollutant values remain missing; they are not converted to zero. PSI uses available valid measurements and renormalizes their weights. API-derived concentrations are not local station measurements.")
    if pollution_score is None:
        st.warning(f"Pollution data unavailable for this location. {pollution.get('error', '')}")
    else:
        nearby_reference = [name for name in ("Chennai", "Coimbatore", "Madurai", "Vellore", "Tiruchirappalli") if name != selected_location["name"]]
        source_name, source_confidence, source_explanation = pollution_source_estimate(pollutants, current, nearby_reference)
        event_name, event_confidence, event_explanation = pollution_event_classification(pollutants, current)
        pollution_cols = st.columns(4)
        for col, label, value in zip(pollution_cols, ["Estimated PSI", "Category", "Likely pattern", "Event classification"], [f"{pollution_score * 100:.1f}%", psi_category(pollution_score), source_name, event_name]):
            with col:
                metric_card(label, value)
        st.write(f"**{tr('source_signal')}:** {source_explanation} Confidence: {source_confidence}%.")
        st.write(f"**{tr('event_signal')}:** {event_explanation} Confidence: {event_confidence}%.")
        st.dataframe(pd.DataFrame({tr("pollutant"): list(pollutants.index), tr("measured_concentration"): pollutants.round(2).values}), hide_index=True, width="stretch")

        st.subheader(tr("health_heading"))
        st.caption(tr("age_label"))
        age_group = st.selectbox(
            tr("select_age"),
            list(AGE_GROUPS),
            format_func=lambda value: age_group_label(value, language),
            key="health_age_group",
        )
        forecast_alert_score = conservative_alert_score(
            pollution_score,
            pollution_forecast.get("forecast"),
        )
        alert = build_health_alert(
            forecast_alert_score,
            age_group,
            language,
        )
        alert_content = f"**{alert['title']}**\n\n{alert['body']}"
        if alert.get("symptoms"):
            alert_content += f"\n\n{alert['symptoms']}"
        if alert["level"] in {"high", "very_high"}:
            st.error(alert_content)
        elif alert["level"] == "watch":
            st.warning(alert_content)
        elif alert["level"] == "low":
            st.success(alert_content)
        else:
            st.info(alert_content)
        if alert["score"] is not None:
            st.caption(
                f"{tr('score')}: {alert['score'] * 100:.0f}/100 · "
                f"{tr('action_level')}: {alert['action_level']} · "
                f"{alert['basis']}"
            )
        st.caption(alert["disclaimer"])

        st.subheader(tr("what_if"))
        st.caption(tr("scenario_note"))
        simulation_cols = st.columns(2)
        with simulation_cols[0]:
            traffic_change = st.slider("Traffic change", -50, 50, -20, 5, format="%d%%") / 100
        with simulation_cols[1]:
            wind_change = st.slider("Wind-speed change", -50, 100, 20, 10, format="%d%%") / 100
        projected_score = simulated_psi(pollutants, traffic_change, wind_change)
        result_cols = st.columns(3)
        with result_cols[0]:
            metric_card(tr("current_estimate"), f"{pollution_score * 100:.1f}%")
        with result_cols[1]:
            metric_card(tr("scenario_aqi"), f"{projected_score * 100:.1f}%")
        with result_cols[2]:
            metric_card(tr("estimate_change"), f"{(projected_score - pollution_score) * 100:+.1f} points")
        scenario_df = pd.DataFrame({"Scenario": ["Current estimate", "What-if scenario"], "PSI": [pollution_score * 100, projected_score * 100]})
        st.plotly_chart(clean_chart(px.bar(scenario_df, x="Scenario", y="PSI", color="Scenario", title="Estimated versus scenario PSI", range_y=[0, 100])), width="stretch")

with tabs[6]:
    st.subheader(tr("research_title"))
    st.caption(f"Pollutant forecast source: {pollution_forecast.get('source', 'Unavailable')}. Open-Meteo and OpenWeather values are provider/API estimates, not station measurements; synthetic demonstration data is shown only when explicitly identified as synthetic.")
    air_frame = pollution_forecast.get("forecast", pd.DataFrame()).copy()
    if air_frame.empty:
        st.warning(f"Air-quality forecast unavailable. {pollution_forecast.get('error', '')}")
    else:
        pollutant_columns = POLLUTANT_COLUMNS
        st.subheader("Forecast pollutant data coverage")
        st.dataframe(pollutant_availability_report(air_frame, pollutant_columns), hide_index=True, width="stretch")
        st.caption("Coverage counts describe the returned forecast rows. Missing API pollutant values are excluded from PSI and anomaly scoring.")
        weather_features = bundle["hourly"].reindex(
            columns=["timestamp", "temperature", "humidity", "precipitation", "wind_speed"]
        ).copy()
        air_frame["timestamp"] = normalize_tamil_nadu_timestamps(air_frame["timestamp"])
        weather_features["timestamp"] = normalize_tamil_nadu_timestamps(weather_features["timestamp"])
        weather_features = weather_features.drop_duplicates("timestamp")
        air_frame = air_frame.merge(
            weather_features,
            on="timestamp",
            how="left",
            validate="one_to_one",
        )
        air_frame["psi"] = air_frame.apply(compute_psi, axis=1)
        air_frame = detect_anomalies(air_frame, pollutant_cols=pollutant_columns, contamination=0.08)
        air_frame["category"] = air_frame["psi"].apply(psi_category)
        research_cols = st.columns(4)
        peak_psi = air_frame["psi"].max()
        peak_psi_label = f"{peak_psi * 100:.1f}%" if pd.notna(peak_psi) else "Unavailable"
        for col, label, value in zip(research_cols, ["Forecast observations", "Anomalies", "Peak custom PSI", "Pollutants tracked"], [str(len(air_frame)), str(int(air_frame["is_anomaly"].sum())), peak_psi_label, "6"]):
            with col:
                metric_card(label, value)

        st.subheader("Multi-pollutant temporal view")
        selected_pollutants = st.multiselect("Pollutants", pollutant_columns, default=["pm2_5", "pm10", "no2"])
        if selected_pollutants:
            long_air = air_frame.melt(id_vars="timestamp", value_vars=selected_pollutants, var_name="Pollutant", value_name="Concentration")
            st.plotly_chart(clean_chart(px.line(long_air, x="timestamp", y="Concentration", color="Pollutant", title="Pollutant concentration over time")), width="stretch")
        st.subheader("Forecast, anomaly and PSI analysis")
        analysis_cols = st.columns(2)
        with analysis_cols[0]:
            st.plotly_chart(clean_chart(px.line(air_frame, x="timestamp", y="psi", color="category", title="Custom PSI estimate forecast (not official AQI)", labels={"psi": "Custom PSI (0–1)"})), width="stretch")
        with analysis_cols[1]:
            anomaly_heatmap = air_frame.set_index("timestamp")[pollutant_columns].T
            st.plotly_chart(clean_chart(px.imshow(anomaly_heatmap, aspect="auto", color_continuous_scale="YlOrRd", title="Pollutant anomaly heatmap", labels={"x": "Forecast time", "y": "Pollutant", "color": "Concentration"}), 330), width="stretch")
        try:
            model_forecast = forecast_pollutant(air_frame[["timestamp", "pm2_5"]], pollutant="pm2_5", periods=12)
            st.plotly_chart(clean_chart(px.line(model_forecast, x="ds", y="yhat", title="Model-assisted PM2.5 forecast", labels={"ds": "Time", "yhat": "PM2.5"})), width="stretch")
        except Exception as exc:
            st.info(f"Model-assisted forecast unavailable: {exc}")
        anomaly_rows = air_frame[air_frame["is_anomaly"]]
        if anomaly_rows.empty:
            st.info("No forecast anomalies were detected by Isolation Forest.")
        else:
            st.dataframe(anomaly_rows[["timestamp", *pollutant_columns, "psi", "category", "anomaly_score"]].round(2), hide_index=True, width="stretch")

        st.subheader("Explainable AI")
        st.caption("SHAP explains a Random Forest surrogate for the custom PSI score, not the Isolation Forest anomaly detector. If SHAP is unavailable, the chart shows standardized pollutant deviations from the observed median; missing measurements are excluded.")
        explain_index = int(air_frame.index[-1])
        if not anomaly_rows.empty:
            explain_index = int(anomaly_rows.index[-1])
        summary_fig, contribution_fig, explanation = explain_anomaly(air_frame, pollutant_cols=pollutant_columns, anomaly_index=explain_index)
        st.write(explanation)
        explain_cols = st.columns(2)
        with explain_cols[0]:
            st.pyplot(summary_fig)
        with explain_cols[1]:
            st.pyplot(contribution_fig)
        st.subheader("Weather and pollutant contributions to PM2.5")
        st.caption("SHAP values explain a local random-forest surrogate fitted to aligned provider forecast rows. They describe associations in this short forecast window, not the API provider's internal model or causal weather effects.")
        driver_explanation = explain_forecast_drivers(air_frame, weather_features)
        if driver_explanation["status"] == "ok":
            st.pyplot(driver_explanation["figure"])
            st.caption(
                f"Surrogate rows: {driver_explanation['aligned_rows']}; "
                f"forecast time: {driver_explanation['timestamp']}; "
                f"surrogate PM2.5 prediction: {driver_explanation['predicted']:.2f}; "
                f"API forecast value: {driver_explanation['forecast_value']:.2f}."
            )
        else:
            st.info(f"Weather-feature explanation unavailable: {driver_explanation['reason']}")

        st.subheader("Pollutant movement context")
        spatial_rows = []
        spatial_names = list(dict.fromkeys([selected_location["name"], "Chennai", "Coimbatore", "Madurai", "Vellore", "Tiruchirappalli"]))
        for name in spatial_names:
            location = location_record(name) if name in TAMIL_NADU_LOCATIONS else selected_location
            snapshot = pollution if name == selected_location["name"] else cached_air_quality(name, location["lat"], location["lon"], api_key)
            values = pollution_row(snapshot)
            score = compute_psi(values)
            if pd.isna(score):
                score = None
            spatial_rows.append({"Location": name, "Latitude": location["lat"], "Longitude": location["lon"], "PSI": score, "PM2.5": values.get("pm2_5"), "PM10": values.get("pm10"), "NO2": values.get("no2")})
        spatial_df = pd.DataFrame(spatial_rows).dropna(subset=["PSI"])
        if not spatial_df.empty:
            spatial_fig = px.scatter_map(spatial_df, lat="Latitude", lon="Longitude", color="PSI", size="PM2.5", hover_name="Location", hover_data=["PSI", "PM2.5", "PM10", "NO2"], color_continuous_scale="YlOrRd", range_color=[0, 1], zoom=5.2, center={"lat": 10.8, "lon": 78.5}, map_style="carto-positron", title="Current custom PSI across selected Tamil Nadu locations (not official AQI)")
            spatial_fig.update_layout(height=500, margin={"r": 0, "t": 45, "l": 0, "b": 0})
            st.plotly_chart(spatial_fig, width="stretch")
            target_lat = st.number_input("Target latitude for hyperlocal estimate", value=float(selected_location["lat"]), format="%.4f")
            target_lon = st.number_input("Target longitude for hyperlocal estimate", value=float(selected_location["lon"]), format="%.4f")
            estimated_psi = hyperlocal_idw_psi(spatial_df, target_lat, target_lon)
            if estimated_psi is not None:
                st.info(f"Hyperlocal inverse-distance estimate: custom PSI {estimated_psi * 100:.1f}% (not official AQI). This is derived from nearby selected locations, not a direct sensor reading.")
        st.subheader("Animated pollution estimates across locations")
        animation_candidates = list(dict.fromkeys([
            selected_location["name"],
            "Chennai",
            "Coimbatore",
            "Madurai",
            "Vellore",
            "Tiruchirappalli",
        ]))
        animation_locations = st.multiselect(
            "Locations to animate",
            animation_candidates,
            default=animation_candidates[:5],
            key="pollution_animation_locations",
        )
        animation_pollutant = st.selectbox(
            "Animated pollutant",
            pollutant_columns,
            format_func=lambda value: value.upper().replace("_", "."),
            key="pollution_animation_pollutant",
        )
        animation_forecasts: dict[str, tuple[float, float, pd.DataFrame]] = {}
        with st.spinner("Loading multi-location air-quality forecasts..."):
            for name in animation_locations:
                location = (
                    selected_location
                    if name == selected_location["name"]
                    else location_record(name)
                )
                response = cached_air_quality_forecast(
                    name,
                    float(location["lat"]),
                    float(location["lon"]),
                    api_key,
                )
                if not response["forecast"].empty:
                    animation_forecasts[name] = (
                        float(location["lat"]),
                        float(location["lon"]),
                        response["forecast"],
                    )
        animation_data = build_pollution_animation_data(
            animation_forecasts,
            animation_pollutant,
        )
        if animation_data.empty:
            st.info("A time animation needs forecasts for at least two selected locations with shared timestamps and available pollutant values.")
        else:
            animation_fig = px.scatter_map(
                animation_data,
                lat="Latitude",
                lon="Longitude",
                animation_frame="Time",
                animation_group="Location",
                color=animation_pollutant,
                hover_name="Location",
                hover_data={"Time": True, animation_pollutant: ":.2f"},
                color_continuous_scale="YlOrRd",
                map_style="carto-positron",
                zoom=5.2,
                center={"lat": 10.8, "lon": 78.5},
                title=f"{animation_pollutant.upper().replace('_', '.')} forecast by location and time",
            )
            animation_fig.update_layout(
                height=560,
                margin={"r": 0, "t": 45, "l": 0, "b": 0},
            )
            st.plotly_chart(animation_fig, width="stretch")
            st.caption("Animated markers show provider-modelled concentration estimates at preset city/town coordinates, not monitoring stations. No flow vectors are shown because this feed does not provide validated station-to-station pollutant transport observations.")

        st.subheader("CPCB station anomaly map")
        cpcb_snapshot = cached_cpcb_realtime()
        station_data = cpcb_snapshot["data"].copy()
        if station_data.empty:
            st.info(
                "Station-level anomaly mapping is unavailable: no real-time CPCB "
                f"station rows were returned ({cpcb_snapshot.get('source', 'Unavailable')}). "
                f"{cpcb_snapshot.get('error', '')}"
            )
        else:
            complete_station_rows = station_data.dropna(
                subset=["lat", "lon", *pollutant_columns]
            ).copy()
            station_count = complete_station_rows[["lat", "lon"]].drop_duplicates().shape[0]
            if len(complete_station_rows) < 10 or station_count < 5:
                st.info(
                    "Not enough fully reported, geolocated CPCB stations to support "
                    f"the anomaly map (available: {len(complete_station_rows)} rows "
                    f"at {station_count} coordinates; need at least 10 rows at 5 stations). "
                    "City-center estimates are not substituted for station coordinates."
                )
            else:
                station_scored = detect_anomalies(
                    complete_station_rows,
                    pollutant_cols=pollutant_columns,
                    contamination=0.05,
                )
                station_anomalies = station_scored[station_scored["is_anomaly"]].copy()
                if station_anomalies.empty:
                    st.info("No CPCB station readings were flagged as outliers relative to the current geolocated station sample.")
                else:
                    station_anomalies["Station"] = (
                        station_anomalies["station"].fillna(station_anomalies["city"])
                    )
                    station_anomalies["PM2.5"] = station_anomalies["pm2_5"]
                    station_fig = px.scatter_map(
                        station_anomalies,
                        lat="lat",
                        lon="lon",
                        color="anomaly_score",
                        size="anomaly_score",
                        hover_name="Station",
                        hover_data=["timestamp", "city", "PM2.5", "anomaly_score"],
                        color_continuous_scale="YlOrRd",
                        map_style="carto-positron",
                        zoom=5.2,
                        center={"lat": 10.8, "lon": 78.5},
                        title="CPCB observed-station outliers",
                        labels={"anomaly_score": "Relative Isolation Forest score"},
                    )
                    station_fig.update_layout(
                        height=500,
                        margin={"r": 0, "t": 45, "l": 0, "b": 0},
                    )
                    st.plotly_chart(station_fig, width="stretch")
                    st.caption("Only source-provided station coordinates and real CPCB readings are plotted. The score indicates relative multivariate outlierness in this sample; it is not a regulatory severity or health-risk category.")

        st.caption("The selected location is the current spatial anchor. Compare Locations and Tamil Nadu Map provide a separate model-estimate spatial view; animated flow vectors are omitted because this project has no validated station-to-station transport observations.")
        st.dataframe(air_frame[["timestamp", "aqi", "psi", "category"]].tail(12).round(2), hide_index=True, width="stretch")

with tabs[7]:
    st.subheader(tr("evaluation"))
    st.caption("Chronological holdout metrics for forecasting and controlled synthetic-label metrics for anomaly detection.")
    evaluation_districts = sorted({item["district"] for item in TAMIL_NADU_LOCATIONS.values()})
    evaluation_district = st.selectbox("Evaluation district", evaluation_districts, key="evaluation_district")
    evaluation_city = evaluation_location_for_district(evaluation_district)
    st.caption(f"Representative evaluation location: {evaluation_city}")
    try:
        evaluation_details = cached_evaluation(evaluation_city)
        forecast_details = evaluation_details["forecast"]
        evaluation_tabs = st.tabs(["Forecast Comparison", "Significance Testing", "Anomaly Ablation"])
        with evaluation_tabs[0]:
            st.dataframe(forecast_details["metrics"].round(4), hide_index=True, width="stretch")
            selected_eval_pollutant = st.selectbox("Pollutant comparison plot", list(forecast_details["comparisons"]), key="evaluation_plot_pollutant")
            forecast_comparison = forecast_details["comparisons"][selected_eval_pollutant]
            forecast_fig = go.Figure()
            for fold_index, (_, fold) in enumerate(forecast_comparison.groupby("cutoff", sort=True)):
                fold = fold.sort_values("ds")
                forecast_fig.add_trace(go.Scatter(
                    x=fold["ds"],
                    y=fold["actual"],
                    name="Actual CV observations",
                    mode="lines+markers",
                    showlegend=fold_index == 0,
                ))
                for model_name, dash in (("Prophet", "solid"), ("Naive", "dash"), ("ARIMA", "dot")):
                    forecast_fig.add_trace(go.Scatter(
                        x=fold["ds"],
                        y=fold[model_name],
                        name=model_name,
                        mode="lines",
                        line={"dash": dash},
                        showlegend=fold_index == 0,
                    ))
            st.plotly_chart(clean_chart(forecast_fig, 360), width="stretch")
            st.caption(
                f"All compared models use the same {forecast_comparison['ds'].nunique()} "
                f"held-out timestamps across {forecast_comparison['cutoff'].nunique()} "
                "rolling-origin folds; 24-hour test windows are plotted separately."
            )
            if forecast_details.get("prophet_fallbacks", 0):
                st.warning(
                    f"{forecast_details['prophet_fallbacks']} Prophet pollutant-fold(s) "
                    "used a last-value fallback. Those rows are identified in the "
                    "Fallback folds column and should not be interpreted as Prophet results."
                )
        with evaluation_tabs[1]:
            st.dataframe(forecast_details["significance"].round(6), hide_index=True, width="stretch")
            st.caption("Paired t-test compares absolute Prophet and naive errors at matching rolling-origin points. A p-value below 0.05 is evidence of a difference, not proof of general superiority.")
        with evaluation_tabs[2]:
            st.dataframe(evaluation_details["ablation"].round(4), hide_index=True, width="stretch")
            ablation_plot = px.line(evaluation_details["ablation"], x="contamination", y=["precision", "recall", "f1"], color="n_estimators", markers=True, title="Isolation Forest sensitivity")
            st.plotly_chart(clean_chart(ablation_plot, 360), width="stretch")
        st.subheader("Synthetic versus CPCB validation")
        st.dataframe(evaluation_details["comparison"].round(4), hide_index=True, width="stretch")
        real_anomaly = evaluation_details.get("real_anomaly", {})
        st.subheader("Real-observation anomaly holdout")
        if real_anomaly.get("status") == "ok":
            st.write(
                f"Label source: {real_anomaly['label_source']}; "
                f"training rows: {real_anomaly['training_rows']}; "
                f"chronological test rows: {real_anomaly['test_rows']} "
                f"({real_anomaly['test_fraction']:.0%})."
            )
            st.write(
                f"Precision {real_anomaly['precision']:.3f} · "
                f"Recall {real_anomaly['recall']:.3f} · "
                f"F1 {real_anomaly['f1']:.3f}"
            )
            st.caption("The detector is fitted only on earlier real observations. CPCB AQI exceedance is a proxy label, not verified event ground truth.")
        else:
            st.info(
                "Real anomaly metrics unavailable: "
                f"{real_anomaly.get('reason', 'No eligible labeled CPCB observations were loaded.')}"
            )
        real_correlations = evaluation_details.get("correlations", pd.DataFrame())
        if not real_correlations.empty:
            st.subheader("Pollutant and mobility-time correlations")
            st.dataframe(real_correlations.round(4), hide_index=True, width="stretch")
            correlation_matrix = real_correlations.pivot(index="pollutant", columns="proxy", values="correlation")
            correlation_fig = px.imshow(correlation_matrix, zmin=-1, zmax=1, color_continuous_scale="RdYlBu_r", title="Correlation with transparent traffic-time proxies")
            st.plotly_chart(clean_chart(correlation_fig, 360), width="stretch")
        st.info(tr("evaluation_note"))
    except Exception as exc:
        st.error(f"Evaluation could not run: {exc}")

with tabs[8]:
    st.subheader(tr("analytics_title"))
    st.info("Historical weather data is not available, so forecast values are not shown as climate history.")
    analytics = pd.DataFrame({"Metric": ["Average forecast temperature", "Forecast maximum temperature", "Forecast minimum temperature", "Average humidity", "Average wind speed"], "Value": [fmt(daily[["temp_min", "temp_max"]].mean().mean(), " °C"), fmt(daily["temp_max"].max(), " °C"), fmt(daily["temp_min"].min(), " °C"), fmt(daily["humidity"].mean(), " %"), fmt(daily["wind_speed"].mean(), " m/s")]})
    st.dataframe(analytics, hide_index=True, width="stretch")
    st.write("Seasonal comparisons require a verified historical Tamil Nadu dataset.")

st.divider()
st.caption(f"Real Time Multimodal Urban Air Quality Visualization and Anomaly Prediction | Data source: {bundle['source']} | {date.today().isoformat()}")
