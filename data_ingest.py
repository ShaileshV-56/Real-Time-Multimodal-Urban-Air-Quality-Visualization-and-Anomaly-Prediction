from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import requests

OPENWEATHER_BASE_URL = "https://api.openweathermap.org/data/2.5"
GEOCODING_URL = "https://api.openweathermap.org/geo/1.0/direct"
AIR_POLLUTION_URL = f"{OPENWEATHER_BASE_URL}/air_pollution"
OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_AIR_QUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
OPEN_METEO_GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
DATA_GOV_RESOURCE_ID = "3b01bcb8-0b14-4abf-b6f2-c1bfd384ba69"
DATA_GOV_RESOURCE_URL = f"https://api.data.gov.in/resource/{DATA_GOV_RESOURCE_ID}"

TAMIL_NADU_LOCATIONS: Dict[str, Dict[str, Any]] = {
    "Chennai": {"district": "Chennai", "lat": 13.0827, "lon": 80.2707, "kind": "City"},
    "Tambaram": {"district": "Chennai", "lat": 12.9249, "lon": 80.1000, "kind": "City"},
    "Coimbatore": {"district": "Coimbatore", "lat": 11.0168, "lon": 76.9558, "kind": "City"},
    "Madurai": {"district": "Madurai", "lat": 9.9252, "lon": 78.1198, "kind": "City"},
    "Tiruchirappalli": {"district": "Tiruchirappalli", "lat": 10.7905, "lon": 78.7047, "kind": "City"},
    "Srirangam": {"district": "Tiruchirappalli", "lat": 10.8590, "lon": 78.6920, "kind": "Town"},
    "Salem": {"district": "Salem", "lat": 11.6643, "lon": 78.1460, "kind": "City"},
    "Tirunelveli": {"district": "Tirunelveli", "lat": 8.7139, "lon": 77.7567, "kind": "City"},
    "Palayamkottai": {"district": "Tirunelveli", "lat": 8.7130, "lon": 77.7560, "kind": "Town"},
    "Erode": {"district": "Erode", "lat": 11.3410, "lon": 77.7172, "kind": "City"},
    "Vellore": {"district": "Vellore", "lat": 12.9165, "lon": 79.1325, "kind": "City"},
    "Thoothukudi": {"district": "Thoothukudi", "lat": 8.7642, "lon": 78.1348, "kind": "City"},
    "Kovilpatti": {"district": "Thoothukudi", "lat": 9.1720, "lon": 77.8690, "kind": "Town"},
    "Thanjavur": {"district": "Thanjavur", "lat": 10.7867, "lon": 79.1378, "kind": "City"},
    "Kumbakonam": {"district": "Thanjavur", "lat": 10.9602, "lon": 79.3845, "kind": "Town"},
    "Dindigul": {"district": "Dindigul", "lat": 10.3673, "lon": 77.9803, "kind": "City"},
    "Hosur": {"district": "Krishnagiri", "lat": 12.7409, "lon": 77.8253, "kind": "Town"},
    "Nagercoil": {"district": "Kanyakumari", "lat": 8.1833, "lon": 77.4119, "kind": "City"},
    "Kanchipuram": {"district": "Kanchipuram", "lat": 12.8342, "lon": 79.7036, "kind": "Town"},
    "Tiruppur": {"district": "Tiruppur", "lat": 11.1085, "lon": 77.3411, "kind": "City"},
    "Cuddalore": {"district": "Cuddalore", "lat": 11.7480, "lon": 79.7714, "kind": "City"},
    "Chidambaram": {"district": "Cuddalore", "lat": 11.3990, "lon": 79.6910, "kind": "Town"},
    "Villupuram": {"district": "Villupuram", "lat": 11.9401, "lon": 79.4861, "kind": "Town"},
    "Tindivanam": {"district": "Villupuram", "lat": 12.2340, "lon": 79.6550, "kind": "Town"},
    "Karur": {"district": "Karur", "lat": 10.9601, "lon": 78.0766, "kind": "Town"},
    "Kulithalai": {"district": "Karur", "lat": 10.9370, "lon": 78.4130, "kind": "Town"},
    "Namakkal": {"district": "Namakkal", "lat": 11.2194, "lon": 78.1677, "kind": "Town"},
    "Tiruchengode": {"district": "Namakkal", "lat": 11.3800, "lon": 77.8940, "kind": "Town"},
    "Sivakasi": {"district": "Virudhunagar", "lat": 9.4490, "lon": 77.7974, "kind": "Town"},
    "Ramanathapuram": {"district": "Ramanathapuram", "lat": 9.3639, "lon": 78.8395, "kind": "Town"},
    "Pudukkottai": {"district": "Pudukkottai", "lat": 10.3797, "lon": 78.8208, "kind": "Town"},
    "Dharmapuri": {"district": "Dharmapuri", "lat": 12.1211, "lon": 78.1582, "kind": "Town"},
    "Krishnagiri": {"district": "Krishnagiri", "lat": 12.5186, "lon": 78.2137, "kind": "Town"},
    "Virudhunagar": {"district": "Virudhunagar", "lat": 9.5851, "lon": 77.9624, "kind": "Town"},
    "Nagapattinam": {"district": "Nagapattinam", "lat": 10.7672, "lon": 79.8449, "kind": "Town"},
    "Vedaranyam": {"district": "Nagapattinam", "lat": 10.3720, "lon": 79.8500, "kind": "Town"},
    "Mayiladuthurai": {"district": "Mayiladuthurai", "lat": 11.1035, "lon": 79.6520, "kind": "Town"},
    "Sirkazhi": {"district": "Mayiladuthurai", "lat": 11.2373, "lon": 79.7350, "kind": "Town"},
    "Tenkasi": {"district": "Tenkasi", "lat": 8.9592, "lon": 77.3152, "kind": "Town"},
    "Sankarankovil": {"district": "Tenkasi", "lat": 9.1710, "lon": 77.5430, "kind": "Town"},
    "Ariyalur": {"district": "Ariyalur", "lat": 11.1401, "lon": 79.0786, "kind": "Town"},
    "Jayankondam": {"district": "Ariyalur", "lat": 11.2120, "lon": 79.3640, "kind": "Town"},
    "Perambalur": {"district": "Perambalur", "lat": 11.2320, "lon": 78.8801, "kind": "Town"},
    "Kunnam": {"district": "Perambalur", "lat": 11.2520, "lon": 78.8700, "kind": "Town"},
    "Ranipet": {"district": "Ranipet", "lat": 12.9249, "lon": 79.3333, "kind": "Town"},
    "Tirupattur": {"district": "Tirupattur", "lat": 12.4966, "lon": 78.5674, "kind": "Town"},
    "Kallakurichi": {"district": "Kallakurichi", "lat": 11.7404, "lon": 78.9597, "kind": "Town"},
    "Chinnasalem": {"district": "Kallakurichi", "lat": 11.6330, "lon": 78.8740, "kind": "Town"},
    "Chengalpattu": {"district": "Chengalpattu", "lat": 12.6819, "lon": 79.9888, "kind": "Town"},
    "Madurantakam": {"district": "Chengalpattu", "lat": 12.5110, "lon": 79.8840, "kind": "Town"},
    "Pollachi": {"district": "Coimbatore", "lat": 10.6627, "lon": 77.0060, "kind": "Town"},
    "Katpadi": {"district": "Vellore", "lat": 12.9692, "lon": 79.1450, "kind": "Village / suburb"},
    "Gudiyatham": {"district": "Vellore", "lat": 12.9460, "lon": 78.8730, "kind": "Town"},
    "Pernambut": {"district": "Vellore", "lat": 12.9350, "lon": 78.7220, "kind": "Town"},
    "Arcot": {"district": "Ranipet", "lat": 12.9050, "lon": 79.3190, "kind": "Town"},
    "Mettur": {"district": "Salem", "lat": 11.7863, "lon": 77.8000, "kind": "Town"},
    "Gobichettipalayam": {"district": "Erode", "lat": 11.4540, "lon": 77.4420, "kind": "Town"},
    "Harur": {"district": "Dharmapuri", "lat": 12.0527, "lon": 78.4800, "kind": "Town"},
    "Melur": {"district": "Madurai", "lat": 10.0320, "lon": 78.3390, "kind": "Town"},
    "Sriperumbudur": {"district": "Kanchipuram", "lat": 12.9675, "lon": 79.9410, "kind": "Town"},
    "Aranthangi": {"district": "Pudukkottai", "lat": 10.1720, "lon": 78.9910, "kind": "Town"},
    "Paramakudi": {"district": "Ramanathapuram", "lat": 9.5460, "lon": 78.5910, "kind": "Town"},
    "Coonoor": {"district": "The Nilgiris", "lat": 11.3530, "lon": 76.7950, "kind": "Hill town"},
    "Vaniyambadi": {"district": "Tirupattur", "lat": 12.6810, "lon": 78.6200, "kind": "Town"},
    "Avinashi": {"district": "Tiruppur", "lat": 11.1920, "lon": 77.2690, "kind": "Town"},
    "Sivaganga": {"district": "Sivaganga", "lat": 9.8430, "lon": 78.4800, "kind": "Town"},
    "Karaikudi": {"district": "Sivaganga", "lat": 10.0740, "lon": 78.7800, "kind": "City"},
    "Theni": {"district": "Theni", "lat": 10.0100, "lon": 77.4770, "kind": "Town"},
    "Periyakulam": {"district": "Theni", "lat": 10.1220, "lon": 77.5430, "kind": "Town"},
    "Tiruvallur": {"district": "Tiruvallur", "lat": 13.1440, "lon": 79.9080, "kind": "Town"},
    "Avadi": {"district": "Tiruvallur", "lat": 13.1150, "lon": 80.1010, "kind": "City"},
    "Tiruvannamalai": {"district": "Tiruvannamalai", "lat": 12.2250, "lon": 79.0740, "kind": "City"},
    "Arani": {"district": "Tiruvannamalai", "lat": 12.6670, "lon": 79.2850, "kind": "Town"},
    "Tiruvarur": {"district": "Tiruvarur", "lat": 10.7730, "lon": 79.6370, "kind": "Town"},
    "Mannargudi": {"district": "Tiruvarur", "lat": 10.6660, "lon": 79.4500, "kind": "Town"},
    "Kodaikanal": {"district": "Dindigul", "lat": 10.2381, "lon": 77.4892, "kind": "Hill town"},
    "Ooty": {"district": "The Nilgiris", "lat": 11.4064, "lon": 76.6932, "kind": "Hill town"},
    "Kanyakumari": {"district": "Kanyakumari", "lat": 8.0883, "lon": 77.5385, "kind": "Coastal town"},
}

CITY_LOCATIONS = {name: (item["lat"], item["lon"]) for name, item in TAMIL_NADU_LOCATIONS.items()}
POLLUTANT_COLUMNS = ["pm2_5", "pm10", "no2", "so2", "co", "o3"]
CPCB_STANDARD_COLUMNS = ["timestamp", "city", "station", "lat", "lon", "aqi", "documented_event", *POLLUTANT_COLUMNS]


def evaluation_location_for_district(district: str) -> str:
    """Return a preset representative location for a Tamil Nadu district."""
    preferred_locations = {
        "Kanyakumari": "Nagercoil",
        "The Nilgiris": "Ooty",
    }
    preferred = preferred_locations.get(district, district)
    if preferred in TAMIL_NADU_LOCATIONS:
        return preferred

    locations = sorted(
        name
        for name, details in TAMIL_NADU_LOCATIONS.items()
        if details["district"] == district
    )
    if not locations:
        raise ValueError(f"Unknown Tamil Nadu district: {district}")
    return locations[0]


def _safe_error_message(error: Exception, api_key: str = "") -> str:
    message = str(error)
    return message.replace(api_key, "[redacted]") if api_key else message


def get_api_key() -> str:
    """Read the key from Streamlit secrets first, then from the environment."""
    try:
        import streamlit as st
        secret = st.secrets.get("OPENWEATHER_API_KEY", "")
    except Exception:
        secret = ""
    return str(secret or os.getenv("OPENWEATHER_API_KEY", "")).strip()


def get_data_gov_api_key() -> str:
    """Read the data.gov.in key from Streamlit secrets, then the environment."""
    try:
        import streamlit as st
        secret = st.secrets.get("DATA_GOV_IN_API_KEY", "")
    except Exception:
        secret = ""
    return str(secret or os.getenv("DATA_GOV_IN_API_KEY", "")).strip()


def _normalise_realtime_cpcb_records(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Pivot data.gov.in's one-row-per-pollutant response into station rows."""
    columns = ["timestamp", "city", "station", "lat", "lon", *POLLUTANT_COLUMNS]
    if not records:
        return pd.DataFrame(columns=columns)

    pollutant_names = {
        "pm2.5": "pm2_5", "pm25": "pm2_5", "pm10": "pm10", "no2": "no2",
        "so2": "so2", "co": "co", "ozone": "o3", "o3": "o3",
    }
    rows = []
    for record in records:
        pollutant_id = str(record.get("pollutant_id", "")).strip().lower()
        pollutant = pollutant_names.get(pollutant_id)
        if not pollutant:
            continue
        rows.append({
            "timestamp": record.get("last_update"),
            "city": record.get("city"),
            "station": record.get("station"),
            "lat": pd.to_numeric(record.get("latitude", record.get("lat")), errors="coerce"),
            "lon": pd.to_numeric(record.get("longitude", record.get("lon")), errors="coerce"),
            "pollutant": pollutant,
            "value": pd.to_numeric(record.get("pollutant_avg"), errors="coerce"),
        })
    if not rows:
        return pd.DataFrame(columns=columns)

    long_frame = pd.DataFrame(rows)
    group_keys = ["timestamp", "city", "station"]
    output = long_frame.pivot_table(
        index=group_keys,
        columns="pollutant",
        values="value",
        aggfunc="first",
    ).reset_index()
    location_data = long_frame[group_keys + ["lat", "lon"]].drop_duplicates(group_keys)
    output = output.merge(location_data, on=group_keys, how="left", validate="one_to_one")
    output["timestamp"] = pd.to_datetime(output["timestamp"], errors="coerce", dayfirst=True)
    for pollutant in POLLUTANT_COLUMNS:
        if pollutant not in output:
            output[pollutant] = np.nan
    return output.dropna(subset=["timestamp"])[columns].sort_values(["city", "station", "timestamp"]).reset_index(drop=True)


def pollutant_availability_report(
    values: pd.DataFrame | dict[str, Any],
    pollutant_columns: Optional[list[str]] = None,
) -> pd.DataFrame:
    """Count per-pollutant availability without treating absent values as zero."""
    pollutant_columns = pollutant_columns or POLLUTANT_COLUMNS
    frame = values.copy() if isinstance(values, pd.DataFrame) else pd.DataFrame([values])
    rows = []
    for pollutant in pollutant_columns:
        if pollutant not in frame.columns:
            numeric = pd.Series(dtype=float)
            total = len(frame)
        else:
            numeric = pd.to_numeric(frame[pollutant], errors="coerce")
            total = len(frame)
        valid = int(numeric.notna().sum())
        missing = total - valid
        rows.append({
            "Pollutant": pollutant.upper().replace("_", "."),
            "Rows": total,
            "Available": valid,
            "Missing": missing,
            "Missing (%)": (missing / total * 100) if total else np.nan,
            "Status": "Unavailable" if not valid else "Partial" if missing else "Complete",
        })
    return pd.DataFrame(rows)


def fetch_cpcb_realtime(
    state: str = "Tamil Nadu",
    city: Optional[str] = None,
    api_key: Optional[str] = None,
) -> dict[str, Any]:
    """Fetch current CPCB/data.gov.in readings with an explicit fallback shape."""
    fallback = {
        "source": "Unavailable",
        "error": "",
        "data": pd.DataFrame(columns=["timestamp", "city", "lat", "lon", "station", *POLLUTANT_COLUMNS]),
    }
    api_key = api_key or get_data_gov_api_key()
    if not api_key:
        fallback["source"] = "No API key"
        fallback["error"] = "DATA_GOV_IN_API_KEY is not configured."
        return fallback

    try:
        records: list[dict[str, Any]] = []
        limit = 1000
        offset = 0
        while True:
            params = {
                "api-key": api_key,
                "format": "json",
                "limit": limit,
                "offset": offset,
                "filters[state]": state,
            }
            if city:
                params["filters[city]"] = city
            response = requests.get(DATA_GOV_RESOURCE_URL, params=params, timeout=20)
            response.raise_for_status()
            payload = response.json()
            page = payload.get("records", [])
            records.extend(page)
            total = int(payload.get("count", len(records)) or 0)
            if not page or len(records) >= total or len(page) < limit:
                break
            offset += limit

        if not records:
            fallback["error"] = f"No CPCB records returned for state={state!r}, city={city!r}."
            return fallback
        frame = _normalise_realtime_cpcb_records(records)
        if frame.empty:
            fallback["error"] = "CPCB returned records, but no supported pollutant values could be normalized."
            return fallback
        return {"source": "CPCB/data.gov.in Real Time AQI API", "error": "", "data": frame}
    except Exception as exc:
        fallback["error"] = str(exc)
        return fallback


def geocode_location(query: str, api_key: str, limit: int = 5) -> list[dict[str, Any]]:
    if not query.strip():
        return []
    open_meteo_error = ""
    try:
        response = requests.get(
            OPEN_METEO_GEOCODING_URL,
            params={
                "name": query,
                "count": limit,
                "language": "en",
                "format": "json",
                "countryCode": "IN",
            },
            timeout=12,
        )
        response.raise_for_status()
        results = response.json().get("results", [])
        return [
            {
                "name": item.get("name", ""),
                "state": item.get("admin1", "Tamil Nadu"),
                "district": item.get("admin2") or item.get("admin1", "Tamil Nadu"),
                "country": item.get("country", "India"),
                "lat": item["latitude"],
                "lon": item["longitude"],
            }
            for item in results
            if item.get("country_code") == "IN"
            and (item.get("admin1") or "").lower() in {"tamil nadu", ""}
        ]
    except (requests.RequestException, ValueError, KeyError) as exc:
        open_meteo_error = str(exc)

    if not api_key:
        raise RuntimeError(f"Open-Meteo location search failed: {open_meteo_error}")
    try:
        response = requests.get(
            GEOCODING_URL,
            params={
                "q": f"{query}, Tamil Nadu, IN",
                "limit": limit,
                "appid": api_key,
            },
            timeout=12,
        )
        response.raise_for_status()
        results = response.json()
        return [
            item for item in results
            if item.get("country") == "IN"
            and item.get("state", "").lower() in {"tamil nadu", ""}
        ]
    except requests.RequestException as exc:
        raise RuntimeError(
            "Location search failed using Open-Meteo and OpenWeather: "
            f"{open_meteo_error}; {_safe_error_message(exc, api_key)}"
        ) from exc


def _request(endpoint: str, lat: float, lon: float, api_key: str) -> dict[str, Any]:
    response = requests.get(f"{OPENWEATHER_BASE_URL}/{endpoint}", params={"lat": lat, "lon": lon, "appid": api_key, "units": "metric"}, timeout=15)
    response.raise_for_status()
    payload = response.json()
    if not payload:
        raise ValueError("OpenWeather returned an empty response.")
    return payload


def load_air_quality_snapshot(location: dict[str, Any], api_key: str) -> dict[str, Any]:
    """Return modelled pollutant concentrations, preferring the free Open-Meteo API."""
    fallback = {
        "source": "Unavailable", "error": "", "aqi": None,
        "pollutants": {name: None for name in POLLUTANT_COLUMNS},
    }
    try:
        response = requests.get(
            OPEN_METEO_AIR_QUALITY_URL,
            params={
                "latitude": location["lat"],
                "longitude": location["lon"],
                "current": "pm2_5,pm10,nitrogen_dioxide,sulphur_dioxide,carbon_monoxide,ozone,us_aqi",
                "hourly": "pm2_5,pm10,nitrogen_dioxide,sulphur_dioxide,carbon_monoxide,ozone,us_aqi",
                "forecast_days": 5,
                "timezone": "auto",
            },
            timeout=15,
        )
        response.raise_for_status()
        current = response.json().get("current", {})
        if not current:
            raise ValueError("Open-Meteo returned no current air-quality values.")
        pollutants = {
            "pm2_5": current.get("pm2_5"),
            "pm10": current.get("pm10"),
            "no2": current.get("nitrogen_dioxide"),
            "so2": current.get("sulphur_dioxide"),
            "co": (
                float(current["carbon_monoxide"]) / 1000
                if current.get("carbon_monoxide") is not None
                else None
            ),
            "o3": current.get("ozone"),
        }
        return {
            "source": "Open-Meteo modelled Air Quality API",
            "error": "",
            "aqi": current.get("us_aqi"),
            "pollutants": pollutants,
            "timestamp": pd.to_datetime(current["time"]) if current.get("time") else None,
        }
    except (requests.RequestException, ValueError, KeyError) as exc:
        open_meteo_error = str(exc)

    if not api_key:
        fallback["error"] = f"Open-Meteo air quality unavailable: {open_meteo_error}"
        return fallback
    try:
        response = requests.get(AIR_POLLUTION_URL, params={"lat": location["lat"], "lon": location["lon"], "appid": api_key}, timeout=15)
        response.raise_for_status()
        records = response.json().get("list", [])
        if not records:
            raise ValueError("OpenWeather returned no air-quality records.")
        record = records[0]
        components = record.get("components", {})
        pollutants = {
            name: pd.to_numeric(components.get(name), errors="coerce")
            for name in POLLUTANT_COLUMNS
        }
        return {"source": "OpenWeather Air Pollution API (fallback)", "error": "", "aqi": record.get("main", {}).get("aqi"), "pollutants": pollutants, "timestamp": pd.to_datetime(record.get("dt"), unit="s") if record.get("dt") else None}
    except (requests.RequestException, ValueError, KeyError, IndexError) as exc:
        fallback["error"] = (
            f"Open-Meteo unavailable: {open_meteo_error}; "
            f"OpenWeather unavailable: {_safe_error_message(exc, api_key)}"
        )
        return fallback


def load_air_quality_forecast(location: dict[str, Any], api_key: str) -> dict[str, Any]:
    """Fetch modelled air-quality forecasts, preferring Open-Meteo."""
    empty = {"source": "Unavailable", "error": "", "forecast": pd.DataFrame()}
    try:
        response = requests.get(
            OPEN_METEO_AIR_QUALITY_URL,
            params={
                "latitude": location["lat"],
                "longitude": location["lon"],
                "hourly": "pm2_5,pm10,nitrogen_dioxide,sulphur_dioxide,carbon_monoxide,ozone,us_aqi",
                "forecast_days": 5,
                "timezone": "auto",
            },
            timeout=15,
        )
        response.raise_for_status()
        payload = response.json()
        hourly = payload.get("hourly", {})
        times = hourly.get("time", [])
        if not times:
            raise ValueError("Open-Meteo returned no air-quality forecast rows.")

        def hourly_pollutant(key: str, scale: float = 1.0) -> pd.Series:
            values = hourly.get(key)
            if values is None or len(values) == 0:
                return pd.Series(np.full(len(times), np.nan))
            if len(values) != len(times):
                raise ValueError(
                    f"Open-Meteo returned {len(values)} values for {key}, "
                    f"but {len(times)} timestamps."
                )
            return pd.to_numeric(pd.Series(values), errors="coerce") / scale

        forecast = pd.DataFrame({
            "timestamp": pd.to_datetime(times),
            "pm2_5": hourly_pollutant("pm2_5"),
            "pm10": hourly_pollutant("pm10"),
            "no2": hourly_pollutant("nitrogen_dioxide"),
            "so2": hourly_pollutant("sulphur_dioxide"),
            "co": hourly_pollutant("carbon_monoxide", scale=1000),
            "o3": hourly_pollutant("ozone"),
            "aqi": hourly_pollutant("us_aqi"),
        })
        return {
            "source": "Open-Meteo modelled Air Quality Forecast API",
            "error": "",
            "forecast": forecast,
        }
    except (requests.RequestException, ValueError, KeyError) as exc:
        open_meteo_error = str(exc)

    if not api_key:
        empty["error"] = f"Open-Meteo air-quality forecast unavailable: {open_meteo_error}"
        return empty
    try:
        response = requests.get(f"{OPENWEATHER_BASE_URL}/air_pollution/forecast", params={"lat": location["lat"], "lon": location["lon"], "appid": api_key}, timeout=15)
        response.raise_for_status()
        rows = []
        for record in response.json().get("list", []):
            components = record.get("components", {})
            rows.append({"timestamp": pd.to_datetime(record.get("dt"), unit="s"), "aqi": record.get("main", {}).get("aqi"), **{name: pd.to_numeric(components.get(name), errors="coerce") for name in POLLUTANT_COLUMNS}})
        if not rows:
            raise ValueError("OpenWeather returned no air-quality forecast rows.")
        return {"source": "OpenWeather Air Pollution Forecast API (fallback)", "error": "", "forecast": pd.DataFrame(rows)}
    except (requests.RequestException, ValueError, KeyError) as exc:
        empty["error"] = (
            f"Open-Meteo unavailable: {open_meteo_error}; "
            f"OpenWeather unavailable: {_safe_error_message(exc, api_key)}"
        )
        return empty


def _open_meteo_condition(code: Any) -> str:
    """Map WMO weather codes to readable condition labels."""
    descriptions = {
        0: "Clear sky",
        1: "Mainly clear",
        2: "Partly cloudy",
        3: "Overcast",
        45: "Fog",
        48: "Depositing rime fog",
        51: "Light drizzle",
        53: "Moderate drizzle",
        55: "Dense drizzle",
        61: "Slight rain",
        63: "Moderate rain",
        65: "Heavy rain",
        71: "Slight snow",
        73: "Moderate snow",
        75: "Heavy snow",
        80: "Rain showers",
        81: "Moderate rain showers",
        82: "Violent rain showers",
        95: "Thunderstorm",
        96: "Thunderstorm with hail",
        99: "Thunderstorm with heavy hail",
    }
    try:
        return descriptions.get(int(code), "Unavailable")
    except (TypeError, ValueError):
        return "Unavailable"


def _open_meteo_weather_bundle(
    payload: dict[str, Any],
    location: dict[str, Any],
) -> dict[str, Any]:
    current = payload.get("current", {})
    daily_data = payload.get("daily", {})
    hourly_data = payload.get("hourly", {})
    current_view = {
        "location": location["name"],
        "district": location.get("district", "Unknown"),
        "lat": location["lat"],
        "lon": location["lon"],
        "condition": _open_meteo_condition(current.get("weather_code")),
        "icon": "01d",
        "temperature": current.get("temperature_2m"),
        "feels_like": current.get("apparent_temperature"),
        "humidity": current.get("relative_humidity_2m"),
        "pressure": current.get("pressure_msl"),
        "wind_speed": current.get("wind_speed_10m"),
        "wind_direction": current.get("wind_direction_10m"),
        "visibility": (
            float(current["visibility"]) / 1000
            if current.get("visibility") is not None
            else None
        ),
        "clouds": current.get("cloud_cover"),
        "sunrise": pd.to_datetime(daily_data["sunrise"][0]) if daily_data.get("sunrise") else None,
        "sunset": pd.to_datetime(daily_data["sunset"][0]) if daily_data.get("sunset") else None,
    }

    hourly_times = hourly_data.get("time", [])
    hourly = pd.DataFrame({
        "timestamp": pd.to_datetime(hourly_times),
        "temperature": hourly_data.get("temperature_2m", []),
        "temp_min": hourly_data.get("temperature_2m", []),
        "temp_max": hourly_data.get("temperature_2m", []),
        "humidity": hourly_data.get("relative_humidity_2m", []),
        "wind_speed": hourly_data.get("wind_speed_10m", []),
        "precipitation": hourly_data.get("precipitation", []),
        "rain_probability": hourly_data.get("precipitation_probability", []),
        "condition": [
            _open_meteo_condition(code)
            for code in hourly_data.get("weather_code", [])
        ],
    })

    daily_times = daily_data.get("time", [])
    daily = pd.DataFrame({
        "date": pd.to_datetime(daily_times).date,
        "temp_min": daily_data.get("temperature_2m_min", []),
        "temp_max": daily_data.get("temperature_2m_max", []),
        "precipitation": daily_data.get("precipitation_sum", []),
        "rain_probability": daily_data.get("precipitation_probability_max", []),
        "wind_speed": daily_data.get("wind_speed_10m_max", []),
        "condition": [
            _open_meteo_condition(code)
            for code in daily_data.get("weather_code", [])
        ],
    })
    if not hourly.empty and not daily.empty:
        hourly["date"] = hourly["timestamp"].dt.date
        daily_humidity = hourly.groupby("date")["humidity"].mean()
        daily["humidity"] = daily["date"].map(daily_humidity)
    else:
        daily["humidity"] = np.nan
    return {
        "current": current_view,
        "hourly": hourly,
        "daily": daily.head(7),
        "source": "Open-Meteo Forecast API",
        "error": "",
    }


def _weather_bundle(current: dict[str, Any], forecast: dict[str, Any], location: dict[str, Any], source: str) -> dict[str, Any]:
    current_data = current.get("main", {})
    wind = current.get("wind", {})
    sys_data = current.get("sys", {})
    current_view = {
        "location": location["name"], "district": location.get("district", "Unknown"), "lat": location["lat"], "lon": location["lon"],
        "condition": current.get("weather", [{}])[0].get("description", "Unavailable").title(), "icon": current.get("weather", [{}])[0].get("icon", "01d"),
        "temperature": current_data.get("temp"), "feels_like": current_data.get("feels_like"), "humidity": current_data.get("humidity"),
        "pressure": current_data.get("pressure"), "wind_speed": wind.get("speed"), "wind_direction": wind.get("deg"),
        "visibility": (current.get("visibility") or 0) / 1000, "clouds": current.get("clouds", {}).get("all"),
        "sunrise": pd.to_datetime(sys_data.get("sunrise"), unit="s") if sys_data.get("sunrise") else None,
        "sunset": pd.to_datetime(sys_data.get("sunset"), unit="s") if sys_data.get("sunset") else None,
    }
    rows = []
    for item in forecast.get("list", []):
        main = item.get("main", {})
        rows.append({
            "timestamp": pd.to_datetime(item["dt"], unit="s"), "temperature": main.get("temp"), "temp_min": main.get("temp_min"), "temp_max": main.get("temp_max"),
            "humidity": main.get("humidity"), "wind_speed": item.get("wind", {}).get("speed"), "precipitation": item.get("rain", {}).get("3h", 0.0),
            "rain_probability": (item.get("pop", 0) or 0) * 100, "condition": item.get("weather", [{}])[0].get("description", "Unavailable").title(),
        })
    hourly = pd.DataFrame(rows)
    if hourly.empty:
        daily = pd.DataFrame(columns=["date", "temp_min", "temp_max", "humidity", "wind_speed", "precipitation", "rain_probability", "condition"])
    else:
        hourly["date"] = hourly["timestamp"].dt.date
        daily = hourly.groupby("date", as_index=False).agg(
            temp_min=("temp_min", "min"), temp_max=("temp_max", "max"), humidity=("humidity", "mean"), wind_speed=("wind_speed", "mean"),
            precipitation=("precipitation", "sum"), rain_probability=("rain_probability", "max"), condition=("condition", lambda values: values.mode().iat[0] if not values.mode().empty else values.iloc[0]),
        )
    return {"current": current_view, "hourly": hourly, "daily": daily.head(7), "source": source, "error": ""}


def _fallback_bundle(location: dict[str, Any], error: str = "") -> dict[str, Any]:
    rng = np.random.default_rng(abs(hash(location["name"])) % (2**32))
    now = pd.Timestamp.now().floor("h")
    temp = float(rng.uniform(25, 33))
    current = {"location": location["name"], "district": location.get("district", "Unknown"), "lat": location["lat"], "lon": location["lon"], "condition": "Fallback estimate", "icon": "01d", "temperature": temp, "feels_like": temp + 1.2, "humidity": int(rng.uniform(55, 82)), "pressure": int(rng.uniform(1004, 1016)), "wind_speed": float(rng.uniform(1, 6)), "wind_direction": int(rng.uniform(0, 360)), "visibility": 10.0, "clouds": int(rng.uniform(15, 75)), "sunrise": None, "sunset": None}
    daily = pd.DataFrame([{"date": (now + pd.Timedelta(days=day)).date(), "temp_min": temp - rng.uniform(4, 8), "temp_max": temp + rng.uniform(2, 6), "humidity": rng.uniform(55, 82), "wind_speed": rng.uniform(1, 6), "precipitation": 0.0, "rain_probability": rng.uniform(5, 35), "condition": "Fallback estimate"} for day in range(7)])
    return {"current": current, "hourly": pd.DataFrame(), "daily": daily, "source": "Fallback estimate", "error": error}


def load_weather_bundle(location: dict[str, Any], api_key: str, allow_fallback: bool = True) -> dict[str, Any]:
    try:
        response = requests.get(
            OPEN_METEO_FORECAST_URL,
            params={
                "latitude": location["lat"],
                "longitude": location["lon"],
                "current": "temperature_2m,relative_humidity_2m,apparent_temperature,precipitation,weather_code,cloud_cover,pressure_msl,wind_speed_10m,wind_direction_10m,visibility",
                "hourly": "temperature_2m,relative_humidity_2m,apparent_temperature,precipitation,precipitation_probability,weather_code,wind_speed_10m,wind_direction_10m,pressure_msl,cloud_cover,visibility",
                "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_sum,precipitation_probability_max,wind_speed_10m_max,sunrise,sunset",
                "forecast_days": 7,
                "timezone": "auto",
            },
            timeout=15,
        )
        response.raise_for_status()
        payload = response.json()
        if not payload.get("current") or not payload.get("daily", {}).get("time"):
            raise ValueError("Open-Meteo returned incomplete weather data.")
        return _open_meteo_weather_bundle(payload, location)
    except (requests.RequestException, ValueError, KeyError) as open_meteo_exc:
        if api_key:
            try:
                current = _request("weather", location["lat"], location["lon"], api_key)
                forecast = _request("forecast", location["lat"], location["lon"], api_key)
                return _weather_bundle(current, forecast, location, "OpenWeather API (fallback)")
            except (requests.RequestException, ValueError, KeyError, IndexError) as open_weather_exc:
                error = (
                    f"Open-Meteo unavailable: {open_meteo_exc}; "
                    f"OpenWeather fallback unavailable: "
                    f"{_safe_error_message(open_weather_exc, api_key)}"
                )
        else:
            error = f"Open-Meteo unavailable: {open_meteo_exc}"

        if not allow_fallback:
            raise RuntimeError(error) from open_meteo_exc
        return _fallback_bundle(location, error)


# Legacy helpers retained so the existing air-quality experiment remains runnable.
def generate_synthetic_air_quality(
    city_locations: Optional[Dict[str, tuple[float, float]]] = None,
    days: int = 7,
    seed: int = 42,
    ar_coefficient: float = 0.75,
    end_time: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Generate structured fallback observations for software evaluation.

    The fallback is deliberately not i.i.d.: commute-hour peaks, a Sunday
    reduction, and AR(1) residuals make time-series metrics meaningful while
    remaining reproducible. These observations are still synthetic and must
    never be reported as evidence of field performance.
    """
    city_locations = city_locations or CITY_LOCATIONS
    if not 0 <= ar_coefficient < 1:
        raise ValueError("ar_coefficient must be between 0 and 1.")
    end_time = pd.Timestamp(end_time) if end_time is not None else pd.Timestamp.now()
    if end_time.tz is not None:
        end_time = end_time.tz_convert(None)
    end_time = end_time.floor("h")
    timestamps = pd.date_range(end=end_time, periods=days * 24 + 1, freq="h")
    rng = np.random.default_rng(seed)
    baselines = {"pm2_5": 34.0, "pm10": 58.0, "no2": 29.0, "so2": 9.0, "co": 1.1, "o3": 42.0}
    scales = {"pm2_5": 7.0, "pm10": 10.0, "no2": 5.0, "so2": 2.0, "co": 0.25, "o3": 8.0}
    rows = []
    for city, (lat, lon) in city_locations.items():
        residuals = {pollutant: 0.0 for pollutant in POLLUTANT_COLUMNS}
        for timestamp in timestamps:
            hour = timestamp.hour
            morning_peak = np.exp(-0.5 * ((hour - 9) / 1.5) ** 2)
            evening_peak = np.exp(-0.5 * ((hour - 19) / 1.5) ** 2)
            commute = morning_peak + evening_peak
            sunday_factor = 0.80 if timestamp.dayofweek == 6 else 1.0
            values = {}
            for pollutant in POLLUTANT_COLUMNS:
                residuals[pollutant] = ar_coefficient * residuals[pollutant] + rng.normal(0, scales[pollutant])
                traffic_weight = 0.30 if pollutant in {"pm2_5", "pm10", "no2", "co"} else 0.12
                seasonal_value = baselines[pollutant] * (1 + traffic_weight * commute) * sunday_factor
                values[pollutant] = max(float(seasonal_value + residuals[pollutant]), 0.0)
            rows.append({"timestamp": timestamp, "city": city, "lat": lat, "lon": lon, **values})
    return pd.DataFrame(rows)


def _cpcb_column_name(column: str) -> str:
    return "".join(character for character in str(column).lower() if character.isalnum())


def _normalise_cpcb_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Map common CPCB/data.gov.in exports to the dashboard's stable schema."""
    aliases = {
        "timestamp": {"timestamp", "date", "datetime", "fromdate", "todate", "time"},
        "city": {"city", "cityname", "district", "location"},
        "station": {"station", "stationname", "monitoringstation", "stationcode"},
        "lat": {"lat", "latitude", "stationlatitude"},
        "lon": {"lon", "longitude", "stationlongitude"},
        "aqi": {"aqi", "airqualityindex", "airqualityindexvalue"},
        "documented_event": {"documentedevent", "event", "exceedance", "anomaly", "eventlabel"},
        "pm2_5": {"pm25", "pm2.5", "pm2_5", "particulatematter25"},
        "pm10": {"pm10", "particulatematter10"},
        "no2": {"no2", "nitrogendioxide"},
        "so2": {"so2", "sulfurdioxide", "sulphurdioxide"},
        "co": {"co", "carbonmonoxide"},
        "o3": {"o3", "ozone"},
    }
    normalised = {_cpcb_column_name(column): column for column in frame.columns}
    output = pd.DataFrame(index=frame.index)
    for target, candidates in aliases.items():
        source = next((normalised[_cpcb_column_name(candidate)] for candidate in candidates if _cpcb_column_name(candidate) in normalised), None)
        output[target] = frame[source] if source is not None else np.nan
    output["timestamp"] = pd.to_datetime(output["timestamp"], errors="coerce", dayfirst=True)
    for column in ["lat", "lon", "aqi", *POLLUTANT_COLUMNS]:
        output[column] = pd.to_numeric(output[column], errors="coerce")
    output["city"] = output["city"].fillna(output["station"]).astype("string")
    output["station"] = output["station"].astype("string")
    output = output.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    output["lat"] = pd.to_numeric(output["lat"], errors="coerce")
    output["lon"] = pd.to_numeric(output["lon"], errors="coerce")
    return output[CPCB_STANDARD_COLUMNS]


def load_cpcb_historical_data(
    stations: Optional[list[str]] = None,
    data_path: Optional[str | Path] = None,
    api_key: Optional[str] = None,
    resource_id: Optional[str] = None,
    allow_network: bool = True,
) -> pd.DataFrame:
    """Load cached or public CPCB/data.gov.in observations.

    A missing resource ID/API key is intentionally treated as unavailable: no
    synthetic rows are returned under a real-data label. Manual CSV downloads
    are supported at ``data/cpcb_tamil_nadu_air_quality.csv`` and are cached
    after a successful API download for offline use.
    """
    manual_path = Path(data_path or "data/cpcb_tamil_nadu_air_quality.csv")
    cache_path = manual_path.parent / "cache" / "cpcb_tamil_nadu_air_quality.csv"
    frame = pd.DataFrame()
    source = "unavailable"
    error = "No local CPCB CSV found and data.gov.in credentials are not configured."
    for candidate in (manual_path, cache_path):
        if candidate.exists():
            try:
                frame = pd.read_csv(candidate)
                source = f"local:{candidate}"
                error = ""
                break
            except Exception as exc:
                error = f"Could not read {candidate}: {exc}"

    api_key = api_key or get_data_gov_api_key()
    resource_id = resource_id or DATA_GOV_RESOURCE_ID
    if frame.empty and allow_network and api_key and resource_id:
        try:
            response = requests.get(
                f"https://api.data.gov.in/resource/{resource_id}",
                params={"api-key": api_key, "format": "json", "limit": 5000},
                timeout=20,
            )
            response.raise_for_status()
            records = response.json().get("records", [])
            frame = pd.DataFrame(records)
            if frame.empty:
                raise ValueError("The data.gov.in response contained no records.")
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            frame.to_csv(cache_path, index=False)
            source = f"data.gov.in:{resource_id}"
            error = ""
        except Exception as exc:
            error = f"CPCB/data.gov.in download failed: {exc}"

    output = _normalise_cpcb_frame(frame) if not frame.empty else pd.DataFrame(columns=CPCB_STANDARD_COLUMNS)
    if stations and not output.empty:
        requested = [station.lower() for station in stations]
        output = output[output.apply(lambda row: any(term in str(row["station"]).lower() or term in str(row["city"]).lower() for term in requested), axis=1)].reset_index(drop=True)
    output.attrs["source"] = source
    output.attrs["error"] = error
    return output


def load_air_quality_data(city: str = "All", lat: Optional[float] = None, lon: Optional[float] = None, api_key: str = "", use_api: bool = False) -> pd.DataFrame:
    if city == "All":
        return generate_synthetic_air_quality()
    default_lat, default_lon = CITY_LOCATIONS.get(city, (0.0, 0.0))
    return generate_synthetic_air_quality({city: (lat if lat is not None else default_lat, lon if lon is not None else default_lon)})
