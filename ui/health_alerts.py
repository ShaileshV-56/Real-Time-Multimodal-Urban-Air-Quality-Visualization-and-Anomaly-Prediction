from __future__ import annotations

import math
from typing import Any

import pandas as pd

from index import WHO_LIMITS, compute_psi

AGE_GROUPS = {
    "Under 5": {"தமிழ்": "5 வயதுக்குட்பட்ட குழந்தைகள்", "threshold": 0.25},
    "Children 5–17": {"தமிழ்": "குழந்தைகள் (5–17)", "threshold": 0.25},
    "Adults 18–59": {"தமிழ்": "வயது வந்தோர் (18–59)", "threshold": 0.40},
    "Older adults 60+": {"தமிழ்": "முதியோர் (60+)", "threshold": 0.25},
    "Pregnant people": {"தமிழ்": "கர்ப்பிணிகள்", "threshold": 0.25},
    "Asthma, COPD, or heart condition": {
        "தமிழ்": "ஆஸ்துமா, COPD அல்லது இதயநோய் உள்ளவர்கள்",
        "threshold": 0.20,
    },
    "Outdoor workers or exercisers": {
        "தமிழ்": "வெளிப்புறப் பணியாளர்கள் அல்லது உடற்பயிற்சி செய்பவர்கள்",
        "threshold": 0.30,
    },
}

TEXT: dict[str, dict[str, str]] = {
    "en": {
        "unavailable_title": "Health-risk alert unavailable",
        "unavailable_body": "A complete pollutant estimate is not available. Check official local air-quality advisories.",
        "low_title": "Lower estimated pollution",
        "watch_title": "Health guidance: take extra care",
        "high_title": "Health alert: reduce outdoor exposure",
        "very_high_title": "High health alert: avoid strenuous outdoor activity",
        "low_body": "The estimated pollution score is below this group's early-action level. Follow local air-quality updates and take breaks if anyone feels unwell.",
        "watch_body": "Reduce prolonged or strenuous outdoor activity. Keep children close to cleaner-air areas, take breaks, and avoid busy-road exposure where practical.",
        "high_body": "Move strenuous activity indoors or postpone it. Keep children and older adults in cleaner-air settings, and follow any clinician-provided action plan.",
        "very_high_body": "Avoid strenuous outdoor activity and spend time in a cleaner indoor space. Follow local public-health advisories and any clinician-provided action plan.",
        "symptoms": "If someone develops breathing difficulty, chest pain, confusion, or severe symptoms, seek urgent medical care.",
        "disclaimer": "This is precautionary guidance based on the dashboard's custom PSI and modelled pollutant estimates—not a diagnosis or official AQI alert. Follow CPCB/local advisories and clinician advice.",
        "basis": "Alert basis: highest available current or next-24-hour modelled PSI estimate.",
        "score": "Estimated PSI",
        "action_level": "Action level",
        "below_threshold": "Below early-action level",
        "precaution": "Precaution recommended",
        "reduce": "Reduce exposure",
        "avoid": "Avoid strenuous outdoor activity",
        "select_age": "Select age group or health condition",
        "health_heading": "Personalized health guidance",
        "age_label": "Who needs guidance?",
        "overview": "Overview",
        "forecast": "Forecast",
        "compare": "Compare Locations",
        "map": "Tamil Nadu Map",
        "agriculture": "Agriculture",
        "pollution": "Pollution Intelligence",
        "research": "Air Quality Research",
        "evaluation": "Model Evaluation",
        "analytics": "Analytics",
        "district": "District",
        "location": "City, town or village",
        "search_heading": "Search a Tamil Nadu location",
        "search": "Village, taluk or district",
        "resolve": "Resolve location",
        "hero_title": "Real Time Multimodal Urban Air Quality Visualization and Anomaly Prediction",
        "hero_caption": "Weather, modelled pollution estimates, health guidance and location analytics",
        "current": "Current conditions",
        "live_conditions": "Live conditions",
        "pollution_estimate": "Estimated pollution score",
        "pollution_source_notice": "Weather-provider pollutant values are modelled estimates, not station measurements.",
        "temperature": "Temperature",
        "condition": "Condition",
        "humidity": "Humidity",
        "wind": "Wind",
        "unavailable": "Unavailable",
        "source": "Data source",
        "weather_alerts": "Weather alerts & conditions",
        "location_context": "Location context",
        "location_explorer": "Location explorer",
        "district_all": "All districts",
        "major_cities": "Major cities in selection",
        "resolved_locations": "Resolved locations",
        "forecast_title": "Seven-day forecast analytics",
        "comparison_title": "Compare Tamil Nadu locations",
        "comparison_select": "Select 2–5 locations",
        "map_title": "Tamil Nadu weather map",
        "agriculture_title": "Agriculture weather insights",
        "agriculture_note": "Derived from the available forecast; not crop recommendations.",
        "pollution_title": "Pollution source identification",
        "source_signal": "Source signal",
        "event_signal": "Event signal",
        "profile": "Profile",
        "what_if": "What-if simulation / decision support",
        "scenario_note": "Derived estimate: traffic and wind changes are scenario assumptions, not a forecast or causal model.",
        "current_estimate": "Current estimated PSI",
        "scenario_aqi": "Estimated scenario PSI",
        "estimate_change": "Estimated change",
        "research_title": "Real-time air quality research",
        "evaluation_note": "Forecast metrics use synthetic data unless a verified historical station dataset is loaded. They are not evidence of real-world performance.",
        "analytics_title": "Tamil Nadu climate analytics",
        "pollutant": "Pollutant",
        "concentration": "Estimated concentration",
        "measured_concentration": "Estimated concentration",
    },
    "ta": {
        "unavailable_title": "உடல்நல எச்சரிக்கை கிடைக்கவில்லை",
        "unavailable_body": "முழுமையான மாசு மதிப்பீடு கிடைக்கவில்லை. உள்ளூர் அதிகாரப்பூர்வ காற்றுத் தர அறிவிப்புகளைப் பார்க்கவும்.",
        "low_title": "கணிக்கப்பட்ட மாசு குறைவாக உள்ளது",
        "watch_title": "உடல்நல வழிகாட்டல்: கூடுதல் கவனம் தேவை",
        "high_title": "உடல்நல எச்சரிக்கை: வெளிப்புற மாசுத் தொடர்பைக் குறைக்கவும்",
        "very_high_title": "உயர் எச்சரிக்கை: கடுமையான வெளிப்புற செயல்களைத் தவிர்க்கவும்",
        "low_body": "கணிக்கப்பட்ட மாசு மதிப்பு இந்தக் குழுவிற்கான முன்னெச்சரிக்கை அளவைவிடக் குறைவு. உள்ளூர் காற்றுத் தர அறிவிப்புகளைப் பின்பற்றவும்; உடல்நலக் குறைவு ஏற்பட்டால் ஓய்வெடுக்கவும்.",
        "watch_body": "நீண்ட நேரம் அல்லது கடுமையான வெளிப்புறச் செயல்களைக் குறைக்கவும். குழந்தைகளைச் சுத்தமான காற்றுள்ள இடங்களில் வைத்துக் கொள்ளவும்; இடைவேளை எடுக்கவும்; போக்குவரத்து அதிகமுள்ள சாலைகளைத் தவிர்க்கவும்.",
        "high_body": "கடுமையான உடற்பயிற்சியை வீட்டுக்குள் செய்யவும் அல்லது ஒத்திவைக்கவும். குழந்தைகள் மற்றும் முதியோரைச் சுத்தமான காற்றுள்ள இடங்களில் வைத்துக் கொண்டு, மருத்துவர் வழங்கிய செயல் திட்டத்தைப் பின்பற்றவும்.",
        "very_high_body": "கடுமையான வெளிப்புறச் செயல்களைத் தவிர்த்து, சுத்தமான காற்றுள்ள உள்ளிடத்தில் இருக்கவும். உள்ளூர் பொது சுகாதார அறிவிப்புகளையும் மருத்துவர் வழங்கிய செயல் திட்டத்தையும் பின்பற்றவும்.",
        "symptoms": "மூச்சுத்திணறல், நெஞ்சுவலி, குழப்பம் அல்லது கடுமையான அறிகுறிகள் ஏற்பட்டால் உடனடியாக மருத்துவ உதவி பெறவும்.",
        "disclaimer": "இது செயலியின் தனிப்பயன் PSI மற்றும் மாதிரி மாசு மதிப்பீடுகளை அடிப்படையாகக் கொண்ட முன்னெச்சரிக்கை வழிகாட்டல் மட்டுமே; மருத்துவ நோயறிதலோ அதிகாரப்பூர்வ AQI எச்சரிக்கையோ அல்ல. CPCB/உள்ளூர் அறிவிப்புகளையும் மருத்துவர் ஆலோசனையையும் பின்பற்றவும்.",
        "basis": "எச்சரிக்கை அடிப்படை: தற்போதைய அல்லது அடுத்த 24 மணி நேர மாதிரி PSI மதிப்புகளில் கிடைக்கும் அதிகபட்சம்.",
        "score": "கணிக்கப்பட்ட PSI",
        "action_level": "செயல் நிலை",
        "below_threshold": "முன்னெச்சரிக்கை அளவுக்குக் கீழே",
        "precaution": "முன்னெச்சரிக்கை பரிந்துரை",
        "reduce": "மாசுத் தொடர்பைக் குறைக்கவும்",
        "avoid": "கடுமையான வெளிப்புறச் செயல்களைத் தவிர்க்கவும்",
        "select_age": "வயது அல்லது உடல்நிலையைத் தேர்ந்தெடுக்கவும்",
        "health_heading": "தனிப்பட்ட உடல்நல வழிகாட்டல்",
        "age_label": "யாருக்கான வழிகாட்டல்?",
        "overview": "கண்ணோட்டம்",
        "forecast": "முன்னறிவிப்பு",
        "compare": "இடங்களை ஒப்பிடுக",
        "map": "தமிழ்நாடு வரைபடம்",
        "agriculture": "வேளாண்மை",
        "pollution": "மாசு நுண்ணறிவு",
        "research": "காற்றுத் தர ஆய்வு",
        "evaluation": "மாதிரி மதிப்பீடு",
        "analytics": "பகுப்பாய்வு",
        "district": "மாவட்டம்",
        "location": "நகரம் அல்லது ஊர்",
        "search_heading": "தமிழ்நாட்டில் இடத்தைத் தேடுக",
        "search": "கிராமம், வட்டம் அல்லது மாவட்டம்",
        "resolve": "இடத்தைத் தேடு",
        "hero_title": "நிகழ்நேர பன்முக நகர்ப்புற காற்றுத் தரக் காட்சிப்படுத்தல் மற்றும் அசாதாரணக் கணிப்பு",
        "hero_caption": "வானிலை, மாதிரி மாசு மதிப்பீடுகள், உடல்நல வழிகாட்டல் மற்றும் இடப் பகுப்பாய்வு",
        "current": "தற்போதைய நிலை",
        "live_conditions": "நேரடி நிலவரம்",
        "pollution_estimate": "கணிக்கப்பட்ட மாசு மதிப்பு",
        "pollution_source_notice": "வானிலைச் சேவையின் மாசு மதிப்புகள் மாதிரி கணிப்புகள்; கண்காணிப்பு நிலைய அளவீடுகள் அல்ல.",
        "temperature": "வெப்பநிலை",
        "condition": "வானிலை",
        "humidity": "ஈரப்பதம்",
        "wind": "காற்று",
        "unavailable": "கிடைக்கவில்லை",
        "source": "தரவு மூலம்",
        "weather_alerts": "வானிலை எச்சரிக்கைகள் மற்றும் நிலை",
        "location_context": "இட விவரம்",
        "district_all": "அனைத்து மாவட்டங்கள்",
        "major_cities": "தேர்விலுள்ள முக்கிய நகரங்கள்",
        "resolved_locations": "கண்டறியப்பட்ட இடங்கள்",
        "forecast_title": "ஏழு நாள் வானிலை முன்னறிவிப்பு",
        "comparison_title": "தமிழ்நாட்டு இடங்களை ஒப்பிடுக",
        "comparison_select": "2–5 இடங்களைத் தேர்ந்தெடுக்கவும்",
        "map_title": "தமிழ்நாடு வானிலை வரைபடம்",
        "agriculture_title": "வேளாண்மை வானிலைத் தகவல்கள்",
        "agriculture_note": "கிடைக்கும் முன்னறிவிப்பிலிருந்து பெறப்பட்டது; பயிர் பரிந்துரை அல்ல.",
        "pollution_title": "மாசு மூலப் பகுப்பாய்வு",
        "source_signal": "மூலக் குறிப்பு",
        "event_signal": "நிகழ்வு வகை",
        "profile": "விவரம்",
        "what_if": "என்ன ஆகும்? சூழல் மதிப்பீடு",
        "scenario_note": "இது ஒரு சூழல் மதிப்பீடு மட்டுமே; முன்னறிவிப்போ காரண விளைவு மாதிரியோ அல்ல.",
        "current_estimate": "தற்போதைய கணிக்கப்பட்ட PSI",
        "scenario_aqi": "சூழலுக்கான கணிக்கப்பட்ட PSI",
        "estimate_change": "கணிக்கப்பட்ட மாற்றம்",
        "research_title": "நேரடி காற்றுத் தர ஆய்வு",
        "evaluation_note": "சரிபார்க்கப்பட்ட வரலாற்று நிலையத் தரவு இல்லையெனில் முன்னறிவிப்பு அளவீடுகள் செயற்கைத் தரவைப் பயன்படுத்தும்; அவை நிஜ உலக செயல்திறன் சான்றுகள் அல்ல.",
        "analytics_title": "தமிழ்நாடு காலநிலை பகுப்பாய்வு",
        "pollutant": "மாசுப்பொருள்",
        "concentration": "கணிக்கப்பட்ட செறிவு",
        "measured_concentration": "கணிக்கப்பட்ட செறிவு",
        "location_explorer": "இடத் தேர்வு",
    },
}


def translate(key: str, language: str) -> str:
    """Return a translated dashboard string, falling back to English."""
    return TEXT["ta"].get(key, TEXT["en"].get(key, key)) if language == "தமிழ்" else TEXT["en"].get(key, key)


def age_group_label(age_group: str, language: str) -> str:
    if language == "தமிழ்":
        return str(AGE_GROUPS[age_group]["தமிழ்"])
    return age_group


def conservative_alert_score(
    current_score: float | None,
    forecast: pd.DataFrame | None = None,
    now: pd.Timestamp | None = None,
) -> float | None:
    """Return the highest complete current/next-24-hour PSI estimate available."""
    candidates = (
        [float(current_score)]
        if current_score is not None and pd.notna(current_score)
        else []
    )
    if forecast is not None and not forecast.empty and {
        "timestamp",
        *WHO_LIMITS,
    }.issubset(forecast.columns):
        frame = forecast.copy()
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
        frame = frame.dropna(subset=["timestamp"])
        reference_time = now or pd.Timestamp.now().floor("h")
        if reference_time.tzinfo is not None:
            reference_time = reference_time.tz_localize(None)
        frame = frame.loc[
            frame["timestamp"].between(
                reference_time,
                reference_time + pd.Timedelta(hours=24),
                inclusive="both",
            )
        ]
        numeric_pollutants = frame[list(WHO_LIMITS)].apply(
            pd.to_numeric, errors="coerce"
        )
        complete_rows = numeric_pollutants.dropna()
        if not complete_rows.empty:
            candidates.extend(
                complete_rows.apply(compute_psi, axis=1).astype(float).tolist()
            )
    return max(candidates) if candidates else None


def build_health_alert(
    psi_score: float | None,
    age_group: str,
    language: str = "English",
) -> dict[str, Any]:
    """Create precautionary, age-aware guidance from the dashboard PSI score."""
    lang = "ta" if language == "தமிழ்" else "en"
    messages = TEXT[lang]
    if psi_score is None or not math.isfinite(psi_score):
        return {
            "level": "unavailable",
            "title": messages["unavailable_title"],
            "body": messages["unavailable_body"],
            "score": None,
            "threshold": None,
            "basis": messages["basis"],
        }
    if age_group not in AGE_GROUPS:
        raise ValueError(f"Unknown age group or condition: {age_group}")
    if not 0.0 <= psi_score <= 1.0:
        raise ValueError("PSI score must be between 0 and 1.")

    threshold = float(AGE_GROUPS[age_group]["threshold"])
    if psi_score < threshold:
        level, title, body = "low", messages["low_title"], messages["low_body"]
    elif psi_score < 0.60:
        level, title, body = "watch", messages["watch_title"], messages["watch_body"]
    elif psi_score < 0.80:
        level, title, body = "high", messages["high_title"], messages["high_body"]
    else:
        level, title, body = "very_high", messages["very_high_title"], messages["very_high_body"]

    action_level = {
        "low": messages["below_threshold"],
        "watch": messages["precaution"],
        "high": messages["reduce"],
        "very_high": messages["avoid"],
    }[level]
    return {
        "level": level,
        "title": title,
        "body": body,
        "symptoms": messages["symptoms"] if level in {"high", "very_high"} else "",
        "disclaimer": messages["disclaimer"],
        "score": psi_score,
        "threshold": threshold,
        "action_level": action_level,
        "age_group": age_group_label(age_group, language),
        "basis": messages["basis"],
    }
