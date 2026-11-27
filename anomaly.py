from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score


DEFAULT_POLLUTANT_COLUMNS = ["pm2_5", "pm10", "no2", "so2", "co", "o3"]


def detect_anomalies(df: pd.DataFrame, pollutant_cols: list[str] | None = None, contamination: float = 0.05) -> pd.DataFrame:
    """Flag unusual air pollution readings using Isolation Forest."""
    if df is None or df.empty:
        empty = pd.DataFrame(columns=[*df.columns] if df is not None else ["timestamp", "city", "lat", "lon", *DEFAULT_POLLUTANT_COLUMNS])
        empty["is_anomaly"] = False
        empty["anomaly_score"] = 0.0
        return empty

    pollutant_cols = pollutant_cols or DEFAULT_POLLUTANT_COLUMNS
    features = [col for col in pollutant_cols if col in df.columns]
    if not features:
        output = df.copy()
        output["is_anomaly"] = False
        output["anomaly_score"] = np.nan
        return output

    feature_matrix = df[features].apply(pd.to_numeric, errors="coerce").astype(float)
    valid_rows = np.isfinite(feature_matrix).all(axis=1)
    output = df.copy()
    output["is_anomaly"] = False
    output["anomaly_score"] = np.nan
    if int(valid_rows.sum()) < 2:
        return output

    model = IsolationForest(contamination=contamination, random_state=42, n_estimators=200)
    valid_features = feature_matrix.loc[valid_rows]
    model.fit(valid_features)
    output.loc[valid_rows, "anomaly_score"] = -model.score_samples(valid_features)
    output.loc[valid_rows, "is_anomaly"] = model.predict(valid_features) == -1

    return output


def evaluate_synthetic_anomalies(
    df: pd.DataFrame,
    pollutant_cols: list[str] | None = None,
    anomaly_fraction: float = 0.10,
    spike_multiplier: float = 3.0,
) -> dict[str, Any]:
    """Inject known spikes and evaluate Isolation Forest against those labels.

    This is a controlled validation, not a substitute for real labels. Precision
    measures false-alarm control, recall measures injected-spike coverage, and F1
    balances both. The confusion matrix uses [normal, injected anomaly] order.
    """
    if df is None or df.empty:
        raise ValueError("Anomaly evaluation requires a non-empty DataFrame.")
    pollutant_cols = pollutant_cols or [col for col in DEFAULT_POLLUTANT_COLUMNS if col in df.columns]
    if not pollutant_cols:
        raise ValueError("No pollutant columns are available for anomaly evaluation.")

    working = df.copy().reset_index(drop=True)
    rng = np.random.default_rng(42)
    anomaly_count = max(1, int(len(working) * anomaly_fraction))
    candidates = np.arange(len(working))
    anomaly_indices = np.sort(rng.choice(candidates, size=min(anomaly_count, len(candidates)), replace=False))
    labels = np.zeros(len(working), dtype=int)
    labels[anomaly_indices] = 1
    injected = working.copy()
    for column in pollutant_cols:
        baseline = max(float(injected[column].median()), 1.0)
        injected.loc[anomaly_indices, column] = injected.loc[anomaly_indices, column].astype(float) + baseline * (spike_multiplier - 1)

    detected = detect_anomalies(injected, pollutant_cols=pollutant_cols, contamination=max(anomaly_fraction, 0.05))
    predictions = detected["is_anomaly"].astype(int).to_numpy()
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    return {
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "confusion_matrix": matrix,
        "confusion_matrix_labels": ["Normal", "Injected anomaly"],
        "injected_indices": anomaly_indices.tolist(),
        "labeled_data": injected.assign(injected_anomaly=labels, detected_anomaly=predictions),
    }


def evaluate_real_anomalies(
    df: pd.DataFrame,
    pollutant_cols: list[str] | None = None,
    exceedance_aqi: float = 201.0,
    contamination: float = 0.05,
) -> dict[str, Any]:
    """Evaluate anomalies against documented events or AQI exceedance labels.

    CPCB station exports do not always contain incident annotations. When an
    event/exceedance column is present it is used; otherwise ``AQI >= 201`` is
    an explicit, reproducible Very Poor/Severe exceedance proxy. This is
    evidence about labelled exceedances, not proof of a causal pollution
    event, and is kept separate from injected-spike validation.
    """
    if df is None or df.empty:
        return {"status": "unavailable", "reason": "No real CPCB observations were loaded."}
    pollutant_cols = pollutant_cols or [col for col in DEFAULT_POLLUTANT_COLUMNS if col in df.columns]
    if not pollutant_cols:
        return {"status": "unavailable", "reason": "No pollutant columns are available."}
    if "timestamp" not in df.columns:
        return {"status": "unavailable", "reason": "Real anomaly holdout requires observation timestamps."}
    missing_features = [column for column in pollutant_cols if column not in df.columns]
    if missing_features:
        return {
            "status": "unavailable",
            "reason": f"Required pollutant features are missing: {', '.join(missing_features)}.",
        }

    working = df.copy().reset_index(drop=True)
    label_source = "AQI >= 201 exceedance"
    if "documented_event" in working.columns and working["documented_event"].notna().any():
        raw_labels = working["documented_event"].astype(str).str.strip().str.lower()
        positive = {"1", "true", "yes", "event", "anomaly", "exceedance"}
        negative = {"0", "false", "no", "normal", "non-event", "none"}
        labels = pd.Series(np.nan, index=working.index, dtype=float)
        labels.loc[raw_labels.isin(positive)] = 1
        labels.loc[raw_labels.isin(negative)] = 0
        label_source = "documented_event column"
    elif "aqi" in working.columns and working["aqi"].notna().any():
        aqi = pd.to_numeric(working["aqi"], errors="coerce")
        labels = (aqi >= exceedance_aqi).where(aqi.notna())
    else:
        return {"status": "unavailable", "reason": "Real data has neither documented events nor AQI values."}

    working["real_anomaly"] = labels
    working["timestamp"] = pd.to_datetime(working["timestamp"], errors="coerce")
    numeric_features = working[pollutant_cols].apply(pd.to_numeric, errors="coerce")
    complete = (
        np.isfinite(numeric_features).all(axis=1)
        & working["real_anomaly"].notna()
        & working["timestamp"].notna()
    )
    working = working.loc[complete].sort_values("timestamp", kind="stable").reset_index(drop=True)
    if len(working) < 48:
        return {"status": "unavailable", "reason": "At least 48 timestamped, fully labelled rows with all pollutant features are required.", "label_source": label_source}

    ordered_times = working["timestamp"].drop_duplicates().sort_values().reset_index(drop=True)
    split_time = ordered_times.iloc[int(len(ordered_times) * 0.70)]
    training = working[working["timestamp"] < split_time]
    testing = working[working["timestamp"] >= split_time]
    if training.empty or testing.empty:
        return {
            "status": "unavailable",
            "reason": "The chronological split did not produce non-empty training and test periods.",
            "label_source": label_source,
        }
    labels = testing["real_anomaly"].astype(int).to_numpy()
    if len(np.unique(labels)) < 2:
        return {
            "status": "unavailable",
            "reason": "The chronological 30% test holdout contains only one label class.",
            "label_source": label_source,
            "training_rows": len(training),
            "test_rows": len(testing),
        }
    model = IsolationForest(
        contamination=contamination,
        random_state=42,
        n_estimators=200,
    )
    model.fit(training[pollutant_cols].astype(float))
    predictions = (model.predict(testing[pollutant_cols].astype(float)) == -1).astype(int)
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    return {
        "status": "ok",
        "label_source": label_source,
        "training_rows": len(training),
        "test_rows": len(testing),
        "test_fraction": len(testing) / len(working),
        "contamination": contamination,
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "confusion_matrix": matrix,
        "confusion_matrix_labels": ["Normal", "Documented/exceedance"],
        "labeled_data": testing.assign(detected_anomaly=predictions),
    }


def anomaly_ablation_study(
    df: pd.DataFrame,
    pollutant_cols: list[str] | None = None,
    contamination_values: tuple[float, ...] = (0.01, 0.05, 0.10),
    estimator_values: tuple[int, ...] = (100, 200),
    anomaly_fraction: float = 0.10,
    spike_multiplier: float = 3.0,
) -> pd.DataFrame:
    """Measure Isolation Forest sensitivity to contamination and tree count.

    Every grid point uses the same deterministic injected labels, so changes in
    precision, recall, and F1 are attributable to the hyperparameters.
    """
    if df is None or df.empty:
        raise ValueError("Ablation requires a non-empty DataFrame.")
    pollutant_cols = pollutant_cols or [col for col in DEFAULT_POLLUTANT_COLUMNS if col in df.columns]
    working = df.copy().reset_index(drop=True)
    rng = np.random.default_rng(42)
    anomaly_count = max(1, int(len(working) * anomaly_fraction))
    indices = np.sort(rng.choice(np.arange(len(working)), size=min(anomaly_count, len(working)), replace=False))
    labels = np.zeros(len(working), dtype=int)
    labels[indices] = 1
    injected = working.copy()
    for column in pollutant_cols:
        baseline = max(float(injected[column].median()), 1.0)
        injected.loc[indices, column] = injected.loc[indices, column].astype(float) + baseline * (spike_multiplier - 1)

    features = injected[pollutant_cols].fillna(0.0).astype(float)
    rows = []
    for contamination in contamination_values:
        for n_estimators in estimator_values:
            model = IsolationForest(contamination=contamination, n_estimators=n_estimators, random_state=42)
            predictions = (model.fit_predict(features) == -1).astype(int)
            rows.append({
                "contamination": contamination,
                "n_estimators": n_estimators,
                "precision": float(precision_score(labels, predictions, zero_division=0)),
                "recall": float(recall_score(labels, predictions, zero_division=0)),
                "f1": float(f1_score(labels, predictions, zero_division=0)),
                "injected_anomalies": int(labels.sum()),
            })
    return pd.DataFrame(rows)
