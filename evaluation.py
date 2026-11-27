from __future__ import annotations

import platform
from pathlib import Path
from importlib.metadata import version

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({"font.family": "serif", "font.size": 8})

from anomaly import DEFAULT_POLLUTANT_COLUMNS, anomaly_ablation_study, evaluate_real_anomalies, evaluate_synthetic_anomalies
from correlation_analysis import analyze_pollution_correlations
from data_ingest import DATA_GOV_RESOURCE_ID, CITY_LOCATIONS, fetch_cpcb_realtime, generate_synthetic_air_quality, get_data_gov_api_key, load_cpcb_historical_data
from forecasting import evaluate_forecast_models

OUTPUT_DIR = Path(__file__).resolve().parent / "evaluation_outputs"
POLLUTANTS = DEFAULT_POLLUTANT_COLUMNS
SYNTHETIC_EVALUATION_END = pd.Timestamp("2026-10-23 19:00:00")
FORECAST_INITIAL = "168 hours"
FORECAST_PERIOD = "72 hours"
FORECAST_HORIZON = "24 hours"
MODEL_ORDER = ["Prophet", "Naive", "ARIMA"]
POLLUTANT_ORDER = ["pm2_5", "pm10", "no2", "so2", "co", "o3"]
POLLUTANT_LABELS = {
    "pm2_5": "PM2.5",
    "pm10": "PM10",
    "no2": "NO₂",
    "so2": "SO2",
    "co": "CO",
    "o3": "O₃",
}
MODEL_COLORS = {"Prophet": "#087f8c", "Naive": "#e9a72f", "ARIMA": "#d95d39"}


def run_evaluation(city: str = "Chennai") -> dict[str, object]:
    """Run synthetic and, when available, CPCB evaluations side by side.

    Keeping the two paths separate prevents controlled injected-spike scores
    from being presented as real-world anomaly performance. An unavailable
    CPCB source is represented explicitly in the result and never replaced by
    synthetic observations.
    """
    if city not in CITY_LOCATIONS:
        raise ValueError(f"Unknown city: {city}")
    data = generate_synthetic_air_quality(
        {city: CITY_LOCATIONS[city]},
        days=14,
        seed=42,
        end_time=SYNTHETIC_EVALUATION_END,
    )
    city_data = data[data["city"] == city].copy()
    forecast = evaluate_forecast_models(
        city_data,
        pollutants=POLLUTANTS,
        initial=FORECAST_INITIAL,
        period=FORECAST_PERIOD,
        horizon=FORECAST_HORIZON,
    )
    anomaly = evaluate_synthetic_anomalies(city_data, pollutant_cols=POLLUTANTS)
    ablation = anomaly_ablation_study(city_data, pollutant_cols=POLLUTANTS)
    realtime = fetch_cpcb_realtime(city=city)
    real_data = realtime["data"] if not realtime["data"].empty else load_cpcb_historical_data(
        stations=[city], api_key=get_data_gov_api_key(), resource_id=DATA_GOV_RESOURCE_ID
    )
    if real_data.empty or len(real_data) < 48:
        real_forecast = {"metrics": pd.DataFrame(), "significance": pd.DataFrame(), "comparisons": {}, "arima_fallbacks": 0, "status": "unavailable"}
    else:
        real_forecast = evaluate_forecast_models(real_data, pollutants=POLLUTANTS)
        real_forecast["status"] = "ok"
    real_anomaly = evaluate_real_anomalies(real_data, pollutant_cols=POLLUTANTS)
    if not real_data.empty and real_anomaly.get("status") == "unavailable":
        real_anomaly["observations_loaded"] = len(real_data)
        real_anomaly["source"] = realtime.get("source", real_data.attrs.get("source", "CPCB"))
    real_correlations = analyze_pollution_correlations(real_data, pollutant_cols=POLLUTANTS)
    comparison = build_comparison_table(forecast, real_forecast, anomaly, real_anomaly)
    return {
        "city": city,
        "data": city_data,
        "forecast": forecast,
        "anomaly": anomaly,
        "ablation": ablation,
        "real_data": real_data,
        "realtime": realtime,
        "real_forecast": real_forecast,
        "real_anomaly": real_anomaly,
        "correlations": real_correlations,
        "comparison": comparison,
    }


def build_comparison_table(
    synthetic_forecast: dict[str, object],
    real_forecast: dict[str, object],
    synthetic_anomaly: dict[str, object],
    real_anomaly: dict[str, object],
) -> pd.DataFrame:
    """Create a wide, paper-friendly synthetic-versus-real metric table."""
    rows: list[dict[str, object]] = []
    real_metrics = real_forecast.get("metrics", pd.DataFrame())
    for dataset, details in (("Synthetic", synthetic_forecast), ("Real CPCB", real_forecast)):
        metrics = details.get("metrics", pd.DataFrame())
        if not isinstance(metrics, pd.DataFrame):
            continue
        for row in metrics.to_dict("records"):
            rows.append({"Task": "Forecast", "Pollutant": row.get("Pollutant"), "Model": row.get("Model"), "Dataset": dataset, "MAE": row.get("MAE"), "RMSE": row.get("RMSE"), "MAPE (%)": row.get("MAPE (%)"), "Precision": np.nan, "Recall": np.nan, "F1": np.nan})
    for dataset, details in (("Synthetic", synthetic_anomaly), ("Real CPCB", real_anomaly)):
        if details.get("status", "ok") == "ok":
            rows.append({"Task": "Anomaly", "Pollutant": "All", "Model": "Isolation Forest", "Dataset": dataset, "MAE": np.nan, "RMSE": np.nan, "MAPE (%)": np.nan, "Precision": details.get("precision"), "Recall": details.get("recall"), "F1": details.get("f1")})
        elif dataset == "Real CPCB" and details.get("observations_loaded", 0):
            rows.append({"Task": "Data availability", "Pollutant": "All", "Model": "Live CPCB observations", "Dataset": dataset, "MAE": np.nan, "RMSE": np.nan, "MAPE (%)": np.nan, "Precision": np.nan, "Recall": np.nan, "F1": np.nan})
    long_table = pd.DataFrame(rows)
    if long_table.empty:
        return pd.DataFrame(columns=["Task", "Pollutant", "Model", "Synthetic MAE", "Synthetic RMSE", "Synthetic MAPE (%)", "Real MAE", "Real RMSE", "Real MAPE (%)", "Synthetic Precision", "Synthetic Recall", "Synthetic F1", "Real Precision", "Real Recall", "Real F1"])
    forecast_rows = long_table[long_table["Task"] == "Forecast"].pivot_table(index=["Task", "Pollutant", "Model"], columns="Dataset", values=["MAE", "RMSE", "MAPE (%)"], aggfunc="first")
    anomaly_rows = long_table[long_table["Task"] == "Anomaly"].pivot_table(index=["Task", "Pollutant", "Model"], columns="Dataset", values=["Precision", "Recall", "F1"], aggfunc="first")
    combined = pd.concat([forecast_rows, anomaly_rows], axis=0).reset_index()
    combined.columns = [" ".join(str(part) for part in column if str(part) not in {"", "None"}).strip() if isinstance(column, tuple) else str(column) for column in combined.columns]
    rename = {
        "MAE Synthetic": "Synthetic MAE", "RMSE Synthetic": "Synthetic RMSE", "MAPE (%) Synthetic": "Synthetic MAPE (%)",
        "MAE Real CPCB": "Real MAE", "RMSE Real CPCB": "Real RMSE", "MAPE (%) Real CPCB": "Real MAPE (%)",
        "Precision Synthetic": "Synthetic Precision", "Recall Synthetic": "Synthetic Recall", "F1 Synthetic": "Synthetic F1",
        "Precision Real CPCB": "Real Precision", "Recall Real CPCB": "Real Recall", "F1 Real CPCB": "Real F1",
    }
    columns = ["Task", "Pollutant", "Model", "Synthetic MAE", "Synthetic RMSE", "Synthetic MAPE (%)", "Real MAE", "Real RMSE", "Real MAPE (%)", "Synthetic Precision", "Synthetic Recall", "Synthetic F1", "Real Precision", "Real Recall", "Real F1"]
    return combined.rename(columns=rename).reindex(columns=columns)


def _plot_fold_comparison(comparison: pd.DataFrame, axis: plt.Axes) -> None:
    for fold_index, (_, fold) in enumerate(
        comparison.groupby("cutoff", sort=True, dropna=False)
    ):
        fold = fold.sort_values("ds")
        axis.plot(
            fold["ds"],
            fold["actual"],
            label="Actual CV observations" if fold_index == 0 else "_nolegend_",
            color="#142f43",
            linewidth=2,
        )
        for column, label, color, linestyle in (
            ("Prophet", "Prophet", "#087f8c", "-"),
            ("Naive", "Naive baseline", "#e9a72f", "--"),
            ("ARIMA", "ARIMA", "#d95d39", ":"),
        ):
            axis.plot(
                fold["ds"],
                fold[column],
                label=label if fold_index == 0 else "_nolegend_",
                color=color,
                linestyle=linestyle,
            )


def _plot_rmse_comparison(metrics_csv: Path, axis: plt.Axes) -> None:
    metrics = pd.read_csv(metrics_csv)
    pivot = metrics.pivot(index="Pollutant", columns="Model", values="RMSE")
    pivot = pivot.reindex(index=POLLUTANT_ORDER, columns=MODEL_ORDER)
    pivot.index = [POLLUTANT_LABELS[pollutant] for pollutant in pivot.index]
    pivot.plot(
        kind="bar",
        ax=axis,
        color=[MODEL_COLORS[model] for model in MODEL_ORDER],
    )


def _write_rmse_latex_table(metrics_csv: Path, output_path: Path) -> None:
    metrics = pd.read_csv(metrics_csv)
    pivot = metrics.pivot(index="Pollutant", columns="Model", values="RMSE")
    pivot = pivot.reindex(index=POLLUTANT_ORDER, columns=MODEL_ORDER)
    lines = [
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"\textbf{Pollutant} & \textbf{Prophet} & \textbf{Naive} & \textbf{ARIMA}\\",
        r"\midrule",
    ]
    for pollutant, values in pivot.iterrows():
        cells = []
        for model in MODEL_ORDER:
            value = values[model]
            formatted = f"{value:.4f}"
            if value == values.min():
                formatted = rf"\textbf{{{formatted}}}"
            cells.append(formatted)
        lines.append(f"{POLLUTANT_LABELS[pollutant]} & " + " & ".join(cells) + r"\\")
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    output_path.write_text("\n".join(lines), encoding="utf-8")


def save_evaluation_outputs(details: dict[str, object]) -> None:
    """Save paper-ready tables and figures with numbered, descriptive filenames."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    forecast = details["forecast"]
    anomaly = details["anomaly"]
    ablation = details["ablation"]
    metrics = forecast["metrics"]
    significance = forecast["significance"]
    metrics.to_csv(OUTPUT_DIR / "evaluation_metrics_full.csv", index=False)
    _write_rmse_latex_table(
        OUTPUT_DIR / "evaluation_metrics_full.csv",
        OUTPUT_DIR / "evaluation_metrics_table.tex",
    )
    details["comparison"].to_csv(OUTPUT_DIR / "synthetic_vs_real_comparison.csv", index=False)
    details["correlations"].to_csv(OUTPUT_DIR / "pollution_traffic_correlations.csv", index=False)
    significance.to_csv(OUTPUT_DIR / "significance_test_results.csv", index=False)
    ablation.to_csv(OUTPUT_DIR / "anomaly_ablation_results.csv", index=False)
    real_data = details.get("real_data", pd.DataFrame())
    real_forecast = details.get("real_forecast", {})
    real_rows = len(real_data) if isinstance(real_data, pd.DataFrame) else 0
    real_correlations = details.get("correlations", pd.DataFrame())
    real_anomaly = details.get("real_anomaly", {})
    correlation_rows = (
        len(real_correlations) if isinstance(real_correlations, pd.DataFrame) else 0
    )
    if real_rows:
        data_availability_note = f"Real CPCB/API rows loaded: {real_rows}.\n"
    else:
        data_availability_note = (
            "No real CPCB/API rows were loaded. Real columns in the comparison are blank, "
            "and the correlation CSV contains headers only; do not interpret either as a "
            "zero-error or zero-correlation result.\n"
        )
    data = details["data"]
    versions = {
        "Python": platform.python_version(),
        "pandas": version("pandas"),
        "NumPy": version("numpy"),
        "Matplotlib": version("matplotlib"),
        "Prophet": version("prophet"),
        "scikit-learn": version("scikit-learn"),
        "statsmodels": version("statsmodels"),
        "SciPy": version("scipy"),
        "Streamlit": version("streamlit"),
    }
    version_summary = ", ".join(f"{package} {package_version}" for package, package_version in versions.items())
    matrix = anomaly["confusion_matrix"]
    tn, fp, fn, tp = (int(matrix[0, 0]), int(matrix[0, 1]), int(matrix[1, 0]), int(matrix[1, 1]))
    notes = [
        "Forecast input is generated synthetic hourly data, not CPCB or monitoring-station observations.\n",
        f"Synthetic generator: {len(data)} hourly rows from {data['timestamp'].min()} through {data['timestamp'].max()}; seed=42; AR(1) residual coefficient=0.75; commute-hour peaks and Sunday reduction enabled.\n",
        "Generator pollutant baselines (PM2.5, PM10, NO2, SO2, CO, O3): 34, 58, 29, 9, 1.1, 42; residual noise scales: 7, 10, 5, 2, 0.25, 8; negative values are clamped at zero.\n",
        f"Rolling-origin forecast configuration: initial={FORECAST_INITIAL}, period={FORECAST_PERIOD}, horizon={FORECAST_HORIZON}; Prophet additive mode with yearly seasonality off and weekly/daily seasonality on.\n",
        "ARIMA configuration: fixed ARIMA(1,0,0) with constant; no order-selection search was performed. Naive baseline repeats the final training observation.\n",
        f"Anomaly evaluation: {int(anomaly['labeled_data']['injected_anomaly'].sum())} synthetic anomalies ({0.10:.0%} target, truncated count); seed=42; selected without replacement; add 2x each pollutant's median to selected values; Isolation Forest contamination=0.10, n_estimators=200, random_state=42.\n",
        "Anomaly labels are injected synthetic spikes, not verified real pollution events.\n",
        f"Synthetic anomaly confusion matrix (TN, FP, FN, TP): {tn}, {fp}, {fn}, {tp}; precision={anomaly['precision']:.4f}, recall={anomaly['recall']:.4f}, F1={anomaly['f1']:.4f}.\n",
        f"Software versions: {version_summary}.\n",
        data_availability_note,
        f"Real forecast evaluation status: {real_forecast.get('status', 'unavailable')}.\n",
        f"Real anomaly evaluation status: {real_anomaly.get('status', 'unavailable')}; label source: {real_anomaly.get('label_source', 'none')}; training rows: {real_anomaly.get('training_rows', 0)}; chronological test rows: {real_anomaly.get('test_rows', 0)}; reason: {real_anomaly.get('reason', 'none')}.\n",
        f"Real pollution-correlation rows: {correlation_rows}.\n",
        f"ARIMA fallback folds: {forecast.get('arima_fallbacks', 0)}\n",
        "A nonzero count means those ARIMA folds use the documented naive fallback and should not be reported as fitted ARIMA results.\n",
        f"Prophet fallback folds: {forecast.get('prophet_fallbacks', 0)}\n",
        "A nonzero count means affected Prophet folds use the last-value fallback; the metrics CSV identifies those folds.\n",
    ]
    (OUTPUT_DIR / "evaluation_notes.txt").write_text("".join(notes), encoding="utf-8")

    comparison = forecast["comparisons"].get("pm2_5")
    if comparison is not None and not comparison.empty:
        comparison = comparison.sort_values(["cutoff", "ds"]).reset_index(drop=True)
        comparison.to_csv(
            OUTPUT_DIR / "forecast_pm25_rolling_comparison.csv",
            index=False,
        )
        fold_count = comparison["cutoff"].nunique()
        with (OUTPUT_DIR / "evaluation_notes.txt").open("a", encoding="utf-8") as notes:
            notes.write(
                f"PM2.5 rolling comparison: {len(comparison)} held-out points across "
                f"{fold_count} chronological folds; duplicate timestamps: "
                f"{int(comparison['ds'].duplicated().sum())}.\n"
                "Figure 1 draws each fold separately. Gaps between 24-hour test windows "
                "are excluded periods between cutoffs, not aligned predictions, and are "
                "intentionally left unconnected.\n"
            )
        fig, ax = plt.subplots(figsize=(11, 5))
        _plot_fold_comparison(comparison, ax)
        ax.set_xlabel("Time")
        ax.set_ylabel("Concentration (µg/m³)")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(
            OUTPUT_DIR / "Figure_1_PM25_rolling_forecast_comparison.png",
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.15,
        )
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    _plot_rmse_comparison(OUTPUT_DIR / "evaluation_metrics_full.csv", ax)
    ax.set_ylabel("RMSE (µg/m³; CO in mg/m³)")
    ax.set_xlabel("Pollutant")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "Figure_2_six_pollutant_RMSE_comparison.png", dpi=300)
    plt.close(fig)

    matrix = anomaly["confusion_matrix"]
    fig, ax = plt.subplots(figsize=(8, 6), constrained_layout=True)
    image = ax.imshow(matrix, cmap="YlGnBu", interpolation="nearest")
    threshold = matrix.max() / 2 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = matrix[row, column]
            ax.text(
                column,
                row,
                str(value),
                ha="center",
                va="center",
                color="white" if value > threshold else "#142f43",
                fontweight="bold",
            )
    ax.set_xticks([0, 1], ["Normal", "Injected anomaly"])
    ax.set_yticks([0, 1], ["Normal", "Injected anomaly"])
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Actual label")
    ax.set_title("Isolation Forest: injected-anomaly confusion matrix")
    fig.colorbar(image, ax=ax, label="Count", shrink=0.82)
    fig.savefig(
        OUTPUT_DIR / "Figure_3_anomaly_confusion_matrix.png",
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.2,
    )
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    for metric, color in (("precision", "#087f8c"), ("recall", "#e9a72f"), ("f1", "#d95d39")):
        grouped = ablation.groupby("contamination")[metric].mean()
        ax.plot(grouped.index, grouped.values, marker="o", label=metric.upper(), color=color)
    ax.set_xlabel("Contamination")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "Figure_4_anomaly_ablation.png", dpi=300)
    plt.close(fig)


def main() -> None:
    details = run_evaluation()
    save_evaluation_outputs(details)
    print("Full forecast metrics")
    print(details["forecast"]["metrics"].round(4).to_string(index=False))
    print("\nSignificance tests")
    print(details["forecast"]["significance"].round(4).to_string(index=False))
    print("\nAnomaly ablation")
    print(details["ablation"].round(4).to_string(index=False))
    print("\nSynthetic vs real comparison")
    print(details["comparison"].round(4).to_string(index=False))
    print(f"\nSaved outputs to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
