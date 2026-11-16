"""Local Streamlit viewer for a verified historical replay bundle."""

import json
import os
from datetime import datetime, time, timedelta
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
from pyarrow import parquet as pq

from energy_lab.bundle import verify

st.set_page_config(page_title="Household energy replay", page_icon="⚡", layout="wide")
st.title("Household energy replay")

bundle = Path(os.environ.get("ENERGY_BUNDLE", "artifacts/demo"))
try:
    manifest = verify(bundle)
    report = json.loads((bundle / "metrics.json").read_text())
    hourly_file = bundle / "hourly.parquet"
    forecast_file = bundle / "forecasts.parquet"
    residual_file = bundle / "residuals.parquet"
    origin_window = pq.read_table(forecast_file, columns=["origin"]).to_pandas()["origin"]
    first_day, last_day = origin_window.iloc[0].date(), origin_window.iloc[-1].date()
except (OSError, ValueError, KeyError, TypeError) as exc:
    st.error(f"The replay bundle could not be opened. {exc}")
    st.code("python -m energy_lab demo --out artifacts/demo")
    st.stop()

synthetic = manifest["dataset"]["dataset_id"].startswith("synthetic-")
source = "Synthetic demo" if synthetic else "UCI historical study"
st.caption(f"{source} · Nominal local calendar · Run {manifest['run_id'][:12]}")

forecast_tab, alert_tab, evaluation_tab = st.tabs(
    ["Recorded forecast", "Alert review", "Evaluation"]
)
with forecast_tab:
    day = st.date_input("Forecast date", last_day, min_value=first_day, max_value=last_day)
    available = origin_window[origin_window.dt.date == day].drop_duplicates()
    if available.empty:
        st.info("This date has no recorded forecast origins.")
    else:
        origin = st.selectbox(
            "Forecast origin", available.tolist(), format_func=lambda value: value.strftime("%H:%M")
        )
        predictions = pq.read_table(
            forecast_file, filters=[("origin", "=", origin.to_pydatetime())]
        ).to_pandas()
        observed = pq.read_table(
            hourly_file,
            columns=["hour_start", "energy_kwh", "quality"],
            filters=[
                ("hour_start", ">=", origin.to_pydatetime()),
                ("hour_start", "<", (origin + timedelta(hours=24)).to_pydatetime()),
            ],
        ).to_pandas()
        view = predictions.merge(observed, left_on="target_hour", right_on="hour_start")
        chart_data = view[["target_hour", "predicted_kwh", "energy_kwh"]].rename(
            columns={"predicted_kwh": "Forecast", "energy_kwh": "Recorded"}
        )
        series = []
        for label in ("Forecast", "Recorded"):
            segment = chart_data[label].isna().cumsum()
            series.append(
                pd.DataFrame(
                    {
                        "target_hour": chart_data["target_hour"],
                        "energy": chart_data[label],
                        "series": label,
                        "segment": segment,
                    }
                ).dropna(subset=["energy"])
            )
        chart = (
            alt.Chart(pd.concat(series))
            .mark_line(point=True)
            .encode(
                x=alt.X("target_hour:T", title="Target hour"),
                y=alt.Y("energy:Q", title="Energy (kWh)"),
                color=alt.Color(
                    "series:N",
                    title=None,
                    scale=alt.Scale(domain=["Forecast", "Recorded"], range=["#007962", "#405775"]),
                ),
                detail="segment:N",
                tooltip=["target_hour:T", "series:N", alt.Tooltip("energy:Q", format=".3f")],
            )
        )
        columns = st.columns(3)
        columns[0].metric("Selected policy", report["selected"])
        columns[1].metric("Forecast hours available", f"{view['predicted_kwh'].count()} / 24")
        columns[2].metric("Complete observed hours", f"{view['energy_kwh'].count()} / 24")
        st.altair_chart(chart)
        st.dataframe(
            view[
                ["target_hour", "h", "predicted_kwh", "energy_kwh", "quality", "model_id", "status"]
            ].rename(
                columns={
                    "target_hour": "Target hour",
                    "h": "Horizon",
                    "predicted_kwh": "Forecast (kWh)",
                    "energy_kwh": "Recorded (kWh)",
                    "quality": "Data quality",
                    "model_id": "Policy",
                    "status": "Forecast status",
                }
            ),
            hide_index=True,
        )

with alert_tab:
    st.caption(
        "Usage flags identify readings for review. Data-quality flags identify incomplete hours."
    )
    last_residual_day = last_day + timedelta(days=1)
    end = st.date_input(
        "Review through", last_day, min_value=first_day, max_value=last_residual_day
    )
    days = st.slider("Days to review", 1, 31, 7)
    statuses = st.multiselect(
        "Alert state",
        ["HIGH", "LOW", "QUALITY", "UNSCORED", "NONE"],
        default=["HIGH", "LOW", "QUALITY", "UNSCORED"],
    )
    end_time = datetime.combine(end + timedelta(days=1), time.min)
    alerts = pq.read_table(
        residual_file,
        filters=[
            ("target_hour", ">=", end_time - timedelta(days=days)),
            ("target_hour", "<", end_time),
        ],
    ).to_pandas()
    alerts = alerts[alerts["alert_type"].isin(statuses)]
    if alerts.empty:
        st.info("No records match the selected alert states and dates.")
    else:
        st.dataframe(alerts, hide_index=True)
        hour = st.selectbox("Inspect a reading", alerts["target_hour"].tolist())
        row = alerts.loc[alerts["target_hour"] == hour].iloc[0]
        reasons = {
            "ABOVE_THRESHOLD": "Recorded use exceeded the forecast by more than the threshold.",
            "BELOW_THRESHOLD": "Recorded use fell below the forecast by more than the threshold.",
            "INCOMPLETE_HOUR": "The hour did not contain 60 valid minute readings.",
            "NO_FORECAST": "A matching hour-one forecast was unavailable.",
            "INSUFFICIENT_CALIBRATION": "Too few calibration residuals were available.",
            "WITHIN_THRESHOLD": "The deviation was within the calibrated threshold.",
        }
        st.write(reasons[row["reason_code"]])
        if pd.notna(row["residual_kwh"]):
            st.write(
                f"Recorded {row['actual_kwh']:.3f} kWh, forecast {row['predicted_kwh']:.3f} kWh, "
                f"difference {row['residual_kwh']:+.3f} kWh. "
                f"Threshold {row['threshold_kwh']:.3f} kWh ({row['calibration_id']})."
            )
    if synthetic:
        with st.expander("Injected alert examples"):
            st.dataframe(report.get("scenario_examples", []), hide_index=True)

with evaluation_tab:
    st.subheader("Chronological splits")
    st.dataframe(pd.DataFrame.from_dict(report["splits"], orient="index"))
    split = st.radio("Metric partition", ["holdout", "validation"], horizontal=True)
    records = []
    for model, metrics in report[split].items():
        for horizon, values in metrics["horizons"].items():
            records.append({"model": model, "horizon": int(horizon), **values})
    st.subheader("Forecast error on shared observations")
    st.dataframe(records, hide_index=True)
    if synthetic:
        st.subheader("Detection on simulated scenarios")
        scenarios = report["scenarios"]
        cases = []
        for label in ("isolated_spikes", "sustained_high"):
            for method in ("fixed_forecast", "causal_replay"):
                cases.append({"scenario": label, "method": method, **scenarios[label][method]})
        cases.append({"scenario": "clean_control_false_alerts", **scenarios["clean_control"]})
        st.dataframe(cases, hide_index=True)
        st.caption("Injected cases measure detection on this synthetic recipe.")
    else:
        st.caption("UCI records one household. Usage flags have no ground-truth fault labels.")
    with st.expander("Source and run fingerprints"):
        st.json(manifest)
