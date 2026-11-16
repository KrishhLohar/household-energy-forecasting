"""Build a study or deterministic synthetic replay without consulting future data."""

import hashlib
import json
from collections import Counter
from dataclasses import asdict, replace
from datetime import datetime

from .config import Policy
from .detect import calibrate, score
from .forecast import (
    HORIZON,
    candidate_predictions,
    delivered_forecasts,
    metrics,
    origins,
    select_model,
    split_points,
    summarize,
)
from .normalize import HOUR, Hour


def synthetic_hours(seed: int) -> list[Hour]:
    import numpy as np

    rng = np.random.Generator(np.random.PCG64(seed))
    start = datetime(2024, 1, 1)
    hourly = []
    for index, noise in enumerate(rng.normal(0, 0.035, 112 * 24)):
        clock = start + index * HOUR
        base = 0.65 + 0.25 * np.sin(2 * np.pi * (clock.hour - 7) / 24)
        energy = float(max(0.1, base + 0.10 * (clock.weekday() >= 5) + noise))
        hourly.append(Hour(clock, energy, 60))
    return hourly


def build_replay(hourly: list[Hour], policy: Policy, synthetic: bool):
    values = [hour.energy_kwh for hour in hourly]
    splits = split_points(hourly)
    candidate = None
    parameters = None
    if synthetic:
        selected = "weekly"
        validation = metrics(values, origins(splits["validation"]), None)
    else:
        selected, model, validation, parameters = select_model(hourly, values, splits, policy.seed)
        # Only after selection do we predict against the sealed calibration and holdout ranges.
        first = splits["calibration"][0]
        candidate = candidate_predictions(
            model, hourly, values, range(first, len(hourly) - HORIZON + 1)
        )

    first = splits["calibration"][0]
    forecast_rows = list(
        delivered_forecasts(
            hourly, values, range(first, len(hourly) - HORIZON + 1), selected, candidate
        )
    )
    hour_one = {row["origin"]: row for row in forecast_rows if row["h"] == 1}
    cal_indices = origins(splits["calibration"])
    calibration = calibrate(
        [hourly[i] for i in cal_indices],
        [hour_one[hourly[i].start] for i in cal_indices],
        policy,
    )
    residuals = [score(hour, hour_one.get(hour.start), calibration) for hour in hourly[first:]]
    holdout = splits["holdout"]
    holdout_origins = origins(holdout)
    all_holdout_errors = [
        row["predicted_kwh"] - values[origin + row["h"] - 1]
        for origin in holdout_origins
        for row in forecast_rows[(origin - first) * HORIZON : (origin - first + 1) * HORIZON]
        if row["predicted_kwh"] is not None and values[origin + row["h"] - 1] is not None
    ]
    report = {
        "selected": selected,
        "candidate_parameters": parameters,
        "splits": {
            name: {
                "start": hourly[a].start.isoformat(),
                "end_exclusive": (hourly[b - 1].start + HOUR).isoformat(),
                "hours": b - a,
            }
            for name, (a, b) in splits.items()
        },
        "validation": validation,
        "holdout": metrics(values, holdout_origins, candidate),
        "holdout_delivered_policy": summarize(all_holdout_errors),
        "holdout_alert_counts": dict(
            Counter(
                row["alert_type"]
                for row in residuals
                if row["target_hour"] >= hourly[holdout[0]].start
            )
        ),
        "calibration": {
            "method": "nearest-rank absolute residual quantile",
            "global_threshold_kwh": calibration[0],
            "hour_threshold_kwh": calibration[1],
        },
    }
    if synthetic:
        report["scenarios"], scenario_rows = synthetic_scenarios(
            hourly, values, holdout, hour_one, calibration
        )
        report["scenario_examples"] = list(scenario_rows.values())

    return forecast_rows, residuals, report


def synthetic_scenarios(hourly, values, holdout, hour_one, calibration):
    start, stop = holdout
    midday = [i for i in origins(holdout) if hourly[i].start.hour == 12]
    isolated = {i: 1.0 for i in midday[:12]}
    sustained = {i + offset: 0.7 for i in midday[12:15] for offset in range(3)}
    if len(isolated) != 12 or len(sustained) != 9:
        raise ValueError("Synthetic holdout cannot accommodate the fixed injection recipe.")
    drops = {midday[0] + 4, midday[1] + 4}
    report, display = {}, {}
    clean_rows = [
        score(hourly[i], hour_one.get(hourly[i].start), calibration) for i in range(start, stop)
    ]
    eligible = [row for row in clean_rows if row["alert_type"] in ("NONE", "HIGH", "LOW")]
    false_alerts = sum(row["alert_type"] in ("HIGH", "LOW") for row in eligible)
    report["clean_control"] = proportion(false_alerts, len(eligible))
    for name, injections in (("isolated_spikes", isolated), ("sustained_high", sustained)):
        replay_values = values.copy()
        for i, amount in injections.items():
            replay_values[i] += amount
        fixed_alerts, replay_alerts = set(), set()
        for i in origins(holdout):
            actual = replace(hourly[i], energy_kwh=replay_values[i])
            original = hour_one[actual.start]
            replay = next(delivered_forecasts(hourly, replay_values, [i], "weekly"))
            fixed_result = score(actual, original, calibration)
            replay_result = score(actual, replay, calibration)
            if fixed_result["alert_type"] in ("HIGH", "LOW"):
                fixed_alerts.add(i)
            if replay_result["alert_type"] in ("HIGH", "LOW"):
                replay_alerts.add(i)
            if i in injections:
                if any(
                    row["alert_type"] in ("UNSCORED", "QUALITY")
                    for row in (fixed_result, replay_result)
                ):
                    raise ValueError("A synthetic injection target is ineligible for scoring.")
                display[actual.start] = fixed_result
        labels = set(injections)
        events = (
            [[i] for i in labels]
            if name == "isolated_spikes"
            else [list(range(i, i + 3)) for i in midday[12:15]]
        )
        report[name] = {
            "fixed_forecast": detection_summary(fixed_alerts, labels, events),
            "causal_replay": detection_summary(replay_alerts, labels, events),
            "injections": [
                {"target_hour": hourly[i].start.isoformat(), "delta_kwh": amount}
                for i, amount in injections.items()
            ],
        }
    for i in drops:
        gap = replace(hourly[i], energy_kwh=None, valid_min=0, missing_min=60)
        display[gap.start] = score(gap, hour_one.get(gap.start), calibration)
    report["dropouts"] = {
        "quality_flags": sum(display[hourly[i].start]["alert_type"] == "QUALITY" for i in drops),
        "targets": [hourly[i].start.isoformat() for i in sorted(drops)],
    }
    if (
        report["isolated_spikes"]["fixed_forecast"]["rate"] < 0.80
        or report["clean_control"]["rate"] > 0.05
        or report["dropouts"]["quality_flags"] != len(drops)
    ):
        raise ValueError("Synthetic scenario acceptance gate failed.")
    return report, display


def detection_summary(alerts, labels, events) -> dict:
    hits = len(alerts & labels)
    extra = len(alerts - labels)
    missed = len(labels - alerts)
    return {
        **proportion(hits, len(labels)),
        "false_positives": extra,
        "false_negatives": missed,
        "precision": hits / len(alerts) if alerts else None,
        "f1": 2 * hits / (2 * hits + extra + missed),
        "event_detection": proportion(
            sum(bool(alerts.intersection(event)) for event in events), len(events)
        ),
    }


def proportion(hits: int, total: int) -> dict:
    if not total:
        raise ValueError("Synthetic alert gate has no eligible observations.")
    rate = hits / total
    z = 1.96
    adjustment = 1 + z**2 / total
    center = (rate + z**2 / (2 * total)) / adjustment
    margin = z * (rate * (1 - rate) / total + z**2 / (4 * total**2)) ** 0.5 / adjustment
    return {
        "hits": hits,
        "count": total,
        "rate": rate,
        "wilson_95": [max(0.0, center - margin), min(1.0, center + margin)],
    }


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def hourly_rows(hourly: list[Hour], dataset_id: str):
    for hour in hourly:
        row = asdict(hour)
        row["hour_start"] = row.pop("start")
        yield {**row, "quality": hour.quality, "dataset_id": dataset_id}
