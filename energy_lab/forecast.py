"""Causal features, chronological splits, and baseline/candidate selection."""

import math
import statistics
from collections import defaultdict
from itertools import pairwise

from .normalize import HOUR, Hour

HORIZON = 24
LAGS = (1, 2, 3, 24, 48, 168)
WINDOWS = (3, 24, 168)
BASELINES = ("weekly", "daily", "persistence")
BANDS = ((1, 6), (7, 12), (13, 24))


def split_points(hourly: list[Hour]) -> dict[str, tuple[int, int]]:
    first = hourly[0].start
    full_start = (-first.hour) % 24
    full_days = (len(hourly) - full_start) // 24
    boundaries = [full_start + 24 * (full_days * percent // 100) for percent in (60, 75, 85)]
    points = [0, *boundaries, len(hourly)]
    splits = dict(zip(("train", "validation", "calibration", "holdout"), pairwise(points)))
    if any(stop - max(start, 168) < HORIZON for start, stop in splits.values()):
        raise ValueError("There is insufficient data for all four chronological partitions.")
    return splits


def origins(bounds: tuple[int, int]) -> range:
    start, stop = bounds
    return range(max(start, 168), stop - HORIZON + 1)


def feature_history(values: list[float | None], origin: int) -> list[float] | None:
    lagged = [values[origin - lag] for lag in LAGS]
    if all(value is None for value in lagged):
        return None
    features = [math.nan if value is None else value for value in lagged]
    for width in WINDOWS:
        valid = [value for value in values[origin - width : origin] if value is not None]
        if len(valid) == width:
            features.extend((statistics.mean(valid), statistics.pstdev(valid)))
        else:
            features.extend((math.nan, math.nan))
    return features


def feature_rows(hourly: list[Hour], values: list[float | None], origin: int):
    history = feature_history(values, origin)
    if history is None:
        return []
    return [
        [
            *history,
            offset + 1,
            hourly[origin + offset].start.hour,
            hourly[origin + offset].start.weekday(),
        ]
        for offset in range(HORIZON)
    ]


def baseline_predictions(values: list[float | None], origin: int, offset: int) -> dict:
    return {
        "weekly": values[origin + offset - 168],
        "daily": values[origin + offset - 24],
        "persistence": values[origin - 1],
    }


def candidate_predictions(model, hourly, values, origin_indices):
    features, keys = [], []
    for origin in origin_indices:
        for offset, row in enumerate(feature_rows(hourly, values, origin)):
            keys.append((origin, offset))
            features.append(row)
    if not features:
        return {}
    predictions = {}
    for key, prediction in zip(keys, model.predict(features), strict=True):
        value = float(prediction)
        if not math.isfinite(value):
            raise ValueError("Candidate produced a non-finite prediction.")
        predictions[key] = max(0.0, value)
    return predictions


def metrics(values, indices, candidate):
    errors = defaultdict(list)
    support = defaultdict(int)
    observed = 0
    models = (*BASELINES, "candidate") if candidate is not None else BASELINES
    for origin in indices:
        for offset in range(HORIZON):
            actual = values[origin + offset]
            if actual is None:
                continue
            observed += 1
            predictions = baseline_predictions(values, origin, offset)
            if candidate is not None:
                predictions["candidate"] = candidate.get((origin, offset))
            for model, prediction in predictions.items():
                support[model] += prediction is not None
            if any(prediction is None for prediction in predictions.values()):
                continue
            for model, prediction in predictions.items():
                errors[model, offset + 1].append(prediction - actual)
    report = {}
    for model in models:
        model_errors = [errors[model, h] for h in range(1, HORIZON + 1)]
        report[model] = {
            "available": support[model],
            "observed": observed,
            "aggregate": summarize([error for horizon in model_errors for error in horizon]),
            "horizons": {str(h): summarize(item) for h, item in enumerate(model_errors, 1)},
            "bands": {
                f"{start}–{end}": summarize(
                    [error for horizon in model_errors[start - 1 : end] for error in horizon]
                )
                for start, end in BANDS
            },
        }
    return report


def summarize(errors):
    count = len(errors)
    return {
        "count": count,
        "mae_kwh": sum(map(abs, errors)) / count if count else None,
        "rmse_kwh": math.sqrt(sum(error**2 for error in errors) / count) if count else None,
        "bias_kwh": sum(errors) / count if count else None,
    }


def select_model(hourly, values, splits, seed):
    from sklearn.ensemble import HistGradientBoostingRegressor

    train_x, train_y = [], []
    for origin in origins(splits["train"]):
        for offset, row in enumerate(feature_rows(hourly, values, origin)):
            target = values[origin + offset]
            if target is not None:
                train_x.append(row)
                train_y.append(target)
    if not train_y:
        raise ValueError("No eligible training rows.")
    choices = []
    for leaves in (15, 31):
        for rate in (0.05, 0.10):
            model = HistGradientBoostingRegressor(
                max_leaf_nodes=leaves,
                learning_rate=rate,
                max_iter=150,
                early_stopping=False,
                random_state=seed,
            ).fit(train_x, train_y)
            validation_origins = origins(splits["validation"])
            prediction = candidate_predictions(model, hourly, values, validation_origins)
            report = metrics(values, validation_origins, prediction)
            mae = report["candidate"]["aggregate"]["mae_kwh"]
            if mae is None:
                raise ValueError("No shared validation support among forecasting models.")
            choices.append((mae, model, report, {"max_leaf_nodes": leaves, "learning_rate": rate}))
    mae, model, report, params = min(choices, key=lambda item: item[0])
    baseline = min(BASELINES, key=lambda key: report[key]["aggregate"]["mae_kwh"])
    baseline_mae = report[baseline]["aggregate"]["mae_kwh"]
    bands_ok = all(
        report["candidate"]["bands"][band]["mae_kwh"] is not None
        and report["candidate"]["bands"][band]["mae_kwh"] <= item["mae_kwh"] * 1.10
        for band, item in report[baseline]["bands"].items()
    )
    selected = (
        "candidate" if baseline_mae > 0 and mae <= baseline_mae * 0.98 and bands_ok else baseline
    )
    return selected, model, report, params


def delivered_forecasts(hourly, values, indices, selected, candidate=None):
    for origin in indices:
        created = hourly[origin].start
        for offset in range(HORIZON):
            predictions = baseline_predictions(values, origin, offset)
            if candidate is not None:
                predictions["candidate"] = candidate.get((origin, offset))
            model = next(
                (name for name in (selected, *BASELINES) if predictions.get(name) is not None),
                None,
            )
            yield {
                "origin": created,
                "h": offset + 1,
                "target_hour": created + offset * HOUR,
                "predicted_kwh": predictions[model] if model else None,
                "model_id": model,
                "status": "OK" if model else "UNAVAILABLE",
                "fallback": model is not None and model != selected,
            }
