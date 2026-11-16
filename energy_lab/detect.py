"""Score hour-one residuals using thresholds fitted only on calibration hours."""

import math
from collections import defaultdict

from .config import Policy
from .normalize import Hour


def calibrate(hourly, forecasts, policy: Policy):
    buckets = defaultdict(list)
    for hour, forecast in zip(hourly, forecasts, strict=True):
        actual = hour.energy_kwh
        expected = forecast["predicted_kwh"]
        if actual is not None and expected is not None:
            buckets[hour.start.hour].append(abs(actual - expected))
    complete = [value for bucket in buckets.values() for value in bucket]

    def threshold(sample):
        if len(sample) < policy.minimum_calibration_samples:
            return None
        rank = math.ceil(policy.calibration_quantile * len(sample))
        return max(policy.minimum_threshold_kwh, sorted(sample)[rank - 1])

    global_threshold = threshold(complete)
    by_hour = {hour: threshold(buckets[hour]) for hour in range(24)}
    return global_threshold, by_hour


def score(hour: Hour, forecast: dict | None, calibration: tuple) -> dict:
    actual = hour.energy_kwh
    expected = forecast["predicted_kwh"] if forecast else None
    global_threshold, by_hour = calibration
    threshold = by_hour[hour.start.hour]
    calibration_id = f"hour-{hour.start.hour:02d}"
    if threshold is None:
        threshold = global_threshold
        calibration_id = "global" if threshold is not None else None
    delta = None
    if actual is None:
        status, reason = "QUALITY", "INCOMPLETE_HOUR"
    elif expected is None:
        status, reason = "UNSCORED", "NO_FORECAST"
    elif threshold is None:
        status, reason = "UNSCORED", "INSUFFICIENT_CALIBRATION"
    else:
        delta = actual - expected
        if delta > threshold:
            status, reason = "HIGH", "ABOVE_THRESHOLD"
        elif delta < -threshold:
            status, reason = "LOW", "BELOW_THRESHOLD"
        else:
            status, reason = "NONE", "WITHIN_THRESHOLD"
    return {
        "target_hour": hour.start,
        "forecast_origin": forecast["origin"] if expected is not None else None,
        "h": 1,
        "actual_kwh": actual,
        "predicted_kwh": expected,
        "residual_kwh": delta,
        "threshold_kwh": threshold,
        "calibration_id": calibration_id,
        "alert_type": status,
        "reason_code": reason,
    }
