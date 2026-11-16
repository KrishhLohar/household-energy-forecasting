"""Frozen study policy and validation of operator inputs."""

import math
import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Policy:
    schema_version: int = 1
    seed: int = 42
    minimum_threshold_kwh: float = 0.1
    calibration_quantile: float = 0.99
    minimum_calibration_samples: int = 30


def load_policy(path: Path) -> Policy:
    with path.open("rb") as stream:
        values = tomllib.load(stream)
    if values.keys() != Policy.__dataclass_fields__.keys():
        raise ValueError("Configuration must contain exactly the five study policy keys.")
    for key in ("schema_version", "seed", "minimum_calibration_samples"):
        if type(values[key]) is not int:
            raise ValueError(f"{key} must be an integer.")
    for key in ("minimum_threshold_kwh", "calibration_quantile"):
        value = values[key]
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"{key} must be finite and numeric.")
    policy = Policy(**values)
    if (
        policy.schema_version != 1
        or not 0 <= policy.seed < 2**32
        or policy.minimum_threshold_kwh < 0
        or not 0 < policy.calibration_quantile < 1
        or policy.minimum_calibration_samples < 1
    ):
        raise ValueError("Unsupported policy version or value outside its supported range.")
    return policy
