"""Write and verify immutable replay bundles."""

import json
import math
import os
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

from .ingest import sha256
from .normalize import HOUR
from .replay import digest

FILES = ("hourly.parquet", "forecasts.parquet", "residuals.parquet", "metrics.json", "quality.json")
COLUMNS = {
    "hourly": (
        "hour_start",
        "energy_kwh",
        "valid_min",
        "missing_min",
        "bad_min",
        "conflict_min",
        "quality",
        "dataset_id",
    ),
    "forecasts": ("origin", "h", "target_hour", "predicted_kwh", "model_id", "status", "fallback"),
    "residuals": (
        "target_hour",
        "forecast_origin",
        "h",
        "actual_kwh",
        "predicted_kwh",
        "residual_kwh",
        "threshold_kwh",
        "calibration_id",
        "alert_type",
        "reason_code",
    ),
}
LIMIT = 128 * 1024**2


def schema_for(name: str):
    import pyarrow as pa

    columns = {
        "hourly": (
            pa.timestamp("us"),
            pa.float64(),
            pa.int16(),
            pa.int16(),
            pa.int16(),
            pa.int16(),
            pa.string(),
            pa.string(),
        ),
        "forecasts": (
            pa.timestamp("us"),
            pa.uint8(),
            pa.timestamp("us"),
            pa.float64(),
            pa.string(),
            pa.string(),
            pa.bool_(),
        ),
        "residuals": (
            pa.timestamp("us"),
            pa.timestamp("us"),
            pa.uint8(),
            pa.float64(),
            pa.float64(),
            pa.float64(),
            pa.float64(),
            pa.string(),
            pa.string(),
            pa.string(),
        ),
    }
    return pa.schema(zip(COLUMNS[name], columns[name], strict=True))


def write_json(path: Path, payload):
    path.write_text(json.dumps(payload, sort_keys=True, default=str, allow_nan=False) + "\n")


def verify(root: Path) -> dict:
    from pyarrow import parquet as pq

    if root.is_symlink() or not root.is_dir():
        raise ValueError("Bundle must be a regular directory.")
    if {path.name for path in root.iterdir()} != {*FILES, "manifest.json"}:
        raise ValueError("Bundle file inventory does not match schema 1.")
    manifest_path = root / "manifest.json"
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise ValueError("Invalid bundle manifest path.")
    if manifest_path.stat().st_size > 64 * 1024:
        raise ValueError("Bundle manifest exceeds its size limit.")
    manifest = json.loads(manifest_path.read_text())
    if manifest["schema_version"] != 1 or set(manifest["files"]) != set(FILES):
        raise ValueError("Unsupported bundle version or invalid manifest inventory.")
    if manifest["run_id"] != digest(
        {key: value for key, value in manifest.items() if key != "run_id"}
    ):
        raise ValueError("Bundle manifest does not match its run ID.")
    for name in FILES:
        path = root / name
        recorded = manifest["files"][name]
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Invalid bundle file: {name}")
        if not 0 < path.stat().st_size == recorded["size"] <= LIMIT:
            raise ValueError(f"Invalid file size: {name}")
        if sha256(path) != recorded["sha256"]:
            raise ValueError(f"Invalid file digest: {name}")
    for name in COLUMNS:
        parquet = pq.ParquetFile(root / f"{name}.parquet")
        limit = 960_000 if name == "forecasts" else 40_000
        if parquet.schema_arrow != schema_for(name) or not 0 < parquet.metadata.num_rows <= limit:
            raise ValueError(f"Invalid Parquet schema or row count: {name}")
    return manifest


def validate_rows(hourly, forecasts, residuals):
    starts = {row["hour_start"] for row in hourly}
    if len(starts) != len(hourly) or any(
        b["hour_start"] - a["hour_start"] != HOUR for a, b in pairwise(hourly)
    ):
        raise ValueError("Hourly grid is not contiguous and unique.")
    for row in hourly:
        counts = [row[name] for name in ("valid_min", "missing_min", "bad_min", "conflict_min")]
        energy = row["energy_kwh"]
        complete = row["valid_min"] == 60
        if (
            sum(counts) != 60
            or any(count < 0 for count in counts)
            or (energy is not None) != complete
            or row["quality"] != ("COMPLETE" if complete else "INCOMPLETE")
            or (energy is not None and (not math.isfinite(energy) or energy < 0))
        ):
            raise ValueError("Hourly energy does not match its quality counts.")
    for index in range(0, len(forecasts), 24):
        group = forecasts[index : index + 24]
        origin = group[0]["origin"]
        if len(group) != 24 or index and forecasts[index - 24]["origin"] >= origin:
            raise ValueError("Invalid forecast key ordering.")
        for horizon, row in enumerate(group, 1):
            prediction = row["predicted_kwh"]
            if (
                row["h"] != horizon
                or row["origin"] != origin
                or row["target_hour"] != origin + (horizon - 1) * HOUR
                or row["target_hour"] not in starts
                or row["status"] != ("UNAVAILABLE" if prediction is None else "OK")
                or (prediction is not None and (not math.isfinite(prediction) or prediction < 0))
            ):
                raise ValueError("Forecast violates its horizon or availability contract.")
    first_horizon = {row["origin"]: row["predicted_kwh"] for row in forecasts[::24]}
    if len({row["target_hour"] for row in residuals}) != len(residuals):
        raise ValueError("Residual keys are not unique.")
    for row in residuals:
        target = row["target_hour"]
        if target not in starts or (
            row["forecast_origin"] is not None
            and (
                row["forecast_origin"] != target
                or first_horizon.get(target) != row["predicted_kwh"]
            )
        ):
            raise ValueError("Residual does not match the hourly grid and prior forecast.")


def seal(out: Path, hourly, forecasts, residuals, metrics, quality, provenance):
    import pyarrow as pa
    from pyarrow import parquet as pq

    validate_rows(hourly, forecasts, residuals)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".energy-stage-", dir=out.parent) as temp:
        stage = Path(temp) / "bundle"
        stage.mkdir()
        tables = {"hourly": hourly, "forecasts": forecasts, "residuals": residuals}
        for name, rows in tables.items():
            table = pa.Table.from_pylist(rows, schema=schema_for(name))
            pq.write_table(table, stage / f"{name}.parquet")
        write_json(stage / "metrics.json", metrics)
        write_json(stage / "quality.json", quality)
        manifest = {
            **provenance,
            "schema_version": 1,
            "files": {
                name: {"size": (stage / name).stat().st_size, "sha256": sha256(stage / name)}
                for name in FILES
            },
        }
        manifest["run_id"] = digest(manifest)
        write_json(stage / "manifest.json", manifest)
        verify(stage)
        if os.path.lexists(out):
            if verify(out)["run_id"] != manifest["run_id"]:
                raise ValueError("Output already contains a different sealed run.")
        else:
            stage.rename(out)
    return manifest["run_id"]
