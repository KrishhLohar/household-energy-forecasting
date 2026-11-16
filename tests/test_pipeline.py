"""Offline contract checks, with Parquet integration when dependencies are present."""

import csv
import random
import unittest
from dataclasses import replace
from datetime import datetime
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

from energy_lab.__main__ import main
from energy_lab.bundle import validate_rows, verify
from energy_lab.config import Policy, load_policy
from energy_lab.detect import calibrate, score
from energy_lab.forecast import baseline_predictions, feature_history, origins, split_points
from energy_lab.ingest import MEMBER, acquire, sha256
from energy_lab.normalize import COLUMNS, HOUR, Hour, normalize
from energy_lab.replay import build_replay, hourly_rows


def sample():
    random_values = random.Random(42)
    start = datetime(2024, 1, 1)
    return [
        Hour(start + i * HOUR, 0.5 + random_values.random() * 0.04, 60) for i in range(112 * 24)
    ]


class PipelineTest(unittest.TestCase):
    def test_bootstrap_config_and_cli(self):
        self.assertEqual(load_policy(Path("config/study.toml")), Policy())
        self.assertEqual(main(["benchmark", "--bundle", ".", "--repeats", "0"]), 2)
        with TemporaryDirectory() as temp:
            bad = Path(temp) / "bad.toml"
            bad.write_text(
                Path("config/study.toml").read_text().replace("seed = 42", "seed = true")
            )
            with self.assertRaisesRegex(ValueError, "seed must be an integer"):
                load_policy(bad)

    def test_acquisition_checks_digest_and_member(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            archive = root / "input.zip"
            with ZipFile(archive, "w") as bundle:
                bundle.writestr(MEMBER, "fixture")
            stage = root / "stage"
            stage.mkdir()
            with self.assertRaisesRegex(ValueError, "checksum"):
                acquire(stage, archive)
            self.assertFalse((stage / MEMBER).exists())
            (stage / "source.zip").unlink()
            with patch("energy_lab.ingest.ARCHIVE_SHA256", sha256(archive)):
                raw, dataset = acquire(stage, archive)
            self.assertEqual(dataset["text_sha256"], sha256(raw))
            with ZipFile(archive, "w") as bundle:
                bundle.writestr(f"../{MEMBER}", "fixture")
            second = root / "rejected"
            second.mkdir()
            with patch("energy_lab.ingest.ARCHIVE_SHA256", sha256(archive)):
                with self.assertRaisesRegex(ValueError, "expected text member"):
                    acquire(second, archive)
            self.assertFalse((second / MEMBER).exists())

    def test_hourly_conversion_explicit_gaps_and_conflicts(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / MEMBER
            with path.open("w", newline="") as stream:
                writer = csv.writer(stream, delimiter=";")
                writer.writerow(COLUMNS)
                for minute in range(60):
                    writer.writerow(["1/1/2024", f"00:{minute:02d}:00", "1.5", *[""] * 6])
                writer.writerow(["1/1/2024", "00:00:00", "1.5", *[""] * 6])
                writer.writerow(["1/1/2024", "02:00:00", "1.5", *[""] * 6])
                writer.writerow(["1/1/2024", "02:00:00", "2.5", *[""] * 6])
                writer.writerow(["1/1/2024", "02:01:00", "-1", *[""] * 6])
            hourly, report = normalize(path)
        self.assertEqual([hour.energy_kwh for hour in hourly], [1.5, None, None])
        self.assertEqual(hourly[1].missing_min, 60)
        self.assertEqual((hourly[2].conflict_min, hourly[2].bad_min), (1, 1))
        self.assertEqual(report["duplicate_rows"], 1)
        self.assertEqual(report["conflict_rows"], 1)

    def test_causal_features_and_baselines_ignore_future_changes(self):
        values = [hour.energy_kwh for hour in sample()]
        origin = 200
        expected = feature_history(values, origin)
        baselines = baseline_predictions(values, origin, 23)
        values[origin:] = [1000.0] * (len(values) - origin)
        self.assertEqual(feature_history(values, origin), expected)
        self.assertEqual(baseline_predictions(values, origin, 23), baselines)
        self.assertEqual(baselines["daily"], values[origin - 1])

    def test_forecast_split_origins_have_all_24_targets_in_partition(self):
        hourly = sample()
        splits = split_points(hourly)
        self.assertEqual(splits["holdout"], (95 * 24, 112 * 24))
        for name, bounds in splits.items():
            with self.subTest(split=name):
                first, last = origins(bounds)[0], origins(bounds)[-1]
                self.assertGreaterEqual(first, max(168, bounds[0]))
                self.assertEqual(last + 23, bounds[1] - 1)

    def test_alert_quality_precedence_and_signed_residuals(self):
        hours = sample()[:36]
        forecasts = [{"origin": hour.start, "predicted_kwh": 0.5} for hour in hours]
        thresholds = calibrate(hours, forecasts, Policy())
        self.assertEqual(thresholds[0], 0.1)
        self.assertEqual(
            score(replace(hours[0], energy_kwh=0.7), forecasts[0], thresholds)["alert_type"], "HIGH"
        )
        self.assertEqual(
            score(replace(hours[0], energy_kwh=0.3), forecasts[0], thresholds)["alert_type"], "LOW"
        )
        self.assertEqual(
            score(replace(hours[0], energy_kwh=None), None, thresholds)["alert_type"], "QUALITY"
        )
        self.assertEqual(score(hours[0], None, thresholds)["alert_type"], "UNSCORED")

    def test_replay_contract_and_synthetic_holdout(self):
        hourly = sample()
        forecasts, residuals, report = build_replay(hourly, Policy(), synthetic=True)
        validate_rows(list(hourly_rows(hourly, "test")), forecasts, residuals)
        self.assertEqual(report["scenarios"]["isolated_spikes"]["fixed_forecast"]["hits"], 12)
        self.assertEqual(report["scenarios"]["dropouts"]["quality_flags"], 2)
        self.assertEqual(report["holdout_alert_counts"].get("QUALITY", 0), 0)
        self.assertEqual(
            report["holdout"]["weekly"]["aggregate"]["count"],
            report["holdout"]["daily"]["aggregate"]["count"],
        )

    @unittest.skipUnless(find_spec("numpy") and find_spec("pyarrow"), "NumPy/PyArrow unavailable")
    def test_demo_sealing_is_idempotent_and_rejects_tampering(self):
        with TemporaryDirectory() as temp:
            output = Path(temp) / "demo"
            self.assertEqual(main(["demo", "--out", str(output)]), 0)
            run_id = verify(output)["run_id"]
            self.assertEqual(main(["demo", "--out", str(output)]), 0)
            self.assertEqual(verify(output)["run_id"], run_id)
            (output / "quality.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "file size|digest"):
                verify(output)
