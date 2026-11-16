"""Operator commands for demo generation, study runs and bundle verification."""

import argparse
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

from .bundle import seal, verify
from .config import Policy, load_policy
from .ingest import acquire, sha256
from .normalize import normalize
from .replay import build_replay, digest, hourly_rows, synthetic_hours


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="Build the deterministic synthetic replay.")
    demo.add_argument("--out", type=Path, required=True)
    study = commands.add_parser("study", help="Evaluate the pinned UCI household dataset.")
    study.add_argument("--config", type=Path, required=True)
    study.add_argument("--archive", type=Path)
    study.add_argument("--out", type=Path, required=True)
    verification = commands.add_parser(
        "verify", help="Verify the manifest, files and table shapes."
    )
    verification.add_argument("--bundle", type=Path, required=True)
    bench = commands.add_parser("benchmark", help="Measure local bundle verification latency.")
    bench.add_argument("--bundle", type=Path, required=True)
    bench.add_argument("--repeats", type=int, default=30)
    return cli


def error(code: int, message: str) -> int:
    print(json.dumps({"status": "error", "exit_code": code, "message": message}), file=sys.stderr)
    return code


def git_revision():
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    return result.stdout.strip() if result.returncode == 0 else None


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    # Avoid OpenMP oversubscription during local CPU training.
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    if args.command == "benchmark" and not 1 <= args.repeats <= 300:
        return error(2, "Repeats must be between 1 and 300.")
    try:
        if args.command == "verify":
            try:
                manifest = verify(args.bundle)
            except (OSError, KeyError, ValueError, TypeError) as exc:
                return error(3, str(exc))
            print(json.dumps({"status": "verified", "run_id": manifest["run_id"]}))
            return 0
        if args.command == "benchmark":
            timings = []
            for _ in range(args.repeats):
                start = time.perf_counter()
                verify(args.bundle)
                timings.append((time.perf_counter() - start) * 1000)
            p95 = sorted(timings)[math.ceil(0.95 * len(timings)) - 1]
            print(json.dumps({"repeats": args.repeats, "bundle_verify_p95_ms": p95}))
            return 0
        synthetic = args.command == "demo"
        try:
            policy = Policy() if synthetic else load_policy(args.config)
        except (ValueError, OSError) as exc:
            return error(2, str(exc))
        if synthetic:
            hourly = synthetic_hours(policy.seed)
            dataset = {"dataset_id": "synthetic-112-days", "seed": policy.seed}
            quality = {"complete_hours": len(hourly), "incomplete_hours": 0}
        else:
            with TemporaryDirectory(prefix="energy-source-") as temp:
                try:
                    raw, dataset = acquire(Path(temp), args.archive)
                except (ValueError, OSError, BadZipFile) as exc:
                    return error(3, str(exc))
                hourly, quality = normalize(raw)
        forecasts, residuals, report = build_replay(hourly, policy, synthetic)
        lock = Path(__file__).resolve().parent.parent / "requirements.lock"
        run_id = seal(
            args.out,
            list(hourly_rows(hourly, dataset["dataset_id"])),
            forecasts,
            residuals,
            report,
            quality,
            {
                "dataset": dataset,
                "config_sha256": digest(asdict(policy)),
                "seed": policy.seed,
                "git_sha": git_revision(),
                "dependency_lock_hash": sha256(lock) if lock.is_file() else None,
            },
        )
        print(json.dumps({"status": "sealed", "run_id": run_id, "selected": report["selected"]}))
        return 0
    except ModuleNotFoundError as exc:
        return error(4, f"Dependency {exc.name} is missing. Install the project requirements.")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return error(4, str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
