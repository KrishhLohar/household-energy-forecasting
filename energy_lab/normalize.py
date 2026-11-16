"""Convert nominal minute power readings into a contiguous hourly energy grid."""

import csv
import math
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

HOUR = timedelta(hours=1)
MINUTE = timedelta(minutes=1)
MAX_HOURS = 40_000
COLUMNS = (
    "Date",
    "Time",
    "Global_active_power",
    "Global_reactive_power",
    "Voltage",
    "Global_intensity",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3",
)


@dataclass(frozen=True)
class Hour:
    start: datetime
    energy_kwh: float | None
    valid_min: int
    missing_min: int = 0
    bad_min: int = 0
    conflict_min: int = 0

    @property
    def quality(self) -> str:
        return "COMPLETE" if self.valid_min == 60 else "INCOMPLETE"


def normalize(path: Path) -> tuple[list[Hour], dict[str, int]]:
    bins: dict[datetime, dict[int, float | str]] = {}
    counts: Counter[str] = Counter()
    start = datetime.max
    end = datetime.min
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = csv.reader(stream, delimiter=";")
        if tuple(next(rows, [])) != COLUMNS:
            raise ValueError("Study text header does not match the UCI schema.")
        for row in rows:
            counts["raw_rows"] += 1
            try:
                if len(row) != len(COLUMNS):
                    raise ValueError
                day, month, year = (int(part) for part in row[0].split("/"))
                hour, minute, second = (int(part) for part in row[1].split(":"))
                if second != 0:
                    raise ValueError
                key = datetime(year, month, day, hour)
                if not 0 <= minute < 60:
                    raise ValueError
            except ValueError:
                counts["invalid_rows"] += 1
                continue
            counts["parsed_rows"] += 1
            start, end = min(start, key), max(end, key)
            if end - start >= MAX_HOURS * HOUR:
                raise ValueError("Study time range exceeds the hourly grid limit.")
            reading = parse_power(row[2])
            readings = bins.setdefault(key, {})
            if minute in readings:
                if reading == readings[minute]:
                    counts["duplicate_rows"] += 1
                else:
                    counts["conflict_rows"] += 1
                    readings[minute] = "conflict"
            else:
                readings[minute] = reading
    hourly = []
    cursor = start
    while cursor <= end:
        readings = bins.pop(cursor, {})
        values = [reading for reading in readings.values() if isinstance(reading, float)]
        valid = len(values)
        bad = sum(reading == "bad" for reading in readings.values())
        conflict = sum(reading == "conflict" for reading in readings.values())
        energy = math.fsum(values) / 60 if valid == 60 else None
        hourly.append(Hour(cursor, energy, valid, 60 - valid - bad - conflict, bad, conflict))
        cursor += HOUR
    counts["complete_hours"] = sum(hour.energy_kwh is not None for hour in hourly)
    counts["incomplete_hours"] = len(hourly) - counts["complete_hours"]
    if counts["complete_hours"] == 0:
        raise ValueError("Study contains no complete usable hours.")
    return hourly, dict(counts)


def parse_power(value: str) -> float | str:
    if value.strip() in ("", "?"):
        return "missing"
    try:
        power = float(value)
    except ValueError:
        return "bad"
    return power if math.isfinite(power) and power >= 0 else "bad"
