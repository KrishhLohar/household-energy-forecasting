"""Verify the pinned public archive before opening the expected member."""

import hashlib
import shutil
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

URL = "https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip"
ARCHIVE_SHA256 = "9f84b46ade8a2d8e1286ec4b2b6c2987a45a755c59f263be3b3b3d10dfbda3ff"
MEMBER = "household_power_consumption.txt"
MAX_ARCHIVE_BYTES = 64 * 1024**2
MAX_MEMBER_BYTES = 256 * 1024**2


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def acquire(directory: Path, archive: Path | None) -> tuple[Path, dict]:
    staged = directory / "source.zip"
    source = archive.open("rb") if archive else urlopen(URL, timeout=30)
    with source, staged.open("xb") as destination:
        remaining = MAX_ARCHIVE_BYTES
        while chunk := source.read(min(1024**2, remaining + 1)):
            remaining -= len(chunk)
            if remaining < 0:
                raise ValueError("Study archive exceeds its size limit.")
            destination.write(chunk)
    if sha256(staged) != ARCHIVE_SHA256:
        raise ValueError("Study archive checksum does not match the pinned UCI source.")
    raw = directory / MEMBER
    with ZipFile(staged) as bundle:
        members = bundle.infolist()
        if len(members) != 1 or members[0].filename != MEMBER:
            raise ValueError("Study archive must contain exactly the expected text member.")
        if members[0].file_size > MAX_MEMBER_BYTES or members[0].is_dir():
            raise ValueError("Invalid study archive member size or type.")
        with bundle.open(members[0]) as source, raw.open("xb") as destination:
            shutil.copyfileobj(source, destination, length=1024**2)
    return raw, {
        "dataset_id": "uci-235",
        "provider": "UCI Machine Learning Repository",
        "url": URL,
        "archive_sha256": ARCHIVE_SHA256,
        "text_sha256": sha256(raw),
        "attribution": "Georges Hebrail and Alice Berard, DOI 10.24432/C58K54",
        "license": "CC BY 4.0",
        "parser_version": 1,
    }
