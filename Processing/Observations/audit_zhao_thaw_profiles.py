"""File helpers shared by the Zhao models."""

import csv
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def publish(output_dir, tables, check):
    output_dir.mkdir(parents=True, exist_ok=True)
    names = [*tables, "zhao_profile_checks.json"]
    if any((output_dir / name).exists() for name in names):
        raise FileExistsError("Choose a new output directory for repeated processing")
    with TemporaryDirectory(prefix="zhao-profiles-", dir=output_dir) as stage:
        scratch = Path(stage)
        for name, records in tables.items():
            with (scratch / name).open("x", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(records[0]))
                writer.writeheader()
                writer.writerows(records)
        (scratch / names[-1]).write_text(json.dumps(check, indent=2) + "\n", encoding="utf-8")
        published = []
        try:
            for name in names:
                target = output_dir / name
                os.link(scratch / name, target)
                published.append(target)
        except OSError:
            for target in published:
                if target.exists() and os.path.samefile(target, scratch / target.name):
                    target.unlink()
            raise
