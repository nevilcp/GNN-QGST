"""Read and write recorded experiment artifacts."""

import csv
import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile


def read_json(path):
    """Read and decode a JSON artifact from the given path."""
    return json.loads(path.read_text(encoding="utf-8"))


@contextmanager
def atomic_path(path):
    """Provide a private temporary path and publish it after a successful write."""
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}-", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        yield temporary
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def sha256(path):
    """Hash an artifact without reading it all into memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    """Write finite JSON values and replace the destination after serialization."""
    with atomic_path(path) as temporary:
        temporary.write_text(json.dumps(value, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    """Write nonempty rows using the first row's keys as the column order."""
    with atomic_path(path) as temporary, temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_benchmark(run, benchmark):
    """Export a benchmark as JSON and as one CSV row per variant."""
    json_path = run / "benchmark.json"
    csv_path = run / "benchmark.csv"
    write_json(json_path, benchmark)
    write_csv(csv_path, [{"variant": name, **metrics} for name, metrics in benchmark["summary"].items()])
    return json_path, csv_path
