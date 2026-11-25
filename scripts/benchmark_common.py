"""Shared helpers for offline benchmarks. Reports contain aggregates only."""
import csv
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "output/benchmark_results.json"


def csv_rows(path, required):
    csv.field_size_limit(16 * 1024 * 1024)
    with Path(path).open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        missing = set(required) - set(reader.fieldnames or ())
        if missing:
            raise ValueError("Missing CSV columns: " + ", ".join(sorted(missing)))
        for row in reader:
            yield {key: (row[key] or "") for key in required}


def write_report(path, key, result):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    report = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    report[key] = result
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        staged = Path(tmp.name)
        json.dump(report, tmp, indent=2, allow_nan=False)
        tmp.write("\n")
    try:
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)
