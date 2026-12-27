"""Shared percentile and report helpers for benchmark scripts."""

import json
from pathlib import Path
from typing import Any


def pct(values: list[float], p: float) -> float:
    """Return the p-th percentile (0-100) rounded to 3 decimal places."""
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, round((p / 100.0) * (len(s) - 1))))
    return round(s[idx], 3)


def write_report(filename: str, report: dict[str, Any]) -> None:
    """Write JSON report under benchmarks/results/ and print summary."""
    out_dir = Path("benchmarks/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / filename).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
