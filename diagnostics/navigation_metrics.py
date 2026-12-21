"""Navigation metrics and JSON experiment report generator."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List


@dataclass
class TrialReport:
    trial_id: int
    success: bool
    time_taken_s: float
    crossings_completed: int
    final_state: str


def save_report(reports: List[TrialReport], output_path: str | Path) -> dict:
    total = len(reports)
    wins = sum(1 for r in reports if r.success)
    data = {
        "total_trials": total,
        "success_count": wins,
        "success_rate": round(wins / max(1, total), 4),
        "avg_time_s": round(sum(r.time_taken_s for r in reports) / max(1, total), 2),
        "trials": [asdict(r) for r in reports],
    }
    Path(output_path).write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data
