"""Small resume guard shared by the Clipy example launchers."""

from __future__ import annotations

import json
from pathlib import Path


def converged_summary_path(result_root: Path) -> Path | None:
    """Return the summary path only when it records a converged run."""

    summary_path = Path(f"{result_root}_summary.json")
    if not summary_path.is_file():
        return None

    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None

    if summary.get("convergence", {}).get("converged") is True:
        return summary_path
    return None
