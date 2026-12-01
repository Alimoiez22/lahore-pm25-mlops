"""Append-only audit log of registry decisions (JSON lines).

Every registration, comparison, promotion, refusal and retraining proposal adds one
line. Lines are never rewritten.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pm25.meta import git_commit

ACTIONS = {
    "register_challenger",
    "compare",
    "promote",
    "refuse_promotion",
    "retraining_proposal",
    "proposal_approved",
    "proposal_rejected",
}


def record(
    path: Path,
    action: str,
    actor: str,
    model: str,
    details: dict[str, Any],
    when: str | None = None,
) -> dict[str, Any]:
    """Append one event and return it.

    ``when`` is the simulated time of the event in a replay; the real wall-clock time is
    always stored as well.
    """
    if action not in ACTIONS:
        raise ValueError(f"unknown audit action {action!r}")
    if not actor.strip():
        raise ValueError("an audit event needs an actor")
    event = {
        "recorded_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "event_time": when,
        "action": action,
        "actor": actor,
        "model": model,
        "git_commit": git_commit(),
        "details": details,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(event, sort_keys=True, default=str) + "\n")
    return event


def read(path: Path) -> list[dict[str, Any]]:
    """All events, oldest first."""
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]
