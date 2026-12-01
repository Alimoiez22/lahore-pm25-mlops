"""Run metadata written next to every result: versions, hardware, seed, git commit."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

from pm25.config import REPO_ROOT

_PACKAGES = ["numpy", "pandas", "pyarrow", "scipy", "lightgbm", "mlflow", "fastapi", "pydantic"]


def sha256_file(path: Path) -> str:
    """SHA-256 of a file, read in chunks."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git(args: list[str], cwd: Path) -> str:
    return subprocess.run(  # noqa: S603
        ["git", *args],  # noqa: S607
        cwd=cwd,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def git_commit(repo: Path | None = None) -> str:
    """Current commit hash, with '-dirty' if tracked files have uncommitted changes."""
    cwd = repo or REPO_ROOT
    try:
        head = _git(["rev-parse", "HEAD"], cwd)
        dirty = _git(["status", "--porcelain", "--untracked-files=no"], cwd)
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return head + ("-dirty" if dirty else "")


def _memory_gb() -> float | None:
    """Physical memory in GB, or None when it cannot be read."""
    try:
        sysconf = getattr(os, "sysconf", None)
        if sysconf is not None and "SC_PHYS_PAGES" in getattr(os, "sysconf_names", {}):
            total = float(sysconf("SC_PHYS_PAGES")) * float(sysconf("SC_PAGE_SIZE"))
            return round(total / 2**30, 1)
        out = subprocess.run(
            ["wmic", "ComputerSystem", "get", "TotalPhysicalMemory", "/value"],  # noqa: S607
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for line in out.splitlines():
            if line.startswith("TotalPhysicalMemory="):
                return round(int(line.split("=")[1]) / 2**30, 1)
    except (OSError, ValueError, subprocess.CalledProcessError):
        return None
    return None


def run_metadata(seed: int | None = None, **extra: Any) -> dict[str, Any]:
    """Facts about this run. Nothing personal: no user name, no host name."""
    versions = {}
    for pkg in _PACKAGES:
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = "not installed"
    meta: dict[str, Any] = {
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": git_commit(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "memory_gb": _memory_gb(),
        "packages": versions,
        "seed": seed,
    }
    meta.update(extra)
    return meta


def write_json(path: Path, obj: Any) -> None:
    """Write JSON with a stable layout."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=2, sort_keys=True, default=str) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")
