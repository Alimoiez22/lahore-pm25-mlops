"""Retraining policy: alarms lead to a PROPOSAL, never to an automatic retrain.

A proposal is raised when the drift alarm or a performance alarm fires. A person must
approve it; only then is a challenger trained, and it replaces the champion only if it
wins the comparison in :mod:`pm25.registry.compare`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pm25.config import MonitoringConfig


@dataclass(frozen=True)
class WindowHealth:
    """What is known about one monitoring window."""

    drift_alarm: bool
    n_labelled: int
    mae: float  # NaN when labels have not arrived
    mae_persistence: float
    reference_mae: float  # the champion's holdout MAE when it was trained


@dataclass(frozen=True)
class Proposal:
    """Decision of the policy for one window."""

    propose_retraining: bool
    performance_alarm: bool
    reasons: tuple[str, ...]


def performance_alarm(health: WindowHealth, cfg: MonitoringConfig) -> tuple[bool, list[str]]:
    """Labels-based alarms: MAE ratio against the reference, and skill below the floor."""
    reasons: list[str] = []
    if health.n_labelled < 20 or np.isnan(health.mae):
        return False, reasons
    if health.reference_mae > 0:
        ratio = health.mae / health.reference_mae
        if ratio >= cfg.performance.mae_ratio_alarm:
            reasons.append(f"MAE is {ratio:.2f} times the reference MAE")
    if health.mae_persistence > 0:
        skill = 1 - health.mae / health.mae_persistence
        if skill < cfg.performance.min_skill_vs_persistence:
            reasons.append(f"skill versus persistence is {skill:.3f}")
    return bool(reasons), reasons


def decide(health: WindowHealth, cfg: MonitoringConfig) -> Proposal:
    """Combine the drift alarm and the performance alarm into a proposal."""
    perf, reasons = performance_alarm(health, cfg)
    if health.drift_alarm:
        reasons = ["drift alarm", *reasons]
    return Proposal(bool(reasons), perf, tuple(reasons))
