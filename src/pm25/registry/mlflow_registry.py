"""MLflow tracking and model registry.

One registered model per station (``pm25-lahore-<location id>``). Versions are addressed
by alias: ``challenger`` is set by training, ``champion`` only by :func:`promote`, which
needs a named approver and a passed comparison. MLflow model stages are deprecated, so
aliases are used. The tracking store is SQLite locally or an MLflow server in Docker.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import mlflow
from mlflow.pyfunc import PythonModel
from mlflow.tracking import MlflowClient

from pm25.registry import audit
from pm25.registry.compare import Comparison
from pm25.settings import Settings
from pm25.train.bundle import ForecastBundle

EXPERIMENT = "pm25-lahore"
CHAMPION = "champion"
CHALLENGER = "challenger"
PREVIOUS = "previous_champion"


def model_name(location_id: int) -> str:
    """Registered model name of a station."""
    return f"pm25-lahore-{location_id}"


class BundleModel(PythonModel):  # type: ignore[misc]
    """Thin pyfunc wrapper so that a bundle is a valid MLflow model."""

    def load_context(self, context: Any) -> None:
        self.bundle = ForecastBundle.load(Path(context.artifacts["bundle"]))

    def predict(self, context: Any, model_input: Any, params: Any = None) -> Any:
        target = (params or {}).get("target", next(iter(self.bundle.models)))
        return self.bundle.predict_rows(target, model_input)


def _client(settings: Settings) -> MlflowClient:
    if settings.tracking_uri.startswith("sqlite:///"):
        Path(settings.tracking_uri.removeprefix("sqlite:///")).parent.mkdir(
            parents=True, exist_ok=True
        )
    mlflow.set_tracking_uri(settings.tracking_uri)
    mlflow.set_registry_uri(settings.tracking_uri)
    return MlflowClient(tracking_uri=settings.tracking_uri, registry_uri=settings.tracking_uri)


def _ensure_experiment(settings: Settings) -> str:
    client = _client(settings)
    found = client.get_experiment_by_name(EXPERIMENT)
    if found is not None:
        return str(found.experiment_id)
    if settings.tracking_uri.startswith("sqlite:///"):
        artifacts = (settings.runtime_dir / "mlartifacts").resolve().as_uri()
        return str(client.create_experiment(EXPERIMENT, artifact_location=artifacts))
    return str(client.create_experiment(EXPERIMENT))


def alias_version(settings: Settings, location_id: int, alias: str) -> str | None:
    """Version number behind an alias, or None."""
    client = _client(settings)
    try:
        return str(client.get_model_version_by_alias(model_name(location_id), alias).version)
    except mlflow.exceptions.MlflowException:
        return None


def log_and_register(
    bundle: ForecastBundle,
    settings: Settings,
    params: dict[str, Any],
    metrics: dict[str, float],
    tags: dict[str, str],
    figures: dict[str, Any] | None = None,
    actor: str = "pm25 train",
    when: str | None = None,
) -> str:
    """Log a run, register the bundle as a new version and point 'challenger' at it."""
    client = _client(settings)
    experiment_id = _ensure_experiment(settings)
    name = model_name(bundle.location_id)
    with (
        tempfile.TemporaryDirectory() as tmp,
        mlflow.start_run(experiment_id=experiment_id, run_name=f"{name}-{bundle.train_end[:10]}"),
    ):
        path = Path(tmp) / "bundle.joblib"
        bundle.save(path)
        mlflow.log_params({k: str(v)[:480] for k, v in params.items()})
        mlflow.log_metrics(metrics)
        mlflow.set_tags(tags)
        for fig_name, fig in (figures or {}).items():
            mlflow.log_figure(fig, fig_name)
        info = mlflow.pyfunc.log_model(
            name="model",
            python_model=BundleModel(),
            artifacts={"bundle": str(path)},
            registered_model_name=name,
            pip_requirements=["lightgbm", "pandas", "joblib"],
        )
    version = str(info.registered_model_version)
    client.set_registered_model_alias(name, CHALLENGER, version)
    for key, value in tags.items():
        client.set_model_version_tag(name, version, key, value)
    audit.record(
        settings.audit_log,
        "register_challenger",
        actor,
        name,
        {"version": version, "train_end": bundle.train_end, "metrics": metrics, **tags},
        when,
    )
    return version


def load_bundle(settings: Settings, location_id: int, alias: str) -> tuple[ForecastBundle, str]:
    """Download and load the bundle behind an alias. Returns (bundle, version)."""
    client = _client(settings)
    name = model_name(location_id)
    version = client.get_model_version_by_alias(name, alias)
    local = mlflow.artifacts.download_artifacts(artifact_uri=f"models:/{name}@{alias}")
    matches = sorted(Path(local).rglob("bundle.joblib"))
    if not matches:
        raise FileNotFoundError(f"no bundle.joblib in model {name}@{alias}")
    return ForecastBundle.load(matches[0]), str(version.version)


def promote(
    settings: Settings,
    location_id: int,
    comparison: Comparison,
    approved_by: str,
    reason: str,
    when: str | None = None,
) -> bool:
    """Make the challenger the champion if the comparison passed and a person approved.

    Returns True when the alias moved. Every call is written to the audit log.
    """
    name = model_name(location_id)
    challenger = alias_version(settings, location_id, CHALLENGER)
    champion = alias_version(settings, location_id, CHAMPION)
    details = {
        "challenger_version": challenger,
        "champion_version_before": champion,
        "comparison": comparison.as_dict(),
        "reason_given": reason,
    }
    actor = approved_by.strip() or "nobody"
    if not approved_by.strip():
        audit.record(
            settings.audit_log,
            "refuse_promotion",
            actor,
            name,
            {**details, "why": "no approver named"},
            when,
        )
        return False
    if challenger is None:
        audit.record(
            settings.audit_log,
            "refuse_promotion",
            actor,
            name,
            {**details, "why": "no challenger registered"},
            when,
        )
        return False
    if not comparison.challenger_wins:
        audit.record(
            settings.audit_log,
            "refuse_promotion",
            actor,
            name,
            {**details, "why": comparison.reason},
            when,
        )
        return False
    client = _client(settings)
    if champion is not None:
        client.set_registered_model_alias(name, PREVIOUS, champion)
    client.set_registered_model_alias(name, CHAMPION, challenger)
    client.delete_registered_model_alias(name, CHALLENGER)
    audit.record(settings.audit_log, "promote", actor, name, details, when)
    return True
