"""Formula-plan adapter backed by calculator tool metadata."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from tools.calculator import get_calculator_metric_specs


class FormulaPlanError(RuntimeError):
    """Raised when a requested financial metric is unsupported."""


def _normalize_key(metric: str | None) -> str | None:
    if metric is None:
        return None
    key = metric.strip().lower().replace(" ", "_").replace("-", "_")
    return key or None


def _formula_plans() -> dict[str, dict[str, Any]]:
    plans = get_calculator_metric_specs()
    for plan in plans.values():
        plan.pop("aliases", None)
    return plans


def _metric_aliases() -> dict[str, str]:
    aliases: dict[str, str] = {}
    for metric, metadata in get_calculator_metric_specs().items():
        aliases[metric] = metric
        aliases[_normalize_key(metadata.get("display_name")) or metric] = metric
        aliases[_normalize_key(metadata.get("tool_name")) or metric] = metric
        for alias in metadata.get("aliases") or []:
            normalized = _normalize_key(alias)
            if normalized:
                aliases[normalized] = metric
    return aliases


def normalize_metric(metric: str | None) -> str | None:
    key = _normalize_key(metric)
    if key is None:
        return None
    return _metric_aliases().get(key)


def get_formula_plan(metric: str) -> dict[str, Any]:
    """Return a deep copy of a supported formula plan."""

    normalized = normalize_metric(metric)
    plans = _formula_plans()
    if normalized is None or normalized not in plans:
        raise FormulaPlanError(f"Unsupported formula metric: {metric!r}")
    return deepcopy(plans[normalized])


def list_supported_metrics() -> list[str]:
    return sorted(_formula_plans())
