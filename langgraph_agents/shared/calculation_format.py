"""Formatting shared calculation results for generated and reviewed answers."""

from __future__ import annotations

import math
from typing import Any


def format_calculation_result(value: Any, unit: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("Calculation result must be a finite number.")
    unit = unit or ""
    if unit == "%":
        return f"{value:.2f}%"
    if unit == "ngày":
        return f"{value:.2f} ngày"
    if unit == "lần":
        return f"{value:.4f} lần"
    return f"{value:.4f} {unit}".strip()
