"""Deterministic formula-plan registry for expansion planning."""

from __future__ import annotations

from copy import deepcopy
from typing import Any


class FormulaPlanError(RuntimeError):
    """Raised when a requested financial metric is unsupported."""


def _operand(
    name: str,
    description: str,
    search_terms: list[str],
    *,
    required: bool = True,
) -> dict[str, Any]:
    return {
        "name": name,
        "description": description,
        "search_terms": search_terms,
        "required": required,
    }


FORMULA_PLANS: dict[str, dict[str, Any]] = {
    "current_ratio": {
        "metric": "current_ratio",
        "display_name": "hệ số thanh toán hiện hành",
        "tool_name": "calculate_current_ratio",
        "formula": "current_assets / current_liabilities",
        "result_unit": "lần",
        "operands": [
            _operand("current_assets", "tài sản ngắn hạn", ["tài sản ngắn hạn"]),
            _operand("current_liabilities", "nợ ngắn hạn", ["nợ ngắn hạn"]),
        ],
    },
    "quick_ratio": {
        "metric": "quick_ratio",
        "display_name": "hệ số thanh toán nhanh",
        "tool_name": "calculate_quick_ratio",
        "formula": "(current_assets - inventory) / current_liabilities",
        "result_unit": "lần",
        "operands": [
            _operand("current_assets", "tài sản ngắn hạn", ["tài sản ngắn hạn"]),
            _operand("inventory", "hàng tồn kho", ["hàng tồn kho"]),
            _operand("current_liabilities", "nợ ngắn hạn", ["nợ ngắn hạn"]),
        ],
    },
    "cash_ratio": {
        "metric": "cash_ratio",
        "display_name": "hệ số thanh toán tiền mặt",
        "tool_name": "calculate_cash_ratio",
        "formula": "cash_and_equivalents / current_liabilities",
        "result_unit": "lần",
        "operands": [
            _operand(
                "cash_and_equivalents",
                "tiền và các khoản tương đương tiền",
                ["tiền và các khoản tương đương tiền", "tiền", "tương đương tiền"],
            ),
            _operand("current_liabilities", "nợ ngắn hạn", ["nợ ngắn hạn"]),
        ],
    },
    "debt_to_asset_ratio": {
        "metric": "debt_to_asset_ratio",
        "display_name": "tỷ suất nợ trên tổng tài sản",
        "tool_name": "calculate_debt_to_asset_ratio",
        "formula": "total_liabilities / total_assets * 100",
        "result_unit": "%",
        "operands": [
            _operand("total_liabilities", "tổng nợ phải trả", ["tổng nợ phải trả", "nợ phải trả"]),
            _operand("total_assets", "tổng tài sản", ["tổng tài sản"]),
        ],
    },
    "debt_to_equity_ratio": {
        "metric": "debt_to_equity_ratio",
        "display_name": "tỷ số nợ trên vốn chủ sở hữu",
        "tool_name": "calculate_debt_to_equity_ratio",
        "formula": "total_liabilities / total_equity",
        "result_unit": "lần",
        "operands": [
            _operand("total_liabilities", "tổng nợ phải trả", ["tổng nợ phải trả", "nợ phải trả"]),
            _operand("total_equity", "vốn chủ sở hữu", ["vốn chủ sở hữu"]),
        ],
    },
    "gross_margin": {
        "metric": "gross_margin",
        "display_name": "biên lợi nhuận gộp",
        "tool_name": "calculate_gross_margin",
        "formula": "gross_profit / net_revenue * 100",
        "result_unit": "%",
        "operands": [
            _operand("gross_profit", "lợi nhuận gộp", ["lợi nhuận gộp"]),
            _operand("net_revenue", "doanh thu thuần", ["doanh thu thuần"]),
        ],
    },
    "net_margin": {
        "metric": "net_margin",
        "display_name": "biên lợi nhuận ròng",
        "tool_name": "calculate_net_margin",
        "formula": "net_income / net_revenue * 100",
        "result_unit": "%",
        "operands": [
            _operand(
                "net_income",
                "lợi nhuận sau thuế",
                ["lợi nhuận sau thuế", "lãi sau thuế"],
            ),
            _operand("net_revenue", "doanh thu thuần", ["doanh thu thuần"]),
        ],
    },
    "roa": {
        "metric": "roa",
        "display_name": "ROA",
        "tool_name": "calculate_roa",
        "formula": "net_income / ((beginning_total_assets + ending_total_assets) / 2) * 100",
        "result_unit": "%",
        "operands": [
            _operand("net_income", "lợi nhuận sau thuế", ["lợi nhuận sau thuế", "lãi sau thuế"]),
            _operand(
                "beginning_total_assets",
                "tổng tài sản đầu kỳ",
                ["tổng tài sản đầu năm", "tổng tài sản đầu kỳ"],
            ),
            _operand(
                "ending_total_assets",
                "tổng tài sản cuối kỳ",
                ["tổng tài sản cuối năm", "tổng tài sản cuối kỳ"],
            ),
        ],
    },
    "roe": {
        "metric": "roe",
        "display_name": "ROE",
        "tool_name": "calculate_roe",
        "formula": "net_income / ((beginning_equity + ending_equity) / 2) * 100",
        "result_unit": "%",
        "operands": [
            _operand("net_income", "lợi nhuận sau thuế", ["lợi nhuận sau thuế", "lãi sau thuế"]),
            _operand(
                "beginning_equity",
                "vốn chủ sở hữu đầu kỳ",
                ["vốn chủ sở hữu đầu năm", "vốn chủ sở hữu đầu kỳ"],
            ),
            _operand(
                "ending_equity",
                "vốn chủ sở hữu cuối kỳ",
                ["vốn chủ sở hữu cuối năm", "vốn chủ sở hữu cuối kỳ"],
            ),
        ],
    },
}

METRIC_ALIASES = {
    "roe": "roe",
    "return_on_equity": "roe",
    "roa": "roa",
    "return_on_assets": "roa",
    "net_margin": "net_margin",
    "ros": "net_margin",
    "gross_margin": "gross_margin",
    "cash_ratio": "cash_ratio",
    "quick_ratio": "quick_ratio",
    "current_ratio": "current_ratio",
    "debt_to_asset_ratio": "debt_to_asset_ratio",
    "debt_to_equity_ratio": "debt_to_equity_ratio",
}


def normalize_metric(metric: str | None) -> str | None:
    if metric is None:
        return None
    key = metric.strip().lower().replace(" ", "_").replace("-", "_")
    return METRIC_ALIASES.get(key)


def get_formula_plan(metric: str) -> dict[str, Any]:
    """Return a deep copy of a supported formula plan."""

    normalized = normalize_metric(metric)
    if normalized is None or normalized not in FORMULA_PLANS:
        raise FormulaPlanError(f"Unsupported formula metric: {metric!r}")
    return deepcopy(FORMULA_PLANS[normalized])


def list_supported_metrics() -> list[str]:
    return sorted(FORMULA_PLANS)
