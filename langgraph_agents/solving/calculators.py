"""Deterministic calculator tools for the supported financial formulas."""

from __future__ import annotations

import math
from typing import Any

from langchain_core.tools import BaseTool, tool


def _number(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number.")
    return result


def _divide(numerator: float, denominator: float, *, metric: str) -> float:
    if denominator == 0:
        raise ValueError(f"Cannot calculate {metric}: denominator is zero.")
    return _checked_result(numerator / denominator, metric)


def _average(beginning: float, ending: float, *, metric: str) -> float:
    return (_number(f"beginning_{metric}", beginning) + _number(f"ending_{metric}", ending)) / 2


def _checked_result(value: float, metric: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"Cannot calculate {metric}: result is not finite.")
    return value


def _percentage(numerator: float, denominator: float, *, metric: str) -> float:
    return _checked_result(100 * _divide(numerator, denominator, metric=metric), metric)


@tool
def calculate_net_working_capital(current_assets: float, current_liabilities: float) -> float:
    """Subtract current liabilities from current assets in the same base currency."""
    return _checked_result(
        _number("current_assets", current_assets) - _number("current_liabilities", current_liabilities),
        "net working capital",
    )


@tool
def calculate_current_ratio(current_assets: float, current_liabilities: float) -> float:
    """Calculate current ratio as current_assets / current_liabilities, returned in times.

    Inputs:
    - current_assets: current assets expressed in the same currency and base unit as
      current_liabilities.
    - current_liabilities: current liabilities expressed in the same currency and
      base unit as current_assets.
    Normalize VND evidence to VND, million VND to VND, or billion VND to VND.
    Normalize USD evidence to USD. Never mix currencies or amount scales.
    """
    return _divide(
        _number("current_assets", current_assets),
        _number("current_liabilities", current_liabilities),
        metric="current ratio",
    )


@tool
def calculate_quick_ratio(
    current_assets: float, inventory: float, current_liabilities: float
) -> float:
    """Calculate quick ratio as (current_assets - inventory) / current_liabilities.

    Inputs current_assets, inventory, and current_liabilities must all use the same
    currency and base unit. Normalize VND denominations to VND or USD denominations
    to USD before calling. The result is returned in times.
    """
    numerator = _number("current_assets", current_assets) - _number("inventory", inventory)
    return _divide(
        numerator,
        _number("current_liabilities", current_liabilities),
        metric="quick ratio",
    )


@tool
def calculate_cash_ratio(cash_and_equivalents: float, current_liabilities: float) -> float:
    """Calculate cash ratio as cash_and_equivalents / current_liabilities.

    Both inputs must use the same currency and base unit. Normalize VND denominations
    to VND or USD denominations to USD before calling. The result is returned in times.
    """
    return _divide(
        _number("cash_and_equivalents", cash_and_equivalents),
        _number("current_liabilities", current_liabilities),
        metric="cash ratio",
    )


@tool
def calculate_debt_to_asset_ratio(total_liabilities: float, total_assets: float) -> float:
    """Calculate total_liabilities / total_assets * 100, returned as a percentage.

    Both inputs must use the same currency and base unit. Normalize VND denominations
    to VND or USD denominations to USD before calling.
    """
    return _percentage(
        _number("total_liabilities", total_liabilities),
        _number("total_assets", total_assets),
        metric="debt-to-asset ratio",
    )


@tool
def calculate_equity_to_assets(total_equity: float, total_assets: float) -> float:
    """Calculate total_equity / total_assets * 100, returned as a percentage."""
    return _percentage(
        _number("total_equity", total_equity),
        _number("total_assets", total_assets),
        metric="equity-to-assets ratio",
    )


@tool
def calculate_debt_to_equity_ratio(total_liabilities: float, total_equity: float) -> float:
    """Calculate total_liabilities / total_equity, returned in times.

    Both inputs must use the same currency and base unit. Normalize VND denominations
    to VND or USD denominations to USD before calling.
    """
    return _divide(
        _number("total_liabilities", total_liabilities),
        _number("total_equity", total_equity),
        metric="debt-to-equity ratio",
    )


@tool
def calculate_interest_coverage(ebit: float, interest_expense: float) -> float:
    """Calculate ebit / interest_expense, returned in times.

    EBIT and interest expense must use the same currency and base unit. Normalize VND
    denominations to VND or USD denominations to USD before calling.
    """
    return _divide(
        _number("ebit", ebit),
        _number("interest_expense", interest_expense),
        metric="interest coverage",
    )


@tool
def calculate_inventory_turnover(
    cost_of_goods_sold: float, beginning_inventory: float, ending_inventory: float
) -> float:
    """Calculate cost_of_goods_sold / average(beginning_inventory, ending_inventory).

    All three inputs must use the same currency and base unit. Normalize VND
    denominations to VND or USD denominations to USD before calling. Result is in times.
    """
    average_inventory = _average(beginning_inventory, ending_inventory, metric="inventory")
    return _divide(
        _number("cost_of_goods_sold", cost_of_goods_sold),
        average_inventory,
        metric="inventory turnover",
    )


@tool
def calculate_days_sales_outstanding(
    beginning_receivables: float,
    ending_receivables: float,
    net_revenue: float,
) -> float:
    """Calculate average receivables / net_revenue * 365, returned in days.

    Beginning receivables, ending receivables, and net revenue must use the same
    currency and base unit. Normalize VND denominations to VND or USD denominations
    to USD before calling.
    """
    average_receivables = _average(beginning_receivables, ending_receivables, metric="receivables")
    ratio = _divide(
        average_receivables,
        _number("net_revenue", net_revenue),
        metric="days sales outstanding",
    )
    return _checked_result(365 * ratio, "days sales outstanding")


@tool
def calculate_receivables_turnover(
    net_revenue: float, beginning_receivables: float, ending_receivables: float
) -> float:
    """Calculate net_revenue / average(beginning_receivables, ending_receivables).

    All inputs must use the same currency and base unit. Normalize VND denominations
    to VND or USD denominations to USD before calling. Result is in times.
    """
    average_receivables = _average(beginning_receivables, ending_receivables, metric="receivables")
    return _divide(
        _number("net_revenue", net_revenue),
        average_receivables,
        metric="receivables turnover",
    )


@tool
def calculate_total_asset_turnover(
    net_revenue: float, beginning_total_assets: float, ending_total_assets: float
) -> float:
    """Calculate net_revenue / average(beginning_total_assets, ending_total_assets).

    All inputs must use the same currency and base unit. Normalize VND denominations
    to VND or USD denominations to USD before calling. Result is in times.
    """
    average_assets = _average(beginning_total_assets, ending_total_assets, metric="total_assets")
    return _divide(
        _number("net_revenue", net_revenue),
        average_assets,
        metric="total asset turnover",
    )


@tool
def calculate_gross_margin(gross_profit: float, net_revenue: float) -> float:
    """Calculate gross_profit / net_revenue * 100, returned as a percentage.

    Both inputs must use the same currency and base unit. Normalize VND denominations
    to VND or USD denominations to USD before calling.
    """
    return _percentage(
        _number("gross_profit", gross_profit),
        _number("net_revenue", net_revenue),
        metric="gross margin",
    )


@tool
def calculate_net_margin(net_income: float, net_revenue: float) -> float:
    """Calculate net_income / net_revenue * 100 (ROS), returned as a percentage.

    Both inputs must use the same currency and base unit. Normalize VND denominations
    to VND or USD denominations to USD before calling.
    """
    return _percentage(
        _number("net_income", net_income),
        _number("net_revenue", net_revenue),
        metric="net margin",
    )


@tool
def calculate_operating_profit_margin(operating_profit: float, net_revenue: float) -> float:
    """Calculate operating_profit / net_revenue * 100, returned as a percentage."""
    return _percentage(
        _number("operating_profit", operating_profit),
        _number("net_revenue", net_revenue),
        metric="operating profit margin",
    )


@tool
def calculate_revenue_growth(
    current_net_revenue: float, previous_net_revenue: float
) -> float:
    """Calculate the percentage change in net revenue from the previous year."""
    current = _number("current_net_revenue", current_net_revenue)
    previous = _number("previous_net_revenue", previous_net_revenue)
    return _percentage(
        current - previous,
        previous,
        metric="revenue growth",
    )


@tool
def calculate_net_profit_growth(
    current_net_income: float, previous_net_income: float
) -> float:
    """Calculate the percentage change in net income from the previous year."""
    current = _number("current_net_income", current_net_income)
    previous = _number("previous_net_income", previous_net_income)
    return _percentage(
        current - previous,
        previous,
        metric="net profit growth",
    )


@tool
def calculate_cashflow_to_profit(operating_cash_flow: float, net_income: float) -> float:
    """Calculate operating cash flow / net income * 100, returned as a percentage."""
    return _percentage(
        _number("operating_cash_flow", operating_cash_flow),
        _number("net_income", net_income),
        metric="cashflow-to-profit ratio",
    )


@tool
def calculate_roa(
    net_income: float, beginning_total_assets: float, ending_total_assets: float
) -> float:
    """Calculate net_income / average(beginning_total_assets, ending_total_assets) * 100.

    All inputs must use the same currency and base unit. Normalize VND denominations
    to VND or USD denominations to USD before calling. Result is a percentage.
    """
    average_assets = _average(beginning_total_assets, ending_total_assets, metric="total_assets")
    return _percentage(
        _number("net_income", net_income),
        average_assets,
        metric="ROA",
    )


@tool
def calculate_roe(net_income: float, beginning_equity: float, ending_equity: float) -> float:
    """Calculate net_income / average(beginning_equity, ending_equity) * 100.

    All inputs must use the same currency and base unit. Normalize VND denominations
    to VND or USD denominations to USD before calling. Result is a percentage.
    """
    average_equity = _average(beginning_equity, ending_equity, metric="equity")
    return _percentage(
        _number("net_income", net_income),
        average_equity,
        metric="ROE",
    )


CALCULATION_TOOLS: tuple[BaseTool, ...] = (
    calculate_net_working_capital,
    calculate_current_ratio,
    calculate_quick_ratio,
    calculate_cash_ratio,
    calculate_debt_to_asset_ratio,
    calculate_equity_to_assets,
    calculate_debt_to_equity_ratio,
    calculate_interest_coverage,
    calculate_inventory_turnover,
    calculate_days_sales_outstanding,
    calculate_receivables_turnover,
    calculate_total_asset_turnover,
    calculate_gross_margin,
    calculate_net_margin,
    calculate_operating_profit_margin,
    calculate_revenue_growth,
    calculate_net_profit_growth,
    calculate_cashflow_to_profit,
    calculate_roa,
    calculate_roe,
)

CALCULATION_TOOL_BY_NAME: dict[str, BaseTool] = {
    calculator.name: calculator for calculator in CALCULATION_TOOLS
}


def get_calculation_tool(tool_name: str) -> BaseTool:
    """Return one calculator by its public tool name."""
    try:
        return CALCULATION_TOOL_BY_NAME[tool_name]
    except KeyError as error:
        raise ValueError(f"Unsupported calculation tool: {tool_name!r}") from error
