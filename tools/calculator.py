"""Financial ratio calculator tools compatible with LangGraph ToolNode."""

from __future__ import annotations

import math
from decimal import Decimal, InvalidOperation
from typing import Annotated, Any

from langchain_core.tools import tool


def _number(name: str, value: Any) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise ValueError(f"{name} must be a finite number.")
    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError) as error:
        raise ValueError(f"{name} must be a finite number.") from error
    if not number.is_finite():
        raise ValueError(f"{name} must be a finite number.")
    return number


def _divide(numerator: Decimal, denominator: Decimal, *, scale: Decimal = Decimal(1)) -> float:
    if denominator == 0:
        raise ValueError("Cannot calculate a financial ratio with a zero denominator.")
    value = float(numerator / denominator * scale)
    if not math.isfinite(value):
        raise ValueError("The calculated result is outside the supported numeric range.")
    return value


def _average(beginning_value: Any, ending_value: Any, *, name: str) -> Decimal:
    beginning = _number(f"beginning_{name}", beginning_value)
    ending = _number(f"ending_{name}", ending_value)
    return (beginning + ending) / Decimal(2)


@tool
def calculate_current_ratio(
    current_assets: Annotated[float, "Tài sản ngắn hạn, cùng đơn vị tiền tệ với nợ ngắn hạn."],
    current_liabilities: Annotated[float, "Nợ ngắn hạn. Mẫu số không được bằng 0."],
) -> float:
    """Tính hệ số thanh toán hiện hành = tài sản ngắn hạn / nợ ngắn hạn. Kết quả là số lần, không phải phần trăm."""
    return _divide(_number("current_assets", current_assets), _number("current_liabilities", current_liabilities))


@tool
def calculate_quick_ratio(
    current_assets: Annotated[float, "Tài sản ngắn hạn."],
    inventory: Annotated[float, "Hàng tồn kho cần loại khỏi tài sản ngắn hạn."],
    current_liabilities: Annotated[float, "Nợ ngắn hạn. Mẫu số không được bằng 0."],
) -> float:
    """Tính hệ số thanh toán nhanh = (tài sản ngắn hạn - hàng tồn kho) / nợ ngắn hạn. Kết quả là số lần."""
    numerator = _number("current_assets", current_assets) - _number("inventory", inventory)
    return _divide(numerator, _number("current_liabilities", current_liabilities))


@tool
def calculate_cash_ratio(
    cash_and_equivalents: Annotated[float, "Tiền và các khoản tương đương tiền."],
    current_liabilities: Annotated[float, "Nợ ngắn hạn. Mẫu số không được bằng 0."],
) -> float:
    """Tính hệ số thanh toán tiền mặt = (tiền + tương đương tiền) / nợ ngắn hạn. Kết quả là số lần."""
    return _divide(_number("cash_and_equivalents", cash_and_equivalents), _number("current_liabilities", current_liabilities))


@tool
def calculate_debt_to_asset_ratio(
    total_liabilities: Annotated[float, "Tổng nợ phải trả."],
    total_assets: Annotated[float, "Tổng tài sản. Mẫu số không được bằng 0."],
) -> float:
    """Tính tỷ suất nợ trên tổng tài sản = tổng nợ phải trả / tổng tài sản × 100. Kết quả là phần trăm (thang 0-100)."""
    return _divide(_number("total_liabilities", total_liabilities), _number("total_assets", total_assets), scale=Decimal(100))


@tool
def calculate_debt_to_equity_ratio(
    total_liabilities: Annotated[float, "Tổng nợ phải trả."],
    total_equity: Annotated[float, "Vốn chủ sở hữu. Mẫu số không được bằng 0."],
) -> float:
    """Tính tỷ số nợ trên vốn chủ sở hữu (D/E) = tổng nợ phải trả / vốn chủ sở hữu. Kết quả là số lần, không nhân 100."""
    return _divide(_number("total_liabilities", total_liabilities), _number("total_equity", total_equity))


@tool
def calculate_interest_coverage(
    ebit: Annotated[float, "EBIT: lợi nhuận trước thuế và lãi vay."],
    interest_expense: Annotated[float, "Chi phí lãi vay. Mẫu số không được bằng 0."],
) -> float:
    """Tính hệ số khả năng thanh toán lãi vay = EBIT / chi phí lãi vay. Kết quả là số lần."""
    return _divide(_number("ebit", ebit), _number("interest_expense", interest_expense))


@tool
def calculate_inventory_turnover(
    cost_of_goods_sold: Annotated[float, "Giá vốn hàng bán trong kỳ."],
    beginning_inventory: Annotated[float, "Giá trị hàng tồn kho đầu kỳ."],
    ending_inventory: Annotated[float, "Giá trị hàng tồn kho cuối kỳ."],
) -> float:
    """Tính vòng quay hàng tồn kho = giá vốn hàng bán / ((tồn kho đầu kỳ + cuối kỳ) / 2). Kết quả là số vòng trong kỳ."""
    average_inventory = _average(beginning_inventory, ending_inventory, name="inventory")
    return _divide(_number("cost_of_goods_sold", cost_of_goods_sold), average_inventory)


@tool
def calculate_days_sales_outstanding(
    beginning_receivables: Annotated[float, "Khoản phải thu đầu kỳ."],
    ending_receivables: Annotated[float, "Khoản phải thu cuối kỳ."],
    net_revenue: Annotated[float, "Doanh thu thuần trong kỳ. Mẫu số không được bằng 0."],
    days_in_period: Annotated[int, "Số ngày của kỳ tính; mặc định 365 ngày."] = 365,
) -> float:
    """Tính kỳ thu tiền bình quân = khoản phải thu bình quân / doanh thu thuần × số ngày kỳ. Kết quả là ngày."""
    if isinstance(days_in_period, bool) or not isinstance(days_in_period, int) or days_in_period < 1:
        raise ValueError("days_in_period must be a positive integer.")
    average_receivables = _average(beginning_receivables, ending_receivables, name="receivables")
    return _divide(average_receivables, _number("net_revenue", net_revenue), scale=Decimal(days_in_period))


@tool
def calculate_receivables_turnover(
    net_revenue: Annotated[float, "Doanh thu thuần trong kỳ."],
    beginning_receivables: Annotated[float, "Khoản phải thu đầu kỳ."],
    ending_receivables: Annotated[float, "Khoản phải thu cuối kỳ."],
) -> float:
    """Tính vòng quay khoản phải thu = doanh thu thuần / ((phải thu đầu kỳ + cuối kỳ) / 2). Kết quả là số vòng trong kỳ."""
    average_receivables = _average(beginning_receivables, ending_receivables, name="receivables")
    return _divide(_number("net_revenue", net_revenue), average_receivables)


@tool
def calculate_total_asset_turnover(
    net_revenue: Annotated[float, "Doanh thu thuần trong kỳ."],
    beginning_total_assets: Annotated[float, "Tổng tài sản đầu kỳ."],
    ending_total_assets: Annotated[float, "Tổng tài sản cuối kỳ."],
) -> float:
    """Tính vòng quay tổng tài sản = doanh thu thuần / ((tổng tài sản đầu kỳ + cuối kỳ) / 2). Kết quả là số vòng trong kỳ."""
    average_assets = _average(beginning_total_assets, ending_total_assets, name="total_assets")
    return _divide(_number("net_revenue", net_revenue), average_assets)


@tool
def calculate_gross_margin(
    gross_profit: Annotated[float, "Lợi nhuận gộp trong kỳ."],
    net_revenue: Annotated[float, "Doanh thu thuần. Mẫu số không được bằng 0."],
) -> float:
    """Tính biên lợi nhuận gộp = lợi nhuận gộp / doanh thu thuần × 100. Kết quả là phần trăm."""
    return _divide(_number("gross_profit", gross_profit), _number("net_revenue", net_revenue), scale=Decimal(100))


@tool
def calculate_net_margin(
    net_income: Annotated[float, "Lợi nhuận sau thuế trong kỳ."],
    net_revenue: Annotated[float, "Doanh thu thuần. Mẫu số không được bằng 0."],
) -> float:
    """Tính biên lợi nhuận ròng (ROS) = lợi nhuận sau thuế / doanh thu thuần × 100. Kết quả là phần trăm."""
    return _divide(_number("net_income", net_income), _number("net_revenue", net_revenue), scale=Decimal(100))


@tool
def calculate_roa(
    net_income: Annotated[float, "Lợi nhuận sau thuế trong kỳ."],
    beginning_total_assets: Annotated[float, "Tổng tài sản đầu kỳ."],
    ending_total_assets: Annotated[float, "Tổng tài sản cuối kỳ."],
) -> float:
    """Tính ROA = lợi nhuận sau thuế / ((tổng tài sản đầu kỳ + cuối kỳ) / 2) × 100. Kết quả là phần trăm."""
    average_assets = _average(beginning_total_assets, ending_total_assets, name="total_assets")
    return _divide(_number("net_income", net_income), average_assets, scale=Decimal(100))


@tool
def calculate_roe(
    net_income: Annotated[float, "Lợi nhuận sau thuế trong kỳ."],
    beginning_equity: Annotated[float, "Vốn chủ sở hữu đầu kỳ."],
    ending_equity: Annotated[float, "Vốn chủ sở hữu cuối kỳ."],
) -> float:
    """Tính ROE = lợi nhuận sau thuế / ((vốn chủ sở hữu đầu kỳ + cuối kỳ) / 2) × 100. Kết quả là phần trăm."""
    average_equity = _average(beginning_equity, ending_equity, name="equity")
    return _divide(_number("net_income", net_income), average_equity, scale=Decimal(100))


SOLVING_TOOLS = [
    calculate_current_ratio,
    calculate_quick_ratio,
    calculate_cash_ratio,
    calculate_debt_to_asset_ratio,
    calculate_debt_to_equity_ratio,
    calculate_interest_coverage,
    calculate_inventory_turnover,
    calculate_days_sales_outstanding,
    calculate_receivables_turnover,
    calculate_total_asset_turnover,
    calculate_gross_margin,
    calculate_net_margin,
    calculate_roa,
    calculate_roe,
]

SOLVING_TOOLS_BY_NAME = {solving_tool.name: solving_tool for solving_tool in SOLVING_TOOLS}


def get_solving_tools() -> list[Any]:
    """Return tools for binding to a model or LangGraph ToolNode."""
    return list(SOLVING_TOOLS)