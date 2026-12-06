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
        "expected_unit": (
            "Monetary amount. Preserve the value in the source table's table_unit "
            "during extraction; normalize scale to the calculator's base currency "
            "unit (VND or USD) only immediately before calculation. All inputs to "
            "the same calculator must use the same currency."
        ),
        "search_terms": search_terms,
        "required": required,
    }


FORMULA_PLANS: dict[str, dict[str, Any]] = {
    "net_working_capital": {
        "metric": "net_working_capital",
        "display_name": "vốn lưu động ròng",
        "meaning": "Tài sản ngắn hạn trừ nợ ngắn hạn tại cuối kỳ.",
        "tool_name": "calculate_net_working_capital",
        "formula": "current_assets - current_liabilities",
        "result_unit": "currency",
        "operands": [
            _operand("current_assets", "tổng tài sản ngắn hạn cuối kỳ (mã 100)", ["tài sản ngắn hạn", "mã 100"]),
            _operand("current_liabilities", "tổng nợ ngắn hạn cuối kỳ (mã 310)", ["nợ ngắn hạn", "mã 310"]),
        ],
    },
    "current_ratio": {
        "metric": "current_ratio",
        "display_name": "hệ số thanh toán hiện hành",
        "meaning": "Cho biết tài sản ngắn hạn bảo đảm nợ ngắn hạn ở mức nào.",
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
        "meaning": "Đo khả năng trả nợ ngắn hạn mà không cần bán hàng tồn kho.",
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
        "meaning": "Đo khả năng trả nợ ngắn hạn bằng tiền và tương đương tiền.",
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
        "meaning": "Cho biết nợ phải trả chiếm bao nhiêu trong tổng tài sản.",
        "tool_name": "calculate_debt_to_asset_ratio",
        "formula": "total_liabilities / total_assets * 100",
        "result_unit": "%",
        "operands": [
            _operand("total_liabilities", "tổng nợ phải trả", ["tổng nợ phải trả", "nợ phải trả"]),
            _operand("total_assets", "tổng tài sản", ["tổng tài sản"]),
        ],
    },
    "equity_to_assets": {
        "metric": "equity_to_assets",
        "display_name": "tỷ lệ vốn chủ sở hữu trên tổng tài sản",
        "meaning": "Cho biết vốn chủ sở hữu chiếm bao nhiêu trong tổng tài sản.",
        "tool_name": "calculate_equity_to_assets",
        "formula": "total_equity / total_assets * 100",
        "result_unit": "%",
        "operands": [
            _operand(
                "total_equity",
                "tổng vốn chủ sở hữu; không dùng riêng vốn góp của chủ sở hữu",
                ["tổng vốn chủ sở hữu", "vốn chủ sở hữu", "mã 400", "mã 410"],
            ),
            _operand("total_assets", "tổng tài sản", ["tổng tài sản", "mã 270"]),
        ],
    },
    "debt_to_equity_ratio": {
        "metric": "debt_to_equity_ratio",
        "display_name": "tỷ số nợ trên vốn chủ sở hữu",
        "meaning": "Phản ánh mức độ sử dụng nợ so với vốn chủ sở hữu.",
        "tool_name": "calculate_debt_to_equity_ratio",
        "formula": "total_liabilities / total_equity",
        "result_unit": "lần",
        "operands": [
            _operand("total_liabilities", "tổng nợ phải trả", ["tổng nợ phải trả", "nợ phải trả"]),
            _operand("total_equity", "vốn chủ sở hữu", ["vốn chủ sở hữu"]),
        ],
    },
    "interest_coverage": {
        "metric": "interest_coverage",
        "display_name": "hệ số khả năng thanh toán lãi vay",
        "meaning": "Đo khả năng tạo lợi nhuận để thanh toán chi phí lãi vay.",
        "tool_name": "calculate_interest_coverage",
        "formula": "ebit / interest_expense",
        "result_unit": "lần",
        "operands": [
            _operand("ebit", "lợi nhuận trước thuế và lãi vay (EBIT)", ["EBIT", "lợi nhuận trước thuế và lãi vay"]),
            _operand("interest_expense", "chi phí lãi vay", ["chi phí lãi vay"]),
        ],
    },
    "inventory_turnover": {
        "metric": "inventory_turnover",
        "display_name": "vòng quay hàng tồn kho",
        "meaning": "Cho biết hàng tồn kho được bán và thay thế bao nhiêu lần trong kỳ.",
        "tool_name": "calculate_inventory_turnover",
        "formula": "cost_of_goods_sold / ((beginning_inventory + ending_inventory) / 2)",
        "result_unit": "lần",
        "operands": [
            _operand("cost_of_goods_sold", "giá vốn hàng bán", ["giá vốn hàng bán"]),
            _operand("beginning_inventory", "hàng tồn kho đầu kỳ", ["hàng tồn kho đầu kỳ", "hàng tồn kho đầu năm"]),
            _operand("ending_inventory", "hàng tồn kho cuối kỳ", ["hàng tồn kho cuối kỳ", "hàng tồn kho cuối năm"]),
        ],
    },
    "days_sales_outstanding": {
        "metric": "days_sales_outstanding",
        "display_name": "kỳ thu tiền bình quân",
        "meaning": "Cho biết trung bình mất bao nhiêu ngày để thu tiền từ khách hàng.",
        "tool_name": "calculate_days_sales_outstanding",
        "formula": "((beginning_receivables + ending_receivables) / 2) / net_revenue * 365",
        "result_unit": "ngày",
        "operands": [
            _operand("beginning_receivables", "khoản phải thu đầu kỳ", ["khoản phải thu đầu kỳ", "khoản phải thu đầu năm"]),
            _operand("ending_receivables", "khoản phải thu cuối kỳ", ["khoản phải thu cuối kỳ", "khoản phải thu cuối năm"]),
            _operand("net_revenue", "doanh thu thuần", ["doanh thu thuần"]),
        ],
    },
    "receivables_turnover": {
        "metric": "receivables_turnover",
        "display_name": "vòng quay khoản phải thu",
        "meaning": "Đánh giá tốc độ thu hồi các khoản phải thu từ khách hàng.",
        "tool_name": "calculate_receivables_turnover",
        "formula": "net_revenue / ((beginning_receivables + ending_receivables) / 2)",
        "result_unit": "lần",
        "operands": [
            _operand("net_revenue", "doanh thu thuần", ["doanh thu thuần"]),
            _operand("beginning_receivables", "khoản phải thu đầu kỳ", ["khoản phải thu đầu kỳ", "khoản phải thu đầu năm"]),
            _operand("ending_receivables", "khoản phải thu cuối kỳ", ["khoản phải thu cuối kỳ", "khoản phải thu cuối năm"]),
        ],
    },
    "total_asset_turnover": {
        "metric": "total_asset_turnover",
        "display_name": "vòng quay tổng tài sản",
        "meaning": "Cho biết một đồng tài sản tạo ra bao nhiêu đồng doanh thu.",
        "tool_name": "calculate_total_asset_turnover",
        "formula": "net_revenue / ((beginning_total_assets + ending_total_assets) / 2)",
        "result_unit": "lần",
        "operands": [
            _operand("net_revenue", "doanh thu thuần", ["doanh thu thuần"]),
            _operand("beginning_total_assets", "tổng tài sản đầu kỳ", ["tổng tài sản đầu kỳ", "tổng tài sản đầu năm"]),
            _operand("ending_total_assets", "tổng tài sản cuối kỳ", ["tổng tài sản cuối kỳ", "tổng tài sản cuối năm"]),
        ],
    },
    "gross_margin": {
        "metric": "gross_margin",
        "display_name": "biên lợi nhuận gộp",
        "meaning": "Phản ánh phần doanh thu còn lại sau khi trừ giá vốn hàng bán.",
        "tool_name": "calculate_gross_margin",
        "formula": "gross_profit / net_revenue * 100",
        "result_unit": "%",
        "operands": [
            _operand("gross_profit", "lợi nhuận gộp", ["lợi nhuận gộp"]),
            _operand("net_revenue", "doanh thu thuần", ["doanh thu thuần"]),
        ],
    },
    "operating_profit_margin": {
        "metric": "operating_profit_margin",
        "display_name": "biên lợi nhuận hoạt động",
        "meaning": "Đo lợi nhuận thuần từ hoạt động kinh doanh trên doanh thu thuần.",
        "tool_name": "calculate_operating_profit_margin",
        "formula": "operating_profit / net_revenue * 100",
        "result_unit": "%",
        "operands": [
            _operand(
                "operating_profit",
                "lợi nhuận thuần từ hoạt động kinh doanh",
                [
                    "lợi nhuận thuần từ hoạt động kinh doanh",
                    "lợi nhuận từ hoạt động kinh doanh",
                    "mã 30",
                ],
            ),
            _operand("net_revenue", "doanh thu thuần", ["doanh thu thuần", "mã 10"]),
        ],
    },
    "net_margin": {
        "metric": "net_margin",
        "display_name": "biên lợi nhuận ròng",
        "meaning": "Cho biết một đồng doanh thu thuần tạo ra bao nhiêu lợi nhuận sau thuế.",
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
    "revenue_growth": {
        "metric": "revenue_growth",
        "display_name": "tốc độ tăng trưởng doanh thu thuần",
        "meaning": "Phần trăm thay đổi doanh thu thuần so với năm trước.",
        "tool_name": "calculate_revenue_growth",
        "formula": "(current_net_revenue - previous_net_revenue) / previous_net_revenue * 100",
        "result_unit": "%",
        "operands": [
            _operand(
                "current_net_revenue",
                "doanh thu thuần của năm được hỏi",
                ["doanh thu thuần năm nay", "doanh thu thuần", "mã 10"],
            ),
            _operand(
                "previous_net_revenue",
                "doanh thu thuần của năm liền trước",
                ["doanh thu thuần năm trước", "doanh thu thuần năm liền trước", "mã 10"],
            ),
        ],
    },
    "net_profit_growth": {
        "metric": "net_profit_growth",
        "display_name": "tốc độ tăng trưởng lợi nhuận sau thuế",
        "meaning": "Phần trăm thay đổi lợi nhuận sau thuế so với năm trước.",
        "tool_name": "calculate_net_profit_growth",
        "formula": "(current_net_income - previous_net_income) / previous_net_income * 100",
        "result_unit": "%",
        "operands": [
            _operand(
                "current_net_income",
                "lợi nhuận sau thuế của năm được hỏi",
                ["lợi nhuận sau thuế năm nay", "lợi nhuận sau thuế", "mã 60"],
            ),
            _operand(
                "previous_net_income",
                "lợi nhuận sau thuế của năm liền trước",
                ["lợi nhuận sau thuế năm trước", "lợi nhuận sau thuế năm liền trước", "mã 60"],
            ),
        ],
    },
    "cashflow_to_profit": {
        "metric": "cashflow_to_profit",
        "display_name": "tỷ lệ lưu chuyển tiền thuần từ hoạt động kinh doanh trên lợi nhuận sau thuế",
        "meaning": "So sánh lưu chuyển tiền thuần từ hoạt động kinh doanh với lợi nhuận sau thuế.",
        "tool_name": "calculate_cashflow_to_profit",
        "formula": "operating_cash_flow / net_income * 100",
        "result_unit": "%",
        "operands": [
            _operand(
                "operating_cash_flow",
                "lưu chuyển tiền thuần từ hoạt động kinh doanh",
                [
                    "lưu chuyển tiền thuần từ hoạt động kinh doanh",
                    "lưu chuyển tiền từ hoạt động kinh doanh",
                    "mã 20",
                ],
            ),
            _operand(
                "net_income",
                "lợi nhuận sau thuế",
                ["lợi nhuận sau thuế", "lãi sau thuế", "mã 60"],
            ),
        ],
    },
    "roa": {
        "metric": "roa",
        "display_name": "ROA",
        "meaning": "Đánh giá hiệu quả sử dụng tổng tài sản để tạo ra lợi nhuận.",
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
        "meaning": "Đo lường lợi nhuận tạo ra trên vốn chủ sở hữu của cổ đông.",
        "tool_name": "calculate_roe",
        "formula": "net_income / ((beginning_equity + ending_equity) / 2) * 100",
        "result_unit": "%",
        "operands": [
            _operand("net_income", "lợi nhuận sau thuế", ["lợi nhuận sau thuế", "lãi sau thuế"]),
            _operand(
                "beginning_equity",
                (
                    "Tổng vốn chủ sở hữu tại đầu kỳ (đầu năm), là tổng nguồn vốn "
                    "thuộc chủ sở hữu trên bảng cân đối kế toán. Ưu tiên dòng tổng "
                    "'Vốn chủ sở hữu' (thường mã 410) hoặc nhãn tương đương; không "
                    "dùng 'Vốn góp của chủ sở hữu' (thường mã 411), vốn cổ phần, "
                    "hay một cấu phần riêng lẻ của vốn chủ sở hữu."
                ),
                [
                    "tổng vốn chủ sở hữu đầu năm",
                    "tổng vốn chủ sở hữu đầu kỳ",
                    "vốn chủ sở hữu đầu năm",
                    "vốn chủ sở hữu đầu kỳ",
                    "mã 410 đầu năm",
                ],
            ),
            _operand(
                "ending_equity",
                (
                    "Tổng vốn chủ sở hữu tại cuối kỳ (cuối năm), là tổng nguồn vốn "
                    "thuộc chủ sở hữu trên bảng cân đối kế toán. Ưu tiên dòng tổng "
                    "'Vốn chủ sở hữu' (thường mã 410) hoặc nhãn tương đương; không "
                    "dùng 'Vốn góp của chủ sở hữu' (thường mã 411), vốn cổ phần, "
                    "hay một cấu phần riêng lẻ của vốn chủ sở hữu."
                ),
                [
                    "tổng vốn chủ sở hữu cuối năm",
                    "tổng vốn chủ sở hữu cuối kỳ",
                    "vốn chủ sở hữu cuối năm",
                    "vốn chủ sở hữu cuối kỳ",
                    "mã 410 cuối năm",
                ],
            ),
        ],
    },
}

METRIC_ALIASES = {
    "net_working_capital": "net_working_capital",
    "roe": "roe",
    "return_on_equity": "roe",
    "roa": "roa",
    "return_on_assets": "roa",
    "net_margin": "net_margin",
    "net_profit_margin": "net_margin",
    "ros": "net_margin",
    "gross_margin": "gross_margin",
    "cash_ratio": "cash_ratio",
    "quick_ratio": "quick_ratio",
    "current_ratio": "current_ratio",
    "debt_to_asset_ratio": "debt_to_asset_ratio",
    "debt_to_equity_ratio": "debt_to_equity_ratio",
    "interest_coverage": "interest_coverage",
    "inventory_turnover": "inventory_turnover",
    "days_sales_outstanding": "days_sales_outstanding",
    "dso": "days_sales_outstanding",
    "receivables_turnover": "receivables_turnover",
    "total_asset_turnover": "total_asset_turnover",
    "asset_turnover": "total_asset_turnover",
    "debt_to_assets": "debt_to_asset_ratio",
    "equity_to_assets": "equity_to_assets",
    "gross_profit_margin": "gross_margin",
    "operating_profit_margin": "operating_profit_margin",
    "revenue_growth": "revenue_growth",
    "net_profit_growth": "net_profit_growth",
    "cashflow_to_profit": "cashflow_to_profit",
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


def list_supported_metric_descriptions() -> list[dict[str, str]]:
    """Return supported metric keys with concise meanings for LLM selection."""

    return [
        {
            "metric_key": metric_key,
            "meaning": FORMULA_PLANS[metric_key]["meaning"],
        }
        for metric_key in list_supported_metrics()
    ]
