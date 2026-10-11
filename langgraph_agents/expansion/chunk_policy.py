"""Policy for choosing text/table chunks in financial-report retrieval."""

from __future__ import annotations

from typing import Any


TABLE_FIRST_TERMS = (
    "doanh thu",
    "doanh thu thuần",
    "lợi nhuận",
    "lợi nhuận sau thuế",
    "lợi nhuận trước thuế",
    "lãi thuần",
    "thu nhập lãi thuần",
    "tổng thu nhập hoạt động",
    "tổng tài sản",
    "tài sản ngắn hạn",
    "tài sản dài hạn",
    "nợ phải trả",
    "nợ ngắn hạn",
    "nợ dài hạn",
    "vốn chủ sở hữu",
    "hàng tồn kho",
    "tiền và tương đương tiền",
    "lưu chuyển tiền",
    "dòng tiền",
    "chi phí lãi vay",
    "giá vốn",
    "biên lợi nhuận",
    "roe",
    "roa",
    "eps",
    "ebit",
    "ebitda",
    "tỷ suất",
    "tỷ lệ",
    "hệ số",
    "chỉ số",
)

TEXT_FIRST_TERMS = (
    "chính sách",
    "thuyết minh",
    "giải thích",
    "mô tả",
    "rủi ro",
    "cam kết",
    "sự kiện",
    "kiểm toán",
    "ý kiến kiểm toán",
    "cơ sở lập",
    "nguyên tắc",
    "phương pháp",
)


def _join_text(values: list[Any]) -> str:
    return " ".join(value for value in values if isinstance(value, str)).casefold()


def should_prefer_table(*, intent: str, semantic_query: str | None, keywords: list[Any]) -> bool:
    """Return True when the task is likely asking for numeric report values."""

    if intent == "calculate":
        return True

    text = _join_text([semantic_query, *keywords])
    if not text:
        return False
    if any(term in text for term in TEXT_FIRST_TERMS):
        return False
    return any(term in text for term in TABLE_FIRST_TERMS)


def infer_required_chunk_type(
    *,
    intent: str,
    semantic_query: str | None,
    keywords: list[Any],
    current: str | None = None,
) -> str | None:
    """Preserve explicit choices, otherwise infer table for financial values."""

    if current in {"text", "table"}:
        return current
    if should_prefer_table(intent=intent, semantic_query=semantic_query, keywords=keywords):
        return "table"
    return None
