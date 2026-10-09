"""Shared financial-report field values."""

VALID_PERIODS = {"Q1", "Q2", "Q3", "Q4", "cả năm"}
VALID_REPORT_TYPES = {"hợp nhất", "riêng lẻ"}

PERIOD_ALIASES = {
    "cáº£ nÄƒm": "cả năm",
    "ca nam": "cả năm",
    "cả năm": "cả năm",
    "nam": "cả năm",
    "năm": "cả năm",
    "annual": "cả năm",
    "year": "cả năm",
    "q1": "Q1",
    "quý 1": "Q1",
    "quy 1": "Q1",
    "quý i": "Q1",
    "quy i": "Q1",
    "q2": "Q2",
    "quý 2": "Q2",
    "quy 2": "Q2",
    "quý ii": "Q2",
    "quy ii": "Q2",
    "q3": "Q3",
    "quý 3": "Q3",
    "quy 3": "Q3",
    "quý iii": "Q3",
    "quy iii": "Q3",
    "q4": "Q4",
    "quý 4": "Q4",
    "quy 4": "Q4",
    "quý iv": "Q4",
    "quy iv": "Q4",
}

REPORT_TYPE_ALIASES = {
    "há»£p nháº¥t": "hợp nhất",
    "hợp nhất": "hợp nhất",
    "hop nhat": "hợp nhất",
    "consolidated": "hợp nhất",
    "riÃªng láº»": "riêng lẻ",
    "riêng lẻ": "riêng lẻ",
    "rieng le": "riêng lẻ",
    "separate": "riêng lẻ",
    "standalone": "riêng lẻ",
}


def _lookup_alias(aliases: dict[str, str], value: str) -> str:
    if value in aliases:
        return aliases[value]
    casefolded_aliases = {key.casefold(): normalized for key, normalized in aliases.items()}
    return casefolded_aliases.get(value.casefold(), value)


def normalize_reporting_period(value: object) -> object:
    """Normalize LLM reporting-period variants to the public schema values."""

    if value is None:
        return None
    if not isinstance(value, str):
        return value
    normalized = value.strip()
    if not normalized:
        return None
    return _lookup_alias(PERIOD_ALIASES, normalized)


def normalize_report_type(value: object) -> object:
    """Normalize LLM report-type variants to the public schema values."""

    if value is None:
        return None
    if not isinstance(value, str):
        return value
    normalized = value.strip()
    if not normalized:
        return None
    return _lookup_alias(REPORT_TYPE_ALIASES, normalized)
