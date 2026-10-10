"""Solve one financial calculation from caller-supplied retrieval evidence."""

from __future__ import annotations

import json
import logging
import re
from decimal import Decimal, InvalidOperation
from typing import Any

from agents.shared.llm_client import LLMClientError, chat_json, load_dotenv
from agents.solving.schema import CITATION_KEYS, NON_EVIDENCE_ARGUMENTS, PLAN_KEYS, SOLVING_PLAN_STATUSES
from skills.solving_prompt import SOLVING_SYSTEM_PROMPT
from tools.calculator import SOLVING_TOOLS_BY_NAME


LOGGER = logging.getLogger(__name__)

NUMBER_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])\(?-?\d[\d.,]*\)?"
    r"(?:\s*(?:nghìn|ngàn|triệu|tỷ|ty|nghìn đồng|ngàn đồng|triệu đồng|tỷ đồng))?"
    r"(?![A-Za-z0-9])",
    re.IGNORECASE,
)
UNIT_MULTIPLIERS = {
    "nghìn": Decimal("1000"),
    "ngàn": Decimal("1000"),
    "triệu": Decimal("1000000"),
    "tỷ": Decimal("1000000000"),
    "ty": Decimal("1000000000"),
}


class SolvingAgentError(RuntimeError):
    """Raised when the solver cannot produce a valid calculation plan."""


def _preview(value: Any, *, max_chars: int = 240) -> str:
    text = str(value)
    text = " ".join(text.split())
    if len(text) <= max_chars:
        return text
    return f"{text[: max_chars - 3].rstrip()}..."


def _normalize_evidence(evidence: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not isinstance(evidence, list):
        raise SolvingAgentError("evidence must be a list of evidence objects.")

    normalized = []
    seen_ids = set()
    for index, item in enumerate(evidence):
        if not isinstance(item, dict):
            raise SolvingAgentError(f"evidence[{index}] must be an object.")
        evidence_id = item.get("evidence_id")
        text = item.get("raw_text", item.get("text"))
        if not isinstance(evidence_id, str) or not evidence_id.strip():
            raise SolvingAgentError(f"evidence[{index}].evidence_id must be non-empty.")
        if evidence_id in seen_ids:
            raise SolvingAgentError(f"Duplicate evidence_id: {evidence_id}.")
        if not isinstance(text, str) or not text.strip():
            raise SolvingAgentError(f"evidence[{index}] must contain raw_text or text.")
        seen_ids.add(evidence_id)
        normalized.append(
            {
                "evidence_id": evidence_id,
                "text": text,
                "source": item.get("source"),
                "company_code": item.get("company_code"),
                "company_name": item.get("company_name"),
                "report_year": item.get("report_year"),
                "reporting_period": item.get("reporting_period"),
                "report_type": item.get("report_type"),
                "page_start": item.get("page_start"),
                "page_end": item.get("page_end"),
                "table_description": item.get("table_description"),
                "table_unit": item.get("table_unit"),
            }
        )
    return normalized


def _tool_specs() -> list[dict[str, Any]]:
    specs = []
    for name, tool in SOLVING_TOOLS_BY_NAME.items():
        specs.append(
            {
                "name": name,
                "description": tool.description,
                "input_schema": tool.args_schema.model_json_schema(),
            }
        )
    return specs


def _build_messages(
    question: str,
    evidence: list[dict[str, Any]],
    operand_evidence_groups: list[dict[str, Any]] | None = None,
) -> list[dict[str, str]]:
    user_payload = {
        "question": question,
        "available_tools": _tool_specs(),
        "evidence": evidence,
        "operand_evidence_groups": operand_evidence_groups or [],
    }
    return [
        {"role": "system", "content": SOLVING_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": json.dumps(user_payload, ensure_ascii=False, indent=2),
        },
    ]


# Imported here so callers/tests can replace the prompt without coupling to the skills module.
def _parse_financial_number(token: str) -> Decimal | None:
    value = re.split(r"\s+(?:nghìn|ngàn|triệu|tỷ|ty)(?:\s+đồng)?\b", token.strip(), maxsplit=1, flags=re.IGNORECASE)[0]
    negative = value.startswith("(") and value.endswith(")")
    value = value.strip("()").replace(" ", "")
    while value.endswith((".", ",")):
        value = value[:-1]
    if not value:
        return None

    if "." in value and "," in value:
        if value.rfind(",") > value.rfind("."):
            value = value.replace(".", "").replace(",", ".")
        else:
            value = value.replace(",", "")
    elif "." in value or "," in value:
        separator = "." if "." in value else ","
        groups = value.split(separator)
        if len(groups) > 1 and all(len(group) == 3 for group in groups[1:]):
            value = "".join(groups)
        elif separator == ",":
            value = value.replace(",", ".")

    try:
        number = Decimal(value)
    except InvalidOperation:
        return None
    return -number if negative else number


def _financial_number_candidates(token: str) -> set[Decimal]:
    parsed = _parse_financial_number(token)
    if parsed is None:
        return set()

    candidates = {parsed}
    normalized_token = token.casefold()
    for unit, multiplier in UNIT_MULTIPLIERS.items():
        if re.search(rf"\b{re.escape(unit)}\b", normalized_token):
            candidates.add(parsed * multiplier)
            break
    return candidates


def _quote_contains_number(quote: str, expected: Any) -> bool:
    if isinstance(expected, bool) or not isinstance(expected, (int, float, Decimal)):
        return False
    try:
        expected_number = Decimal(str(expected))
    except InvalidOperation:
        return False
    for match in NUMBER_PATTERN.finditer(quote):
        if expected_number in _financial_number_candidates(match.group(0)):
            return True
    return False


def _html_rows(text: str) -> list[str]:
    rows = re.findall(r"<tr\b[^>]*>.*?</tr>", text, flags=re.IGNORECASE | re.DOTALL)
    return rows or [text]


def _row_with_quote_and_number(quote: str, source_text: str, expected: Any) -> str | None:
    quote_tokens = _word_tokens(quote)
    quote_numbers = _numbers_in_text(quote)
    normalized_quote = _normalize_text(quote)
    for row in _html_rows(source_text):
        normalized_row = _normalize_text(row)
        if normalized_quote and normalized_quote in normalized_row and _quote_contains_number(row, expected):
            LOGGER.debug(
                "[solving] expanded citation by exact row match expected=%s quote=%s row=%s",
                expected,
                _preview(quote),
                _preview(row),
            )
            return row
        row_tokens = _word_tokens(row)
        if quote_tokens and quote_tokens <= row_tokens and _quote_contains_number(row, expected):
            LOGGER.debug(
                "[solving] expanded citation by token row match expected=%s quote=%s row=%s",
                expected,
                _preview(quote),
                _preview(row),
            )
            return row
        if quote_numbers and quote_numbers <= _numbers_in_text(row) and _quote_contains_number(row, expected):
            LOGGER.debug(
                "[solving] expanded citation by numeric row match expected=%s quote=%s row=%s",
                expected,
                _preview(quote),
                _preview(row),
            )
            return row
    return None


def _normalize_text(text: str) -> str:
    return " ".join(text.split()).casefold()


def _numbers_in_text(text: str) -> set[Decimal]:
    numbers: set[Decimal] = set()
    for match in NUMBER_PATTERN.finditer(text):
        numbers.update(_financial_number_candidates(match.group(0)))
    return numbers


def _word_tokens(text: str) -> set[str]:
    return {
        token.casefold()
        for token in re.findall(r"[A-Za-zÀ-ỹ]{3,}", text, flags=re.UNICODE)
        if token.casefold() not in {"table", "tr", "td"}
    }


def _quote_is_supported_by_evidence(quote: str, source_text: str) -> bool:
    normalized_quote = _normalize_text(quote)
    normalized_source = _normalize_text(source_text)
    if normalized_quote in normalized_source:
        return True

    quote_numbers = _numbers_in_text(quote)
    if quote_numbers and not quote_numbers <= _numbers_in_text(source_text):
        return False

    quote_tokens = _word_tokens(quote)
    if not quote_tokens:
        return bool(quote_numbers)
    source_tokens = _word_tokens(source_text)
    return len(quote_tokens & source_tokens) >= max(1, min(3, len(quote_tokens)))


def _validate_plan(plan: Any, evidence: list[dict[str, Any]]) -> dict[str, Any]:
    if not isinstance(plan, dict):
        raise SolvingAgentError("Solver response must be a JSON object.")
    missing_keys = PLAN_KEYS - set(plan)
    unknown_keys = set(plan) - PLAN_KEYS
    if missing_keys or unknown_keys:
        raise SolvingAgentError(
            f"Invalid solver response keys. Missing={missing_keys}, unknown={unknown_keys}."
        )

    status = plan["status"]
    if status not in SOLVING_PLAN_STATUSES:
        raise SolvingAgentError(f"Invalid solver plan status: {status!r}.")
    for key in ("metric", "formula", "explanation"):
        if not isinstance(plan[key], str):
            raise SolvingAgentError(f"{key} must be a string.")
    if not isinstance(plan["missing_fields"], list) or any(
        not isinstance(field, str) or not field.strip() for field in plan["missing_fields"]
    ):
        raise SolvingAgentError("missing_fields must be a list of non-empty strings.")
    if not isinstance(plan["arguments"], dict) or not isinstance(plan["citations"], list):
        raise SolvingAgentError("arguments must be an object and citations must be a list.")

    if status != "ready":
        if plan["tool_name"] is not None or plan["arguments"] or plan["citations"]:
            raise SolvingAgentError("Non-ready plans must not contain a tool call.")
        if status == "needs_data" and not plan["missing_fields"]:
            raise SolvingAgentError("needs_data plans must identify missing_fields.")
        return plan

    if plan["missing_fields"]:
        raise SolvingAgentError("Ready plans must not contain missing_fields.")
    tool_name = plan["tool_name"]
    if not isinstance(tool_name, str) or tool_name not in SOLVING_TOOLS_BY_NAME:
        raise SolvingAgentError(f"Unknown calculator tool: {tool_name!r}.")

    tool = SOLVING_TOOLS_BY_NAME[tool_name]
    schema = tool.args_schema.model_json_schema()
    allowed_arguments = set(schema.get("properties", {}))
    required_arguments = set(schema.get("required", []))
    supplied_arguments = set(plan["arguments"])
    if supplied_arguments - allowed_arguments or required_arguments - supplied_arguments:
        raise SolvingAgentError(
            f"Invalid arguments for {tool_name}. Missing={required_arguments - supplied_arguments}, "
            f"unknown={supplied_arguments - allowed_arguments}."
        )

    evidence_by_id = {item["evidence_id"]: item for item in evidence}
    citations_by_argument: dict[str, list[dict[str, Any]]] = {}
    for citation in plan["citations"]:
        if not isinstance(citation, dict) or set(citation) != CITATION_KEYS:
            raise SolvingAgentError("Each citation must contain argument_name, evidence_id and quote.")
        argument_name = citation["argument_name"]
        evidence_id = citation["evidence_id"]
        quote = citation["quote"]
        if argument_name not in supplied_arguments:
            raise SolvingAgentError(f"Citation references unknown argument {argument_name!r}.")
        if evidence_id not in evidence_by_id:
            raise SolvingAgentError(f"Citation references unavailable evidence_id {evidence_id!r}.")
        if not isinstance(quote, str) or not quote.strip():
            raise SolvingAgentError("Citation quote must be non-empty.")
        source_text = evidence_by_id[evidence_id]["text"]
        if not _quote_is_supported_by_evidence(quote, source_text):
            raise SolvingAgentError(f"Citation quote is not present in evidence {evidence_id!r}.")
        if argument_name not in NON_EVIDENCE_ARGUMENTS:
            expected_argument = plan["arguments"][argument_name]
            if not _quote_contains_number(quote, expected_argument):
                expanded_quote = _row_with_quote_and_number(quote, source_text, expected_argument)
                if expanded_quote is None:
                    raise SolvingAgentError(
                        f"Citation for {argument_name!r} does not contain the supplied numeric value."
                    )
                citation["quote"] = expanded_quote
        citations_by_argument.setdefault(argument_name, []).append(citation)

    uncited_arguments = supplied_arguments - NON_EVIDENCE_ARGUMENTS - set(citations_by_argument)
    if uncited_arguments:
        raise SolvingAgentError(f"Calculator arguments lack evidence citations: {uncited_arguments}.")
    return plan


def _result_unit(tool_name: str) -> str:
    if tool_name == "calculate_days_sales_outstanding":
        return "ngày"
    if tool_name in {"calculate_debt_to_asset_ratio", "calculate_gross_margin", "calculate_net_margin", "calculate_roa", "calculate_roe"}:
        return "%"
    if tool_name in {"calculate_current_ratio", "calculate_quick_ratio", "calculate_cash_ratio", "calculate_debt_to_equity_ratio", "calculate_interest_coverage", "calculate_inventory_turnover", "calculate_receivables_turnover", "calculate_total_asset_turnover"}:
        return "lần"
    raise SolvingAgentError(f"No result unit configured for {tool_name!r}.")


def _public_citations(
    citations: list[dict[str, Any]], evidence: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    evidence_by_id = {item["evidence_id"]: item for item in evidence}
    result = []
    seen = set()
    for citation in citations:
        key = (citation["argument_name"], citation["evidence_id"], citation["quote"])
        if key in seen:
            continue
        seen.add(key)
        source = evidence_by_id[citation["evidence_id"]]
        result.append(
            {
                **citation,
                "source": source["source"],
                "page_start": source["page_start"],
                "page_end": source["page_end"],
                "company_code": source["company_code"],
                "report_year": source["report_year"],
                "reporting_period": source["reporting_period"],
                "report_type": source["report_type"],
                "table_unit": source.get("table_unit"),
            }
        )
    return result


def _not_ready_result(question: str, plan: dict[str, Any]) -> dict[str, Any]:
    status = "needs_data" if plan["status"] == "needs_data" else "unsupported"
    return {
        "status": status,
        "question": question,
        "metric": plan["metric"],
        "formula": plan["formula"],
        "tool_name": None,
        "arguments": {},
        "result": None,
        "result_unit": None,
        "citations": [],
        "missing_fields": plan["missing_fields"],
        "explanation": plan["explanation"],
        "error": None,
    }


def solve_financial_question(
    question: str,
    evidence: list[dict[str, Any]],
    *,
    operand_evidence_groups: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Plan and execute one calculator call using only caller-supplied evidence.

    The caller owns database access, session isolation, graph routing, and persistence.
    Evidence objects require ``evidence_id`` and either ``raw_text`` or ``text``.
    """
    if not isinstance(question, str) or not question.strip():
        raise SolvingAgentError("question must be a non-empty string.")
    normalized_evidence = _normalize_evidence(evidence)
    question = question.strip()
    if not normalized_evidence:
        return {
            "status": "needs_data",
            "question": question,
            "metric": None,
            "formula": None,
            "tool_name": None,
            "arguments": {},
            "result": None,
            "result_unit": None,
            "citations": [],
            "missing_fields": ["retrieval evidence"],
            "explanation": "Chưa có evidence để xác định các input cần tính.",
            "error": None,
        }

    load_dotenv()
    try:
        raw_plan = chat_json(
            agent="solving",
            messages=_build_messages(question, normalized_evidence, operand_evidence_groups),
            max_tokens=700,
            title="Financial report solving agent",
        )
    except LLMClientError as error:
        raise SolvingAgentError(str(error)) from error

    plan = _validate_plan(raw_plan, normalized_evidence)
    if plan["status"] != "ready":
        return _not_ready_result(question, plan)

    tool_name = plan["tool_name"]
    tool = SOLVING_TOOLS_BY_NAME[tool_name]
    citations = _public_citations(plan["citations"], normalized_evidence)
    try:
        result = tool.invoke(plan["arguments"])
    except (TypeError, ValueError) as error:
        return {
            "status": "error",
            "question": question,
            "metric": plan["metric"],
            "formula": plan["formula"],
            "tool_name": tool_name,
            "arguments": plan["arguments"],
            "result": None,
            "result_unit": _result_unit(tool_name),
            "citations": citations,
            "missing_fields": [],
            "explanation": plan["explanation"],
            "error": str(error),
        }

    return {
        "status": "calculated",
        "question": question,
        "metric": plan["metric"],
        "formula": plan["formula"],
        "tool_name": tool_name,
        "arguments": plan["arguments"],
        "result": result,
        "result_unit": _result_unit(tool_name),
        "citations": citations,
        "missing_fields": [],
        "explanation": plan["explanation"],
        "error": None,
    }
