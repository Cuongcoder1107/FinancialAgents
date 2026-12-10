"""Grounded answer generation for retrieved financial-report evidence."""

from __future__ import annotations

import json
import math
import re
from decimal import Decimal
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from langgraph_agents.shared.schema import normalize_reporting_period
from langgraph_agents.solving.run_log import record_agent_event


class AnswerGenerationError(RuntimeError):
    """Raised when answer generation fails or returns invalid output."""


class AnswerGenerationModelError(AnswerGenerationError):
    """Raised when the upstream chat model call fails."""


def _formatted_calculation_result(calculation: dict[str, Any] | None) -> str | None:
    if not calculation or calculation.get("status") != "calculated":
        return None
    value = calculation.get("value")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise AnswerGenerationError("Solving returned an invalid numeric result.")
    unit = calculation.get("unit") or ""
    if unit == "%":
        return f"{value:.2f}%"
    if unit == "ngày":
        return f"{value:.2f} ngày"
    if unit == "lần":
        return f"{value:.4f} lần"
    return f"{value:.4f} {unit}".strip()


def _format_operand(value: str | int | float) -> str:
    whole, _, fraction = format(Decimal(str(value)), ",f").partition(".")
    fraction = fraction.rstrip("0")
    return whole.replace(",", ".") + (f",{fraction}" if fraction else "")


def calculation_details(formula_plan: dict[str, Any], result: dict[str, Any]) -> str:
    """Display recorded inputs and substitute normalized values in the registered formula."""
    values = result.get("operand_values") or {}
    units = result.get("operand_units") or {}
    inputs = result.get("calculator_inputs") or {}
    lines = []
    for operand in formula_plan.get("operands", []):
        name = operand["name"]
        if name in values:
            label = operand["description"].split(";")[0].split(". ")[0].rstrip(".")
            amount = f"{_format_operand(values[name])} {units.get(name) or ''}".strip()
            lines.append(f"- {label}: **{amount}**")
    formula = formula_plan.get("formula")
    if formula and inputs:
        names = re.findall(r"[a-zA-Z_]\w*", formula)
        if set(names) <= inputs.keys():
            expression = re.sub(r"[a-zA-Z_]\w*", lambda match: _format_operand(inputs[match[0]]), formula)
            expression = expression.replace("/", "÷").replace("*", "×")
            lines.append(f"- Thay số theo đơn vị cơ sở: {expression} = **{_formatted_calculation_result(result)}**.")
    return "\n".join(lines)


ANSWER_GENERATION_PROMPT = """
You answer the user's question using only the supplied evidence and calculation result.
Write a concise, clear answer in Vietnamese.

For a calculated result, include required_result_text verbatim and do not recalculate
or change the numeric result. If calculation status is not "calculated", state that
the calculation cannot be completed; never invent a calculated result. Explain missing
or ambiguous operands as insufficient evidence; never guess a number. For a search result, synthesize only
claims supported by the evidence. If the evidence is insufficient, say so explicitly.
When reporting a value from a table, use the source row's full financial line-item
label and pair the value with its column's period. Keep qualifiers such as "thuần",
"hợp nhất", and "của công ty mẹ". Similar rows are distinct measures even if their
values round to similar amounts. For example, values from "Doanh thu thuần từ bán
hàng hóa" must be labeled "doanh thu thuần từ bán hàng hóa" in the answer.
The report year identifies the document, not the year of every value in it.
Use the year in the column heading or the supplied column_periods. If a comparison
table has no identifiable reporting year for a value, omit it from a year-specific
answer. For comparison questions, report the requested years only. If this evidence
supports only one requested year, provide that year's value and state what is missing.
For example, in a 2022 annual report, "Năm nay" is 2022 and "Năm trước" is 2021.
When explaining a change in net revenue by component, use the corresponding net
component rows if available and keep their exact labels.
Select cited_evidence_ids only from evidence IDs supplied in this request. Do not cite
an ID that does not support the answer.

Return exactly one JSON object with this schema:
{"answer": "user-facing answer", "cited_evidence_ids": ["evidence-id"]}
If no evidence supports an answer, cited_evidence_ids must be [].
""".strip()

ANSWER_AGGREGATION_PROMPT = """
You synthesize approved answers for multiple entities into one concise Vietnamese response.
Use only the supplied question, entity descriptions, approved answers, and unresolved entity
statuses. Do not add facts, calculate new values, or change values from the approved answers.
Preserve the full financial line-item labels associated with the numbers in the approved
answers, including qualifiers such as "thuần", "hợp nhất", and "của công ty mẹ".
Use each full label next to its own amount, even when listing multiple components
in one sentence. For example, write "doanh thu thuần từ bán hàng hóa" and
"doanh thu thuần từ bán thành phẩm"; do not shorten these to "doanh thu từ bán hàng
hóa" or just "bán thành phẩm".
Make clear which result belongs to which entity. If some entities are unresolved, state that
their result could not be verified instead of guessing. Citation metadata is returned separately
from this answer; do not invent citation IDs or citation markers.
Use the year explicitly attached to each value in the approved answers. An entity's
report year identifies a document, not the period of each number quoted from it.
Compare only values for the requested years. Treat values as conflicting only when
the financial line item, reporting period, and scope all match.

Return exactly one JSON object with this schema:
{"answer": "final synthesized answer"}
""".strip()


def _column_periods(chunk: dict[str, Any]) -> dict[str, int]:
    year = chunk.get("report_year")
    if type(year) is not int or not 1900 <= year <= 2100:
        return {}
    if normalize_reporting_period(chunk.get("reporting_period")) != "cả năm":
        return {}
    text = chunk.get("text")
    if not isinstance(text, str):
        return {}
    cells = re.findall(r"<t[dh]\b[^>]*>\s*([^<]+?)\s*</t[dh]>", text, re.IGNORECASE)
    labels = {cell.casefold() for cell in cells}
    return {
        label: period
        for label, period in (("Năm nay", year), ("Năm trước", year - 1))
        if label.casefold() in labels
    }


def _evidence_chunks(retrieval_result: dict[str, Any]) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    seen: set[str] = set()
    for group in retrieval_result.get("evidence_groups", []):
        if not isinstance(group, dict):
            continue
        for chunk in group.get("chunks", []):
            if not isinstance(chunk, dict):
                continue
            evidence_id = chunk.get("chunk_id")
            if not isinstance(evidence_id, str) or evidence_id in seen:
                continue
            seen.add(evidence_id)
            evidence = {
                key: chunk[key]
                for key in (
                    "chunk_id",
                    "source",
                    "page_start",
                    "page_end",
                    "report_year",
                    "reporting_period",
                    "report_type",
                    "table_unit",
                    "table_header",
                    "matched_table_rows",
                    "table_description",
                    "text",
                )
                if key in chunk
            }
            column_periods = _column_periods(chunk)
            if column_periods:
                evidence["column_periods"] = column_periods
            chunks.append(evidence)
    return chunks


def _public_citations(
    evidence_ids: list[str], chunks_by_id: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    return [
        {
            "evidence_id": evidence_id,
            **{
                key: chunks_by_id[evidence_id][key]
                for key in (
                    "source",
                    "page_start",
                    "page_end",
                    "report_year",
                    "reporting_period",
                    "report_type",
                    "table_unit",
                )
                if key in chunks_by_id[evidence_id]
            },
        }
        for evidence_id in evidence_ids
    ]


def _invoke_json_answer(
    llm: BaseChatModel,
    payload: dict[str, Any],
    *,
    prompt: str,
    agent: str,
    step: str,
    label: str,
    fields: set[str],
) -> dict[str, Any]:
    request = json.dumps(payload, ensure_ascii=False, indent=2)
    for attempt in range(1, 3):
        instruction = prompt
        if attempt == 2:
            instruction += (
                " The previous response did not match the JSON schema. "
                "Put all Vietnamese prose inside the answer string. "
                "Start with { and end with }. Return no text outside the object."
            )
        try:
            response = llm.invoke(
                [SystemMessage(content=instruction), HumanMessage(content=request)]
            )
        except Exception as error:
            raise AnswerGenerationModelError(f"{label} LLM call failed: {error}") from error

        content = response.content
        if not isinstance(content, str):
            content = "".join(
                block if isinstance(block, str) else block["text"]
                for block in content
                if isinstance(block, str)
                or (isinstance(block, dict) and isinstance(block.get("text"), str))
            )
        content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip())
        try:
            result = json.loads(content)
        except json.JSONDecodeError as error:
            record_agent_event(agent, step, "json_error", {
                "attempt": attempt,
                "offset": error.pos,
                "content_length": len(content),
                "finish_reason": response.response_metadata.get("finish_reason"),
            })
            if attempt == 2:
                raise AnswerGenerationError(f"{label} returned invalid JSON: {error}") from error
            continue

        if (
            isinstance(result, dict)
            and set(result) == fields
            and isinstance(result["answer"], str)
            and result["answer"].strip()
            and (
                "cited_evidence_ids" not in fields
                or (
                    isinstance(result["cited_evidence_ids"], list)
                    and all(isinstance(item, str) for item in result["cited_evidence_ids"])
                )
            )
        ):
            return result
        record_agent_event(agent, step, "validation_error", {"attempt": attempt})
    raise AnswerGenerationError(f"{label} returned an invalid response schema.")


def _invoke_answer(llm: BaseChatModel, payload: dict[str, Any]) -> dict[str, Any]:
    result = _invoke_json_answer(
        llm,
        payload,
        prompt=ANSWER_GENERATION_PROMPT,
        agent="answer_generation",
        step="generate_answer",
        label="Answer generation",
        fields={"answer", "cited_evidence_ids"},
    )
    return {
        "answer": result["answer"].strip(),
        "cited_evidence_ids": list(dict.fromkeys(result["cited_evidence_ids"])),
    }


def generate_answer(state: dict[str, Any], *, llm: BaseChatModel) -> dict[str, Any]:
    """Generate a user-facing response for the current retrieved entity."""

    item = state["queue"][state["cursor"] - 1]
    entity_index = item["entity_index"]
    retrieval_result = (state.get("retrievals") or [])[-1]
    solving_result = next(
        (
            result
            for result in reversed(state.get("solvings") or [])
            if result.get("entity_index") == entity_index
        ),
        None,
    )
    chunks = _evidence_chunks(retrieval_result)
    payload = {
        "question": state["question"],
        "entity": item["entity"],
        "intent": item["entity_plan"]["intent"],
        "evidence": chunks,
        "calculation": (
            {
                key: solving_result.get(key)
                for key in (
                    "status",
                    "metric",
                    "value",
                    "unit",
                    "operand_values",
                    "operand_units",
                    "calculator_inputs",
                    "missing_operands",
                    "ambiguous_operands",
                    "citations",
                    "error",
                )
                if key in solving_result
            }
            if solving_result is not None
            else None
        ),
    }
    required_result_text = _formatted_calculation_result(solving_result)
    if required_result_text is not None:
        payload["calculation"]["required_result_text"] = required_result_text
    record_agent_event("answer_generation", "generate_answer", "input", payload)

    if retrieval_result.get("status") == "failed":
        generated = {
            "answer": "Không thể truy xuất dữ liệu cần thiết để trả lời câu hỏi này.",
            "citations": [],
            "status": "failed",
        }
    elif not chunks:
        generated = {
            "answer": "Chưa thể trả lời vì chưa truy xuất được bằng chứng phù hợp.",
            "citations": [],
            "status": "needs_evidence",
        }
    elif item["entity_plan"]["intent"] == "calculate" and (
        solving_result is None or solving_result.get("status") != "calculated"
    ):
        chunks_by_id = {chunk["chunk_id"]: chunk for chunk in chunks}
        citations: list[dict[str, Any]] = []
        if solving_result is not None:
            citation_ids = [
                citation.get("evidence_id")
                for citation in solving_result.get("citations", [])
                if isinstance(citation, dict)
            ]
            invalid_ids = [
                evidence_id
                for evidence_id in citation_ids
                if not isinstance(evidence_id, str) or evidence_id not in chunks_by_id
            ]
            if invalid_ids:
                raise AnswerGenerationError(
                    f"Solving citation IDs are not present in retrieved evidence: {invalid_ids!r}."
                )
            citations = _public_citations(list(dict.fromkeys(citation_ids)), chunks_by_id)
        missing_operands = (
            solving_result.get("missing_operands", []) if solving_result is not None else []
        )
        ambiguous_operands = (
            solving_result.get("ambiguous_operands", []) if solving_result is not None else []
        )
        reasons = []
        if missing_operands:
            reasons.append(f"thiếu dữ liệu cho: {', '.join(missing_operands)}")
        if ambiguous_operands:
            reasons.append("một hoặc nhiều operand có dữ liệu chưa rõ ràng")
        reason_text = f" ({'; '.join(reasons)})" if reasons else ""
        generated = {
            "answer": f"Chưa thể tính chỉ tiêu này vì dữ liệu chưa đủ hoặc chưa xác định được{reason_text}.",
            "citations": citations,
            "status": solving_result.get("status", "needs_data")
            if solving_result is not None
            else "needs_data",
        }
    else:
        if required_result_text is not None:
            entity = item["entity"]
            company = entity.get("company_code") or entity.get("company_name")
            scope = f" của {company}" if company else ""
            if entity.get("report_year"):
                period = normalize_reporting_period(entity.get("reporting_period"))
                if period and period != "cả năm":
                    scope += f" {period}"
                scope += f" năm {entity['report_year']}"
            metric = solving_result["metric"]
            heading = f"{metric[0].upper()}{metric[1:]}{scope} là **{required_result_text}**."
            if (
                item["entity_plan"].get("metric_key") in {"revenue_growth", "net_profit_growth"}
                and normalize_reporting_period(entity.get("reporting_period")) == "cả năm"
                and isinstance(entity.get("report_year"), int)
            ):
                value = solving_result["value"]
                change = "Giảm" if value < 0 else "Tăng" if value > 0 else "Không đổi"
                heading += f" {change} so với năm {entity['report_year'] - 1}."
            result = {
                "answer": heading,
                "cited_evidence_ids": [
                    citation["evidence_id"] for citation in solving_result.get("citations", [])
                ],
            }
            details = calculation_details(item["entity_plan"].get("formula_plan") or {}, solving_result)
            if details:
                result["answer"] += f"\n\n**Cách tính**\n\n{details}"
        else:
            result = _invoke_answer(llm, payload)
        chunks_by_id = {chunk["chunk_id"]: chunk for chunk in chunks}
        invalid_ids = [
            evidence_id
            for evidence_id in result["cited_evidence_ids"]
            if evidence_id not in chunks_by_id
        ]
        if invalid_ids:
            raise AnswerGenerationError(
                f"Generated answer cites evidence not supplied to the model: {invalid_ids!r}."
            )
        cited_ids = list(result["cited_evidence_ids"])
        if chunks and not cited_ids:
            raise AnswerGenerationError(
                "Generated answer must cite at least one supplied evidence item."
            )
        if solving_result is not None:
            for citation in solving_result.get("citations", []):
                evidence_id = citation.get("evidence_id")
                if not isinstance(evidence_id, str) or evidence_id not in chunks_by_id:
                    raise AnswerGenerationError(
                        f"Solving citation {evidence_id!r} is not present in retrieved evidence."
                    )
                if evidence_id not in cited_ids:
                    cited_ids.append(evidence_id)
        generated = {
            "answer": result["answer"],
            "citations": _public_citations(cited_ids, chunks_by_id),
            "status": "generated",
        }

    generated["entity_index"] = entity_index
    output = {"generated_answers": [generated]}
    record_agent_event("answer_generation", "generate_answer", "output", output)
    return output


def aggregate_entity_answers(
    *,
    question: str,
    entity_answers: list[dict[str, Any]],
    unresolved_entities: list[dict[str, Any]],
    llm: BaseChatModel,
) -> str:
    """Synthesize reviewed per-entity answers without changing their citations."""

    payload = {
        "question": question,
        "approved_entity_answers": entity_answers,
        "unresolved_entities": unresolved_entities,
    }
    record_agent_event("answer_aggregation", "aggregate_answers", "input", payload)
    result = _invoke_json_answer(
        llm,
        payload,
        prompt=ANSWER_AGGREGATION_PROMPT,
        agent="answer_aggregation",
        step="aggregate_answers",
        label="Answer aggregation",
        fields={"answer"},
    )

    answer = result["answer"].strip()
    approved_text = "\n\n".join(item["answer"] for item in entity_answers)
    if _drops_net_revenue_label(answer, approved_text):
        record_agent_event(
            "answer_aggregation", "aggregate_answers", "validation_error",
            {"reason": "net_revenue_label_shortened"},
        )
        answer = approved_text
    record_agent_event(
        "answer_aggregation",
        "aggregate_answers",
        "output",
        {"answer": answer, "entity_count": len(entity_answers)},
    )
    return answer


def _drops_net_revenue_label(answer: str, approved_text: str) -> bool:
    """Catch shortened product and service revenue labels in a synthesized answer."""

    for component in ("bán hàng hóa", "bán thành phẩm", "cung cấp dịch vụ"):
        qualified = rf"doanh thu thuần (?:từ |về )?{component}"
        unqualified = rf"doanh thu (?:từ |về )?{component}"
        if not re.search(qualified, approved_text, re.IGNORECASE):
            continue
        if re.search(unqualified, approved_text, re.IGNORECASE):
            continue
        if re.search(unqualified, answer, re.IGNORECASE):
            return True
        # Remove full labels before looking for shorthand in a list of components.
        remaining = re.sub(qualified, "", answer, flags=re.IGNORECASE)
        if re.search(
            rf"(?:và |,\s*){component}\s*\(?\s*(?:giảm|tăng|[\d~])",
            remaining,
            re.IGNORECASE,
        ):
            return True
    return False
