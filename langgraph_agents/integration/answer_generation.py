"""Grounded answer generation for retrieved financial-report evidence."""

from __future__ import annotations

import json
import math
import re
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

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


ANSWER_GENERATION_PROMPT = """
You answer the user's question using only the supplied evidence and calculation result.
Write a concise, clear answer in Vietnamese.

For a calculated result, include required_result_text verbatim and do not recalculate
or change the numeric result. If calculation status is not "calculated", state that
the calculation cannot be completed; never invent a calculated result. Explain missing
or ambiguous operands as insufficient evidence; never guess a number. For a search result, synthesize only
claims supported by the evidence. If the evidence is insufficient, say so explicitly.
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
Make clear which result belongs to which entity. If some entities are unresolved, state that
their result could not be verified instead of guessing. Citation metadata is returned separately
from this answer; do not invent citation IDs or citation markers.

Return exactly one JSON object with this schema:
{"answer": "final synthesized answer"}
""".strip()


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
            chunks.append(
                {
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
            )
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


def _invoke_answer(llm: BaseChatModel, payload: dict[str, Any]) -> dict[str, Any]:
    try:
        response = llm.invoke(
            [
                SystemMessage(content=ANSWER_GENERATION_PROMPT),
                HumanMessage(content=json.dumps(payload, ensure_ascii=False, indent=2)),
            ]
        )
    except Exception as error:
        raise AnswerGenerationModelError(
            f"Answer generation LLM call failed: {error}"
        ) from error
    content = response.content if isinstance(response.content, str) else json.dumps(response.content)
    content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip())
    try:
        result = json.loads(content)
    except json.JSONDecodeError as error:
        raise AnswerGenerationError(f"Answer generation returned invalid JSON: {error}") from error
    if (
        not isinstance(result, dict)
        or set(result) != {"answer", "cited_evidence_ids"}
        or not isinstance(result["answer"], str)
        or not result["answer"].strip()
        or not isinstance(result["cited_evidence_ids"], list)
        or any(not isinstance(item, str) for item in result["cited_evidence_ids"])
    ):
        raise AnswerGenerationError("Answer generation returned an invalid response schema.")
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
        result = _invoke_answer(llm, payload)
        if required_result_text is not None and required_result_text not in result["answer"]:
            raise AnswerGenerationError(
                "Generated answer did not preserve the calculated result text."
            )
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
    try:
        response = llm.invoke(
            [
                SystemMessage(content=ANSWER_AGGREGATION_PROMPT),
                HumanMessage(content=json.dumps(payload, ensure_ascii=False, indent=2)),
            ]
        )
    except Exception as error:
        raise AnswerGenerationModelError(
            f"Answer aggregation LLM call failed: {error}"
        ) from error

    content = response.content if isinstance(response.content, str) else json.dumps(response.content)
    content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip())
    try:
        result = json.loads(content)
    except json.JSONDecodeError as error:
        raise AnswerGenerationError(
            f"Answer aggregation returned invalid JSON: {error}"
        ) from error
    if (
        not isinstance(result, dict)
        or set(result) != {"answer"}
        or not isinstance(result["answer"], str)
        or not result["answer"].strip()
    ):
        raise AnswerGenerationError("Answer aggregation returned an invalid response schema.")

    answer = result["answer"].strip()
    record_agent_event(
        "answer_aggregation",
        "aggregate_answers",
        "output",
        {"answer": answer, "entity_count": len(entity_answers)},
    )
    return answer
