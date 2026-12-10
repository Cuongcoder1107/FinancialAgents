"""Expansion -> Retrieval -> Solving orchestration graph."""

from __future__ import annotations

import re
from operator import add
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

from langgraph_agents.expansion.graph import build_expansion_graph
from langgraph_agents.integration.expansion_retrieval import (
    ExpansionRetrievalInput,
    ExpansionRetrievalOutput,
    ExpansionRetrievalState,
    build_work_queue,
    expand,
    route_after_expand,
)
from langgraph_agents.expansion.validators import QueryExpansionError
from langgraph_agents.integration.answer_generation import (
    aggregate_entity_answers,
    calculation_details,
    generate_answer,
)
from langgraph_agents.reviewer.graph import review_entity as review_one_entity
from langgraph_agents.reviewer.state import ReviewIssue
from langgraph_agents.retrieval.graph import build_retrieval_graph
from langgraph_agents.shared.chat_model import build_chat_model
from langgraph_agents.shared.schema import normalize_reporting_period
from langgraph_agents.solving.graph import build_solving_graph
from langgraph_agents.solving.run_log import LoggedGraph, record_agent_event
from langgraph_agents.solving.validators import SolvingError


class ExpansionRetrievalSolvingState(ExpansionRetrievalState, total=False):
    solvings: Annotated[list[dict[str, Any]], add]
    generated_answers: Annotated[list[dict[str, Any]], add]
    review_round: int
    max_review_rounds: int
    review_history: Annotated[list[dict[str, Any]], add]
    aggregate_answer: str


def expand_for_review(
    state: ExpansionRetrievalSolvingState,
    *,
    expansion_graph: Any,
    max_review_rounds: int,
) -> dict[str, Any]:
    result = expand(state, expansion_graph=expansion_graph)
    requested_years = {int(year) for year in re.findall(r"\b\d{4}\b", state["question"])}
    opening_balance_labels = {"roe": "vốn chủ sở hữu", "roa": "tổng tài sản"}
    opening_balance_scopes = {
        (entity["company_code"], entity.get("report_type"), year - 1, opening_balance_labels[metric])
        for item in result["queue"]
        if (metric := item["entity_plan"].get("metric_key")) in opening_balance_labels
        for entity in (item["entity"],)
        if entity.get("company_code")
        and (year := entity.get("report_year")) in requested_years
        and normalize_reporting_period(entity.get("reporting_period")) == "cả năm"
    }
    queue = []
    for item in result["queue"]:
        entity = item["entity"]
        year = entity.get("report_year")
        scope = (entity.get("company_code"), entity.get("report_type"), year)
        search_text = (entity.get("key") or {}).get("semantic_query", "").casefold()
        if (
            item["entity_plan"]["intent"] == "search"
            and year not in requested_years
            and any(
                scope + (label,) in opening_balance_scopes and label in search_text
                for label in opening_balance_labels.values()
            )
            and normalize_reporting_period(entity.get("reporting_period")) == "cả năm"
        ):
            continue
        queue.append(item)
    return {
        **result,
        "queue": queue,
        "review_round": 1,
        "max_review_rounds": max_review_rounds,
        "review_history": [],
    }


def _latest_retrieval(state: ExpansionRetrievalSolvingState, entity_index: int) -> dict[str, Any]:
    return next(
        item
        for item in reversed(state.get("retrievals") or [])
        if item["entity_index"] == entity_index
    )


def _merge_retrieval_evidence(
    previous: dict[str, Any] | None,
    current: dict[str, Any],
) -> dict[str, Any]:
    if previous is None:
        return {**current, "latest_retrieval_status": current.get("status")}

    groups_by_key: dict[tuple[Any, Any], dict[str, Any]] = {}
    ordered_keys: list[tuple[Any, Any]] = []
    for group in [*(previous.get("evidence_groups") or []), *(current.get("evidence_groups") or [])]:
        key = (group.get("purpose"), group.get("operand_name"))
        if key not in groups_by_key:
            groups_by_key[key] = {**group, "chunks": []}
            ordered_keys.append(key)
        merged_group = groups_by_key[key]
        existing_by_id: dict[str, list[dict[str, Any]]] = {}
        for chunk in merged_group["chunks"]:
            existing_by_id.setdefault(chunk["chunk_id"], []).append(chunk)
        for chunk in group.get("chunks", []):
            evidence_id = chunk["chunk_id"]
            same_version = any(existing == chunk for existing in existing_by_id.get(evidence_id, []))
            if not same_version:
                merged_group["chunks"].append(chunk)
                existing_by_id.setdefault(evidence_id, []).append(chunk)

    groups = [groups_by_key[key] for key in ordered_keys]
    missing_operands = sorted(
        {
            group["operand_name"]
            for group in groups
            if group.get("purpose") == "operand" and not group.get("chunks")
        }
    )
    has_evidence = any(group.get("chunks") for group in groups)
    if current.get("status") == "failed":
        status = "failed"
    elif not has_evidence or missing_operands:
        status = "needs_evidence"
    else:
        status = "retrieved"
    return {
        **current,
        "status": status,
        "latest_retrieval_status": current.get("status"),
        "evidence_groups": groups,
        "missing_operands": missing_operands,
        "debug": {
            **(current.get("debug") or {}),
            "review_rounds_merged": True,
        },
    }


def retrieve_current_entity(
    state: ExpansionRetrievalSolvingState,
    *,
    retrieval_graph: Any,
) -> dict[str, Any]:
    item = state["queue"][state["cursor"]]
    payload = {"question": state["question"], **item}
    record_agent_event("expansion_retrieval_solving", "retrieve_entity", "input", payload)
    current = retrieval_graph.invoke(payload)["result"]
    previous = next(
        (
            result
            for result in reversed(state.get("retrievals") or [])
            if result["entity_index"] == item["entity_index"]
        ),
        None,
    )
    result = _merge_retrieval_evidence(previous, current)
    output = {"retrievals": [result]}
    record_agent_event("expansion_retrieval_solving", "retrieve_entity", "output", output)
    return output


def route_after_retrieval(state: ExpansionRetrievalSolvingState) -> str:
    retrieval = (state.get("retrievals") or [])[-1]
    if retrieval.get("status") == "failed":
        route = "generate_answer"
    elif retrieval.get("intent") == "calculate":
        route = "solve_entity"
    else:
        route = "generate_answer"
    record_agent_event(
        "expansion_retrieval_solving",
        "route_after_retrieval",
        "input",
        {"intent": retrieval.get("intent"), "status": retrieval.get("status")},
    )
    record_agent_event(
        "expansion_retrieval_solving", "route_after_retrieval", "output", {"next_node": route}
    )
    return route


def solve_current_entity(
    state: ExpansionRetrievalSolvingState, *, solving_graph: Any
) -> dict[str, Any]:
    item = state["queue"][state["cursor"]]
    retrieval_result = _latest_retrieval(state, item["entity_index"])
    payload = {
        "question": state["question"],
        "entity_index": item["entity_index"],
        "entity": item["entity"],
        "entity_plan": item["entity_plan"],
        "retrieval_result": retrieval_result,
    }
    record_agent_event("expansion_retrieval_solving", "solve_entity", "input", payload)
    try:
        result = solving_graph.invoke(
            payload
        )["result"]
    except SolvingError as error:
        record_agent_event(
            "solving",
            "solve_entity",
            "error",
            {"entity_index": item["entity_index"], "error": str(error)},
        )
        result = {
            "entity_index": item["entity_index"],
            "status": "failed",
            "error": str(error),
        }
    output = {"solvings": [result]}
    record_agent_event("expansion_retrieval_solving", "solve_entity", "output", output)
    return output


def generate_current_answer(
    state: ExpansionRetrievalSolvingState, *, answer_llm: Any
) -> dict[str, Any]:
    # Answer Generation selects cursor - 1, while this graph keeps the cursor on
    # the current entity until review finalizes it.
    return generate_answer({**state, "cursor": state["cursor"] + 1}, llm=answer_llm)


def review_current_entity(state: ExpansionRetrievalSolvingState) -> dict[str, Any]:
    item = state["queue"][state["cursor"]]
    entity_index = item["entity_index"]
    retrieval_result = _latest_retrieval(state, entity_index)
    draft_answer = next(
        answer
        for answer in reversed(state.get("generated_answers") or [])
        if answer["entity_index"] == entity_index
    )
    solving_result = next(
        (
            result
            for result in reversed(state.get("solvings") or [])
            if result["entity_index"] == entity_index
        ),
        None,
    )
    result = review_one_entity(
        question=state["question"],
        entity_index=entity_index,
        entity=item["entity"],
        entity_plan=item["entity_plan"],
        retrieval_result=retrieval_result,
        solving_result=solving_result,
        draft_answer=draft_answer,
        review_round=state["review_round"],
        max_review_rounds=state["max_review_rounds"],
        previous_issues=(
            state["review_history"][-1]["issues"]
            if state.get("review_history")
            and state["review_history"][-1]["entity_index"] == entity_index
            else []
        ),
    )
    record_agent_event("expansion_retrieval_solving", "review_entity", "output", result)
    return {"review_history": [result]}


def replan_for_retry(
    state: ExpansionRetrievalSolvingState,
    *,
    expansion_graph: Any,
) -> dict[str, Any]:
    item = state["queue"][state["cursor"]]
    latest_review = state["review_history"][-1]
    issues: list[ReviewIssue] = latest_review["issues"]
    payload = {
        "question": state["question"],
        "review_feedback": issues,
        "review_entity": item["entity"],
        "review_entity_plan": item["entity_plan"],
        "review_entity_index": item["entity_index"],
    }
    record_agent_event("expansion_retrieval_solving", "replan_for_retry", "input", payload)
    replanned = expansion_graph.invoke(payload)["result"]
    if replanned.get("entity_index") != item["entity_index"] or replanned.get("entity") != item["entity"]:
        raise QueryExpansionError(
            "Expansion retry replanning changed the current entity or entity_index."
        )
    new_plan = replanned.get("entity_plan")
    if not isinstance(new_plan, dict) or new_plan.get("intent") != item["entity_plan"]["intent"]:
        raise QueryExpansionError(
            "Expansion retry replanning changed or omitted the current intent."
        )
    if new_plan.get("metric_key") != item["entity_plan"].get("metric_key"):
        raise QueryExpansionError(
            "Expansion retry replanning changed the current calculation metric."
        )
    queue = list(state["queue"])
    queue[state["cursor"]] = {**item, "entity_plan": new_plan}
    result = {
        "queue": queue,
        "review_round": state["review_round"] + 1,
    }
    record_agent_event("expansion_retrieval_solving", "replan_for_retry", "output", result)
    return result


def route_after_review(state: ExpansionRetrievalSolvingState) -> str:
    decision = state["review_history"][-1]["decision"]
    return "replan_for_retry" if decision == "retry" else "advance_after_review"


def advance_after_review(state: ExpansionRetrievalSolvingState) -> dict[str, Any]:
    return {"cursor": state["cursor"] + 1, "review_round": 1}


def _latest_reviews_by_entity(
    state: ExpansionRetrievalSolvingState,
) -> dict[int, dict[str, Any]]:
    latest: dict[int, dict[str, Any]] = {}
    for review in state.get("review_history") or []:
        latest[review["entity_index"]] = review
    return latest


def route_after_advance(state: ExpansionRetrievalSolvingState) -> str:
    if state["cursor"] < len(state.get("queue") or []):
        return "retrieve_entity"
    latest_reviews = _latest_reviews_by_entity(state)
    has_approved_answer = any(
        review["decision"] == "approved"
        and isinstance(review.get("approved_answer"), dict)
        for review in latest_reviews.values()
    )
    if len(state.get("queue") or []) > 1 and has_approved_answer:
        return "aggregate_answers"
    return "finalize"


def _annual_calculation_comparison(
    question: str,
    approved_answers: list[dict[str, Any]],
    solvings: list[dict[str, Any]],
) -> str | None:
    if len(approved_answers) != 2:
        return None
    entities = [item["entity"] for item in approved_answers]
    if any(normalize_reporting_period(entity.get("reporting_period")) != "cả năm" for entity in entities):
        return None
    company = entities[0].get("company_code")
    if not company or any(
        entities[0].get(key) != entities[1].get(key) for key in ("company_code", "report_type")
    ):
        return None
    years = [entity.get("report_year") for entity in entities]
    if not all(isinstance(year, int) for year in years) or years[0] == years[1]:
        return None
    by_index = {result["entity_index"]: result for result in solvings}
    results = [by_index.get(item["entity_index"], {}) for item in approved_answers]
    if any(result.get("status") != "calculated" for result in results):
        return None
    metric = results[0]["metric"]
    unit = results[0]["unit"]
    if (results[1]["metric"], results[1]["unit"]) != (metric, unit):
        return None
    question = question.casefold()
    if unit == "%" and "điểm phần trăm" in question:
        scale, decimals, label, delta_label = 1, 2, "%", "điểm phần trăm"
    elif unit == "VND" and "tỷ đồng" in question and metric == "vốn lưu động ròng":
        scale, decimals, label, delta_label = 1e9, 2, " tỷ đồng", "tỷ đồng"
    elif unit == "lần" and metric == "tỷ số nợ trên vốn chủ sở hữu":
        scale, decimals, label, delta_label = 1, 4, " lần", None
    else:
        return None
    old, new = sorted(zip(years, (result["value"] for result in results)))
    answer = (
        f"{metric[0].upper()}{metric[1:]} của {company}:\n\n"
        f"- Năm {old[0]}: **{old[1] / scale:.{decimals}f}{label}**.\n"
        f"- Năm {new[0]}: **{new[1] / scale:.{decimals}f}{label}**."
    )
    if delta_label is None:
        return answer
    delta = (new[1] - old[1]) / scale
    direction = "tăng" if delta > 0 else "giảm"
    change = "không đổi" if delta == 0 else f"{direction} {abs(delta):.2f} {delta_label}"
    return f"{answer}\n\nNăm {new[0]} **{change}** so với năm {old[0]}."


def aggregate_reviewed_answers(
    state: ExpansionRetrievalSolvingState,
    *,
    aggregate_llm: Any,
) -> dict[str, Any]:
    latest_reviews = _latest_reviews_by_entity(state)
    queue_by_index = {item["entity_index"]: item for item in state.get("queue") or []}
    approved_answers = []
    unresolved_entities = []
    details = []
    solvings = state.get("solvings") or []
    solving_by_index = {result["entity_index"]: result for result in solvings}
    for entity_index in sorted(latest_reviews):
        review = latest_reviews[entity_index]
        item = queue_by_index[entity_index]
        if review["decision"] == "approved":
            approved_answer = review["approved_answer"]
            answer_text = approved_answer["answer"]
            calculation = solving_by_index.get(entity_index, {})
            if calculation.get("status") == "calculated":
                formula_plan = item["entity_plan"].get("formula_plan") or {}
                inputs = calculation_details(formula_plan, calculation)
                if inputs:
                    entity = item["entity"]
                    scope = " ".join(str(value) for value in (
                        calculation["metric"], entity.get("company_code") or entity.get("company_name"),
                        entity.get("reporting_period"), entity.get("report_year"),
                    ) if value)
                    details.append(f"**{scope}**\n\n{inputs}")
                    answer_text = answer_text.split("\n\n**Cách tính**", 1)[0]
            approved_answers.append(
                {
                    "entity_index": entity_index,
                    "entity": item["entity"],
                    "answer": answer_text,
                    "citations": approved_answer["citations"],
                }
            )
        else:
            unresolved_entities.append(
                {
                    "entity_index": entity_index,
                    "entity": item["entity"],
                    "decision": review["decision"],
                    "issues": review["issues"],
                }
            )

    comparison = None if unresolved_entities else _annual_calculation_comparison(
        state["question"], approved_answers, solvings,
    )
    answer = comparison
    if answer is None:
        answer = aggregate_entity_answers(
            question=state["question"],
            entity_answers=approved_answers,
            unresolved_entities=unresolved_entities,
            llm=aggregate_llm,
        )
    if details:
        answer += "\n\n**Cách tính**\n\n" + "\n\n".join(details)
    if comparison is not None or details:
        record_agent_event("answer_aggregation", "aggregate_answers", "output", {"answer": answer})
    return {"aggregate_answer": answer}


def finalize(state: ExpansionRetrievalSolvingState) -> dict[str, Any]:
    record_agent_event("expansion_retrieval_solving", "finalize", "input", dict(state))
    expansion = state["expansion"]
    latest_by_entity = _latest_reviews_by_entity(state)
    latest_retrievals: dict[int, dict[str, Any]] = {}
    latest_solvings: dict[int, dict[str, Any]] = {}
    latest_drafts: dict[int, dict[str, Any]] = {}
    for result in state.get("retrievals") or []:
        latest_retrievals[result["entity_index"]] = result
    for result in state.get("solvings") or []:
        latest_solvings[result["entity_index"]] = result
    for result in state.get("generated_answers") or []:
        latest_drafts[result["entity_index"]] = result
    reviews = [latest_by_entity[index] for index in sorted(latest_by_entity)]
    solvings = [latest_solvings[index] for index in sorted(latest_solvings)]
    generated_answers = [latest_drafts[index] for index in sorted(latest_drafts)]
    answers = [
        review["approved_answer"]["answer"]
        for review in reviews
        if review["decision"] == "approved"
        and isinstance(review.get("approved_answer"), dict)
        and isinstance(review["approved_answer"].get("answer"), str)
    ]
    if not reviews:
        review_status = "not_reviewed"
    elif all(review["decision"] == "approved" for review in reviews):
        review_status = "approved"
    elif all(review["decision"] == "unresolved" for review in reviews):
        review_status = "unresolved"
    else:
        review_status = "partially_approved"
    final_citations: list[dict[str, Any]] = []
    seen_citation_ids: set[str] = set()
    for review in reviews:
        approved_answer = review.get("approved_answer")
        if review["decision"] != "approved" or not isinstance(approved_answer, dict):
            continue
        for citation in approved_answer.get("citations") or []:
            evidence_id = citation.get("evidence_id")
            if isinstance(evidence_id, str) and evidence_id not in seen_citation_ids:
                seen_citation_ids.add(evidence_id)
                final_citations.append(citation)
    aggregate_answer = state.get("aggregate_answer")
    if isinstance(aggregate_answer, str):
        final_answer = aggregate_answer
        final_answer_review_status = "not_reviewed"
    elif len(answers) == 1:
        final_answer = answers[0]
        final_answer_review_status = "approved"
    elif not state.get("queue"):
        final_answer = expansion["direct_response"]
        final_answer_review_status = "not_reviewed"
    else:
        final_answer = None
        final_answer_review_status = "unresolved"
    result = {
        "result": {
            "question": state["question"],
            "intent": expansion["intent"],
            "direct_response": expansion["direct_response"],
            "expansion": expansion,
            "review_status": review_status,
            "review_results": reviews,
            "review_history": state.get("review_history") or [],
            "retrievals": [
                latest_retrievals[index] for index in sorted(latest_retrievals)
            ],
            "retrieval_history": state.get("retrievals") or [],
            "solvings": solvings,
            "solving_history": state.get("solvings") or [],
            "draft_answers": generated_answers,
            "generated_answers": generated_answers,
            "answers": answers,
            "citations": final_citations,
            "answer": final_answer,
            "final_answer_review_status": final_answer_review_status,
        }
    }
    record_agent_event("expansion_retrieval_solving", "finalize", "output", result)
    return result


def build_expansion_retrieval_solving_graph(
    *,
    expansion_graph: Any = None,
    retrieval_graph: Any = None,
    solving_graph: Any = None,
    answer_llm: Any = None,
    aggregate_llm: Any = None,
    max_review_rounds: int = 2,
):
    """Compile the full financial-question pipeline with injectable subgraphs."""

    expansion_graph = expansion_graph or build_expansion_graph()
    retrieval_graph = retrieval_graph or build_retrieval_graph()
    solving_graph = solving_graph or build_solving_graph(
        llm=build_chat_model("solving", max_tokens=600)
    )
    answer_llm = answer_llm or build_chat_model("answer_generation", max_tokens=600)
    aggregate_llm = aggregate_llm or answer_llm

    builder = StateGraph(
        ExpansionRetrievalSolvingState,
        input_schema=ExpansionRetrievalInput,
        output_schema=ExpansionRetrievalOutput,
    )
    if isinstance(max_review_rounds, bool) or not isinstance(max_review_rounds, int) or max_review_rounds < 1:
        raise ValueError("max_review_rounds must be a positive integer.")
    builder.add_node(
        "expand",
        lambda state: expand_for_review(
            state,
            expansion_graph=expansion_graph,
            max_review_rounds=max_review_rounds,
        ),
    )
    builder.add_node(
        "retrieve_entity",
        lambda state: retrieve_current_entity(state, retrieval_graph=retrieval_graph),
    )
    builder.add_node(
        "solve_entity",
        lambda state: solve_current_entity(state, solving_graph=solving_graph),
    )
    builder.add_node(
        "generate_answer",
        lambda state: generate_current_answer(state, answer_llm=answer_llm),
    )
    builder.add_node("review_entity", review_current_entity)
    builder.add_node(
        "aggregate_answers",
        lambda state: aggregate_reviewed_answers(state, aggregate_llm=aggregate_llm),
    )
    builder.add_node(
        "replan_for_retry",
        lambda state: replan_for_retry(state, expansion_graph=expansion_graph),
    )
    builder.add_node("advance_after_review", advance_after_review)
    builder.add_node("finalize", finalize)

    builder.add_edge(START, "expand")
    builder.add_conditional_edges("expand", route_after_expand, ["retrieve_entity", "finalize"])
    builder.add_conditional_edges(
        "retrieve_entity", route_after_retrieval, ["solve_entity", "generate_answer"]
    )
    builder.add_edge("solve_entity", "generate_answer")
    builder.add_edge("generate_answer", "review_entity")
    builder.add_conditional_edges(
        "review_entity",
        route_after_review,
        ["replan_for_retry", "advance_after_review"],
    )
    builder.add_edge("replan_for_retry", "retrieve_entity")
    builder.add_conditional_edges(
        "advance_after_review",
        route_after_advance,
        ["retrieve_entity", "aggregate_answers", "finalize"],
    )
    builder.add_edge("aggregate_answers", "finalize")
    builder.add_edge("finalize", END)
    return LoggedGraph(
        builder.compile(name="expansion_retrieval_solving"),
        agent="expansion_retrieval_solving",
    )
