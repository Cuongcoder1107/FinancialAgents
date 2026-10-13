"""Node functions for the Retrieval subgraph."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from langchain_core.runnables import Runnable
from langgraph.graph import END
from langgraph.types import Send

from langgraph_agents.retrieval import validators
from langgraph_agents.retrieval.errors import RetrievalError
from langgraph_agents.retrieval.ranking import rank_chunks
from langgraph_agents.retrieval.state import RetrievalState, RetrieveTaskInput
from langgraph_agents.solving.run_log import record_agent_event

LOGGER = logging.getLogger(__name__)

ENTITY_FILTER_FIELDS = ("company_code", "company_name", "report_year", "reporting_period", "report_type")


@dataclass(frozen=True)
class RetrievalDeps:
    embed: Runnable
    fetch_chunks: Runnable
    top_k: int
    rrf_k: int
    vector_weight: float
    keyword_weight: float
    max_retries: int = 1


def _run_tool(tool: Runnable, payload: Any, *, step: str) -> Any:
    tool_name = getattr(tool, "name", type(tool).__name__)
    record_agent_event("retrieval", step, "tool_input", {"tool": tool_name, "payload": payload})
    try:
        result = tool.invoke(payload)
    except RetrievalError:
        raise
    except Exception as error:
        record_agent_event(
            "retrieval", step, "tool_error", {"tool": tool_name, "error": str(error)}
        )
        LOGGER.error("[retrieval] Tool %s failed: %s", getattr(tool, "name", tool), error)
        raise RetrievalError(str(error)) from error
    record_agent_event("retrieval", step, "tool_output", {"tool": tool_name, "result": result})
    return result


def build_tasks(state: RetrievalState) -> dict[str, Any]:
    record_agent_event("retrieval", "build_tasks", "input", dict(state))
    try:
        validated = validators.validate_input(state)
        tasks = validators.build_tasks(
            question=validated["question"],
            entity=validated["entity"],
            entity_plan=validated["entity_plan"],
        )
    except RetrievalError as error:
        record_agent_event("retrieval", "build_tasks", "error", {"error": str(error)})
        raise
    result = {"entity": validated["entity"], "tasks": tasks, "attempt": 0, "groups": {}}
    record_agent_event("retrieval", "build_tasks", "output", result)
    return result


def fan_out_tasks(state: RetrievalState) -> list[Send] | str:
    """Send every task that has no evidence yet to a parallel ``retrieve_task`` worker."""

    record_agent_event(
        "retrieval",
        "fan_out_tasks",
        "input",
        {"task_count": len(state.get("tasks") or []), "attempt": state.get("attempt", 0)},
    )
    groups = state.get("groups") or {}
    pending = [task for task in state["tasks"] if not (groups.get(task["task_id"]) or {}).get("chunks")]
    if not pending:
        record_agent_event("retrieval", "fan_out_tasks", "output", {"next_node": "collect"})
        return "collect"
    record_agent_event(
        "retrieval",
        "fan_out_tasks",
        "output",
        {"next_node": "retrieve_task", "task_ids": [task["task_id"] for task in pending]},
    )
    return [Send("retrieve_task", RetrieveTaskInput(task=task, entity=state["entity"])) for task in pending]


def retrieve_task(payload: RetrieveTaskInput, deps: RetrievalDeps) -> dict[str, Any]:
    record_agent_event("retrieval", "retrieve_task", "input", dict(payload))
    task, entity = payload["task"], payload["entity"]
    embeddings = _run_tool(
        deps.embed, {"texts": [task["semantic_query"]]}, step="embed_query"
    )
    if len(embeddings) != 1 or not embeddings[0]:
        raise RetrievalError("Embedding tool did not return one non-empty vector per query.")

    rows = _run_tool(
        deps.fetch_chunks,
        {
            **{field: entity.get(field) for field in ENTITY_FILTER_FIELDS},
            "required_chunk_type": task.get("required_chunk_type"),
        },
        step="fetch_chunks",
    )
    chunks = rank_chunks(
        rows,
        embeddings[0],
        task["keywords"],
        top_k=deps.top_k,
        rrf_k=deps.rrf_k,
        vector_weight=deps.vector_weight,
        keyword_weight=deps.keyword_weight,
    )
    result = {
        "groups": {
            task["task_id"]: {
                "purpose": task["purpose"],
                "operand_name": task["operand_name"],
                "query": {
                    "semantic_query": task["semantic_query"],
                    "keywords": task["keywords"],
                    "required_chunk_type": task.get("required_chunk_type"),
                },
                "chunks": chunks,
            }
        }
    }
    record_agent_event("retrieval", "retrieve_task", "output", result)
    return result


def collect(state: RetrievalState) -> dict[str, Any]:
    record_agent_event("retrieval", "collect", "input", dict(state))
    groups = state.get("groups") or {}
    evidence_groups = [groups[task["task_id"]] for task in state["tasks"] if task["task_id"] in groups]
    missing_operands = [
        group["operand_name"]
        for group in evidence_groups
        if group["purpose"] == "operand" and not group["chunks"]
    ]
    if not any(group["chunks"] for group in evidence_groups):
        status = "needs_evidence"
    else:
        status = "needs_evidence" if missing_operands else "retrieved"

    result = {
        "result": {
            "entity_index": state["entity_index"],
            "intent": state["entity_plan"]["intent"],
            "status": status,
            "entity": state["entity"],
            "evidence_groups": evidence_groups,
            "missing_operands": missing_operands,
            "debug": {
                "task_count": len(state["tasks"]),
                "total_chunks": sum(len(group["chunks"]) for group in evidence_groups),
                "attempts": state.get("attempt", 0) + 1,
            },
        }
    }
    record_agent_event("retrieval", "collect", "output", result)
    return result


def _unsatisfied_restricted_tasks(state: RetrievalState) -> list[dict[str, Any]]:
    groups = state.get("groups") or {}
    return [
        task
        for task in state["tasks"]
        if task.get("required_chunk_type") and not (groups.get(task["task_id"]) or {}).get("chunks")
    ]


def route_after_collect(state: RetrievalState, deps: RetrievalDeps) -> str:
    if (
        state["result"]["status"] == "needs_evidence"
        and state.get("attempt", 0) < deps.max_retries
        and _unsatisfied_restricted_tasks(state)
    ):
        route = "broaden"
    else:
        route = END
    record_agent_event(
        "retrieval",
        "route_after_collect",
        "input",
        {"status": state.get("result", {}).get("status"), "attempt": state.get("attempt", 0)},
    )
    record_agent_event("retrieval", "route_after_collect", "output", {"next_node": route})
    return route


def broaden(state: RetrievalState) -> dict[str, Any]:
    """Retry tasks that found nothing by allowing any chunk type instead of only the required one."""

    record_agent_event(
        "retrieval", "broaden", "input", {"attempt": state.get("attempt", 0), "tasks": state["tasks"]}
    )
    retry_ids = {task["task_id"] for task in _unsatisfied_restricted_tasks(state)}
    tasks = [
        {**task, "required_chunk_type": None} if task["task_id"] in retry_ids else task
        for task in state["tasks"]
    ]
    result = {"tasks": tasks, "attempt": state.get("attempt", 0) + 1}
    record_agent_event("retrieval", "broaden", "output", result)
    return result
