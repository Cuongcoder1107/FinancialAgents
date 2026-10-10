"""LangGraph workflow that coordinates agents and MySQL artifact storage."""

from __future__ import annotations

import sys
import inspect
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph


PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from agents.expansion.agent import expand_query
from agents.retrieval.agent import retrieve
from agents.reviewer.agent import review_financial_answer
from agents.solving.agent import solve_financial_question
from orchestrator.state import OrchestratorState
from storage.database import connect_database, initialize_database
from storage.repositories import ArtifactRepository, new_id


LOGGER = logging.getLogger(__name__)

EXPAND = "expand"
RETRIEVE = "retrieve"
SOLVE = "solve"
REVIEW = "review"
FINALIZE = "finalize"


@dataclass(frozen=True)
class OrchestratorDependencies:
    """Injectable agent callables for tests and alternate runtimes."""

    expand_query: Callable[..., dict[str, Any]] = expand_query
    retrieve: Callable[..., dict[str, Any]] = retrieve
    solve_financial_question: Callable[..., dict[str, Any]] = solve_financial_question
    review_financial_answer: Callable[..., dict[str, Any]] = review_financial_answer


def _state_list(state: OrchestratorState, key: str) -> list[Any]:
    value = state.get(key, [])
    return list(value) if isinstance(value, list) else []


def _repo(state: OrchestratorState) -> tuple[Any, ArtifactRepository]:
    connection = connect_database(state.get("db_path"))
    return connection, ArtifactRepository(connection)


def _append_agent_run(state: OrchestratorState, run_id: str) -> list[str]:
    return [*_state_list(state, "agent_run_ids"), run_id]


def _solve_with_optional_operand_groups(
    solver: Callable[..., dict[str, Any]],
    question: str,
    evidence: list[dict[str, Any]],
    operand_evidence_groups: list[dict[str, Any]],
) -> dict[str, Any]:
    try:
        signature = inspect.signature(solver)
    except (TypeError, ValueError):
        return solver(question, evidence, operand_evidence_groups=operand_evidence_groups)
    if "operand_evidence_groups" in signature.parameters:
        return solver(question, evidence, operand_evidence_groups=operand_evidence_groups)
    return solver(question, evidence)


def _operand_evidence_groups(retrieval_result: dict[str, Any]) -> list[dict[str, Any]]:
    groups: list[dict[str, Any]] = []
    for result in retrieval_result.get("results") or []:
        if not isinstance(result, dict):
            continue
        entity_index = result.get("entity_index")
        for group in result.get("evidence_groups") or []:
            if not isinstance(group, dict) or group.get("purpose") != "operand":
                continue
            evidence_ids = [
                evidence_id
                for evidence_id in group.get("evidence_ids") or []
                if isinstance(evidence_id, str) and evidence_id.strip()
            ]
            groups.append(
                {
                    "entity_index": entity_index,
                    "operand_name": group.get("operand_name"),
                    "query": group.get("query") or {},
                    "evidence_ids": evidence_ids,
                }
            )
    return groups


def _record_failed_run(
    repo: ArtifactRepository,
    run_id: str,
    error: Exception,
) -> None:
    LOGGER.exception(
        "[orchestrator] run failed run_id=%s error_type=%s error=%s",
        run_id,
        type(error).__name__,
        error,
    )
    repo.finish_agent_run(
        run_id,
        status="failed",
        error_payload={"type": type(error).__name__, "message": str(error)},
    )


def _initialize_node(state: OrchestratorState) -> OrchestratorState:
    db_path = state.get("db_path")
    LOGGER.info(
        "[orchestrator] enter node=initialize thread_id=%s db_path=%s",
        state.get("thread_id"),
        db_path,
    )
    initialize_database(db_path)
    connection, repo = _repo(state)
    try:
        session_id = state.get("session_id") or new_id("session")
        thread_id = state.get("thread_id") or session_id
        existing = repo.get_session(session_id)
        if existing is None:
            repo.create_session(
                session_id=session_id,
                thread_id=thread_id,
                user_question=state["user_question"],
                status="running",
            )
        else:
            repo.update_session_status(session_id, status="running")
        LOGGER.info(
            "[orchestrator] exit node=initialize session_id=%s thread_id=%s existing=%s",
            session_id,
            thread_id,
            existing is not None,
        )
        return {
            "session_id": session_id,
            "thread_id": thread_id,
            "status": "running",
            "current_node": "initialize",
            "retrieval_round": state.get("retrieval_round", 0),
            "solve_attempt": state.get("solve_attempt", 0),
            "review_round": state.get("review_round", 0),
            "max_retrieval_rounds": state.get("max_retrieval_rounds", 3),
            "max_review_rounds": state.get("max_review_rounds", 2),
            "agent_run_ids": _state_list(state, "agent_run_ids"),
            "evidence_ids": _state_list(state, "evidence_ids"),
            "operand_evidence_groups": _state_list(state, "operand_evidence_groups"),
            "calculation_ids": _state_list(state, "calculation_ids"),
            "review_ids": _state_list(state, "review_ids"),
        }
    finally:
        connection.close()


def _expand_node_factory(deps: OrchestratorDependencies) -> Callable[[OrchestratorState], OrchestratorState]:
    def _expand_node(state: OrchestratorState) -> OrchestratorState:
        connection, repo = _repo(state)
        LOGGER.info(
            "[orchestrator] enter node=expand session_id=%s retrieval_round=%s",
            state.get("session_id"),
            state.get("retrieval_round", 0),
        )
        run_id = repo.create_agent_run(
            session_id=state["session_id"],
            agent_name="expansion",
            input_payload={
                "question": state["user_question"],
                "retrieval_round": state.get("retrieval_round", 0),
                "review_findings": state.get("review_findings", []),
                "missing_fields": state.get("missing_fields", []),
            },
            round_no=state.get("retrieval_round", 0),
        )
        LOGGER.info(
            "[orchestrator] created run node=expand session_id=%s run_id=%s",
            state["session_id"],
            run_id,
        )
        try:
            expansion = deps.expand_query(state["user_question"])
            repo.finish_agent_run(run_id, status="completed", output_payload=expansion)
            repo.save_expansion_result(
                session_id=state["session_id"],
                agent_run_id=run_id,
                expansion_output=expansion,
            )
            LOGGER.info(
                "[orchestrator] exit node=expand session_id=%s run_id=%s intent=%s entities=%s",
                state["session_id"],
                run_id,
                expansion.get("intent"),
                len(expansion.get("entities") or []),
            )
            return {
                "current_node": EXPAND,
                "expansion_output": expansion,
                "agent_run_ids": _append_agent_run(state, run_id),
            }
        except Exception as error:
            _record_failed_run(repo, run_id, error)
            raise
        finally:
            connection.close()

    return _expand_node


def _retrieve_node_factory(deps: OrchestratorDependencies) -> Callable[[OrchestratorState], OrchestratorState]:
    def _retrieve_node(state: OrchestratorState) -> OrchestratorState:
        connection, repo = _repo(state)
        retrieval_round = state.get("retrieval_round", 0) + 1
        LOGGER.info(
            "[orchestrator] enter node=retrieve session_id=%s retrieval_round=%s",
            state.get("session_id"),
            retrieval_round,
        )
        run_id = repo.create_agent_run(
            session_id=state["session_id"],
            agent_name="retrieval",
            input_payload=state["expansion_output"],
            round_no=retrieval_round,
        )
        LOGGER.info(
            "[orchestrator] created run node=retrieve session_id=%s run_id=%s",
            state["session_id"],
            run_id,
        )
        try:
            retrieval_result = deps.retrieve(state["expansion_output"])
            evidence_ids = repo.save_retrieval_result(
                session_id=state["session_id"],
                retrieval_run_id=run_id,
                retrieval_result=retrieval_result,
            )
            operand_groups = _operand_evidence_groups(retrieval_result)
            repo.finish_agent_run(run_id, status="completed", output_payload=retrieval_result)
            LOGGER.info(
                "[orchestrator] exit node=retrieve session_id=%s run_id=%s evidence_saved=%s result_groups=%s operand_groups=%s",
                state["session_id"],
                run_id,
                len(evidence_ids),
                len(retrieval_result.get("results") or []),
                len(operand_groups),
            )
            return {
                "current_node": RETRIEVE,
                "retrieval_round": retrieval_round,
                "retrieval_result": retrieval_result,
                "evidence_ids": [*_state_list(state, "evidence_ids"), *evidence_ids],
                "operand_evidence_groups": [*_state_list(state, "operand_evidence_groups"), *operand_groups],
                "agent_run_ids": _append_agent_run(state, run_id),
            }
        except Exception as error:
            _record_failed_run(repo, run_id, error)
            raise
        finally:
            connection.close()

    return _retrieve_node


def _solve_node_factory(deps: OrchestratorDependencies) -> Callable[[OrchestratorState], OrchestratorState]:
    def _solve_node(state: OrchestratorState) -> OrchestratorState:
        connection, repo = _repo(state)
        solve_attempt = state.get("solve_attempt", 0) + 1
        LOGGER.info(
            "[orchestrator] enter node=solve session_id=%s solve_attempt=%s evidence_ids=%s",
            state.get("session_id"),
            solve_attempt,
            len(state.get("evidence_ids", [])),
        )
        evidence = repo.get_evidence_by_ids(
            session_id=state["session_id"],
            evidence_ids=state.get("evidence_ids", []),
        )
        run_id = repo.create_agent_run(
            session_id=state["session_id"],
            agent_name="solving",
            input_payload={
                "question": state["user_question"],
                "evidence_ids": state.get("evidence_ids", []),
                "operand_evidence_groups": state.get("operand_evidence_groups", []),
            },
            round_no=solve_attempt,
        )
        LOGGER.info(
            "[orchestrator] created run node=solve session_id=%s run_id=%s evidence_loaded=%s",
            state["session_id"],
            run_id,
            len(evidence),
        )
        try:
            solving_output = _solve_with_optional_operand_groups(
                deps.solve_financial_question,
                state["user_question"],
                evidence,
                state.get("operand_evidence_groups", []),
            )
            calculation_ids = _state_list(state, "calculation_ids")
            if solving_output.get("status") in {"calculated", "needs_data", "error", "unsupported"}:
                calculation_id = repo.save_calculation(
                    session_id=state["session_id"],
                    solving_run_id=run_id,
                    solving_output=solving_output,
                )
                calculation_ids.append(calculation_id)
            repo.finish_agent_run(run_id, status="completed", output_payload=solving_output)
            LOGGER.info(
                "[orchestrator] exit node=solve session_id=%s run_id=%s status=%s calculations=%s missing_fields=%s",
                state["session_id"],
                run_id,
                solving_output.get("status"),
                len(calculation_ids),
                len(solving_output.get("missing_fields") or []),
            )
            return {
                "current_node": SOLVE,
                "solve_attempt": solve_attempt,
                "solving_output": solving_output,
                "calculation_ids": calculation_ids,
                "missing_fields": solving_output.get("missing_fields", []),
                "agent_run_ids": _append_agent_run(state, run_id),
            }
        except Exception as error:
            _record_failed_run(repo, run_id, error)
            raise
        finally:
            connection.close()

    return _solve_node


def _review_node_factory(deps: OrchestratorDependencies) -> Callable[[OrchestratorState], OrchestratorState]:
    def _review_node(state: OrchestratorState) -> OrchestratorState:
        connection, repo = _repo(state)
        review_round = state.get("review_round", 0) + 1
        LOGGER.info(
            "[orchestrator] enter node=review session_id=%s review_round=%s evidence_ids=%s",
            state.get("session_id"),
            review_round,
            len(state.get("evidence_ids", [])),
        )
        evidence = repo.get_evidence_by_ids(
            session_id=state["session_id"],
            evidence_ids=state.get("evidence_ids", []),
        )
        answer = state.get("solving_output") or state.get("retrieval_result") or {}
        run_id = repo.create_agent_run(
            session_id=state["session_id"],
            agent_name="reviewer",
            input_payload={
                "question": state["user_question"],
                "answer": answer,
                "evidence_ids": state.get("evidence_ids", []),
                "calculation_ids": state.get("calculation_ids", []),
            },
            round_no=review_round,
        )
        LOGGER.info(
            "[orchestrator] created run node=review session_id=%s run_id=%s evidence_loaded=%s",
            state["session_id"],
            run_id,
            len(evidence),
        )
        try:
            review_output = deps.review_financial_answer(
                state["user_question"],
                answer,
                evidence,
                tool_trace={"calculation_ids": state.get("calculation_ids", [])},
                prior_findings=state.get("review_findings", []),
            )
            review_id = repo.save_review(
                session_id=state["session_id"],
                review_run_id=run_id,
                review_output=review_output,
            )
            repo.finish_agent_run(run_id, status="completed", output_payload=review_output)
            LOGGER.info(
                "[orchestrator] exit node=review session_id=%s run_id=%s review_id=%s verdict=%s findings=%s",
                state["session_id"],
                run_id,
                review_id,
                review_output.get("verdict"),
                len(review_output.get("findings") or []),
            )
            return {
                "current_node": REVIEW,
                "review_round": review_round,
                "review_output": review_output,
                "review_ids": [*_state_list(state, "review_ids"), review_id],
                "review_findings": review_output.get("findings", []),
                "agent_run_ids": _append_agent_run(state, run_id),
            }
        except Exception as error:
            _record_failed_run(repo, run_id, error)
            raise
        finally:
            connection.close()

    return _review_node


def _final_answer(state: OrchestratorState) -> str:
    expansion = state.get("expansion_output", {})
    if expansion.get("intent") == "other":
        return str(expansion.get("direct_response") or "")

    review = state.get("review_output", {})
    solving = state.get("solving_output", {})
    if review.get("verdict") == "accept" and solving.get("status") == "calculated":
        return (
            f"{solving.get('metric')}: {solving.get('result')} {solving.get('result_unit')}. "
            f"{solving.get('explanation') or review.get('summary') or ''}"
        ).strip()
    if review.get("verdict") == "accept":
        return str(review.get("summary") or "Kết quả đã được reviewer chấp nhận.")
    if solving.get("status") == "needs_data":
        missing = ", ".join(solving.get("missing_fields") or [])
        return f"Chưa đủ dữ liệu để trả lời. Thiếu: {missing}."
    if review.get("summary"):
        return str(review["summary"])
    return "Chưa thể hoàn tất câu trả lời với dữ liệu hiện có."


def _finalize_node(state: OrchestratorState) -> OrchestratorState:
    final_answer = _final_answer(state)
    status = "completed"
    review = state.get("review_output", {})
    if review.get("verdict") == "blocked" or state.get("next_action") == "blocked":
        status = "blocked"
    connection, repo = _repo(state)
    try:
        repo.update_session_status(state["session_id"], status=status, final_answer=final_answer)
    finally:
        connection.close()
    LOGGER.info(
        "[orchestrator] exit node=finalize session_id=%s status=%s answer_chars=%s",
        state.get("session_id"),
        status,
        len(final_answer),
    )
    return {"current_node": FINALIZE, "status": status, "final_answer": final_answer}


def _route_after_expand(state: OrchestratorState) -> str:
    expansion = state.get("expansion_output", {})
    if expansion.get("intent") == "other" or not expansion.get("entities"):
        next_node = FINALIZE
    else:
        next_node = RETRIEVE
    LOGGER.info(
        "[orchestrator] route after=expand session_id=%s intent=%s entities=%s next=%s",
        state.get("session_id"),
        expansion.get("intent"),
        len(expansion.get("entities") or []),
        next_node,
    )
    return next_node


def _route_after_retrieve(state: OrchestratorState) -> str:
    expansion = state.get("expansion_output", {})
    next_node = SOLVE if expansion.get("intent") == "calculate" else REVIEW
    LOGGER.info(
        "[orchestrator] route after=retrieve session_id=%s intent=%s evidence_ids=%s next=%s",
        state.get("session_id"),
        expansion.get("intent"),
        len(state.get("evidence_ids", [])),
        next_node,
    )
    return next_node


def _route_after_solve(state: OrchestratorState) -> str:
    solving = state.get("solving_output", {})
    if solving.get("status") == "needs_data":
        if state.get("retrieval_round", 0) < state.get("max_retrieval_rounds", 3):
            next_node = EXPAND
        else:
            next_node = FINALIZE
    else:
        next_node = REVIEW
    LOGGER.info(
        "[orchestrator] route after=solve session_id=%s solve_status=%s retrieval_round=%s next=%s",
        state.get("session_id"),
        solving.get("status"),
        state.get("retrieval_round", 0),
        next_node,
    )
    return next_node


def _route_after_review(state: OrchestratorState) -> str:
    review = state.get("review_output", {})
    if review.get("verdict") == "accept":
        next_node = FINALIZE
    elif review.get("verdict") == "blocked":
        next_node = FINALIZE
    else:
        findings = review.get("findings", [])
        actions = {finding.get("action") for finding in findings if isinstance(finding, dict)}
        if "rerun_solving" in actions and state.get("solve_attempt", 0) < state.get("max_review_rounds", 2):
            next_node = SOLVE
        elif "query_more" in actions and state.get("retrieval_round", 0) < state.get("max_retrieval_rounds", 3):
            next_node = EXPAND
        else:
            next_node = FINALIZE
    LOGGER.info(
        "[orchestrator] route after=review session_id=%s verdict=%s findings=%s solve_attempt=%s retrieval_round=%s next=%s",
        state.get("session_id"),
        review.get("verdict"),
        len(review.get("findings") or []),
        state.get("solve_attempt", 0),
        state.get("retrieval_round", 0),
        next_node,
    )
    return next_node


def build_graph(deps: OrchestratorDependencies | None = None) -> Any:
    """Build and compile the LangGraph workflow."""

    deps = deps or OrchestratorDependencies()
    LOGGER.info("[orchestrator] build LangGraph workflow")
    graph = StateGraph(OrchestratorState)
    graph.add_node("initialize", _initialize_node)
    graph.add_node(EXPAND, _expand_node_factory(deps))
    graph.add_node(RETRIEVE, _retrieve_node_factory(deps))
    graph.add_node(SOLVE, _solve_node_factory(deps))
    graph.add_node(REVIEW, _review_node_factory(deps))
    graph.add_node(FINALIZE, _finalize_node)

    graph.add_edge(START, "initialize")
    graph.add_edge("initialize", EXPAND)
    graph.add_conditional_edges(EXPAND, _route_after_expand)
    graph.add_conditional_edges(RETRIEVE, _route_after_retrieve)
    graph.add_conditional_edges(SOLVE, _route_after_solve)
    graph.add_conditional_edges(REVIEW, _route_after_review)
    graph.add_edge(FINALIZE, END)
    return graph.compile(checkpointer=MemorySaver())


def _route_after_retrieve_to_finalize(state: OrchestratorState) -> str:
    LOGGER.info(
        "[orchestrator] route after=retrieve pipeline=expansion_retrieval session_id=%s next=%s",
        state.get("session_id"),
        FINALIZE,
    )
    return FINALIZE


def _route_after_retrieve_to_solve_or_finalize(state: OrchestratorState) -> str:
    expansion = state.get("expansion_output", {})
    next_node = SOLVE if expansion.get("intent") == "calculate" else FINALIZE
    LOGGER.info(
        "[orchestrator] route after=retrieve pipeline=expansion_retrieval_solving session_id=%s intent=%s next=%s",
        state.get("session_id"),
        expansion.get("intent"),
        next_node,
    )
    return next_node


def _route_after_solve_to_finalize(state: OrchestratorState) -> str:
    LOGGER.info(
        "[orchestrator] route after=solve pipeline=expansion_retrieval_solving session_id=%s next=%s",
        state.get("session_id"),
        FINALIZE,
    )
    return FINALIZE


def build_expansion_retrieval_graph(deps: OrchestratorDependencies | None = None) -> Any:
    """Build a LangGraph pipeline for Expansion + Retrieval."""

    deps = deps or OrchestratorDependencies()
    LOGGER.info("[orchestrator] build LangGraph pipeline=expansion_retrieval")
    graph = StateGraph(OrchestratorState)
    graph.add_node("initialize", _initialize_node)
    graph.add_node(EXPAND, _expand_node_factory(deps))
    graph.add_node(RETRIEVE, _retrieve_node_factory(deps))
    graph.add_node(FINALIZE, _finalize_node)

    graph.add_edge(START, "initialize")
    graph.add_edge("initialize", EXPAND)
    graph.add_conditional_edges(EXPAND, _route_after_expand)
    graph.add_conditional_edges(RETRIEVE, _route_after_retrieve_to_finalize)
    graph.add_edge(FINALIZE, END)
    return graph.compile(checkpointer=MemorySaver())


def build_expansion_retrieval_solving_graph(deps: OrchestratorDependencies | None = None) -> Any:
    """Build a LangGraph pipeline for Expansion + Retrieval + Solving."""

    deps = deps or OrchestratorDependencies()
    LOGGER.info("[orchestrator] build LangGraph pipeline=expansion_retrieval_solving")
    graph = StateGraph(OrchestratorState)
    graph.add_node("initialize", _initialize_node)
    graph.add_node(EXPAND, _expand_node_factory(deps))
    graph.add_node(RETRIEVE, _retrieve_node_factory(deps))
    graph.add_node(SOLVE, _solve_node_factory(deps))
    graph.add_node(FINALIZE, _finalize_node)

    graph.add_edge(START, "initialize")
    graph.add_edge("initialize", EXPAND)
    graph.add_conditional_edges(EXPAND, _route_after_expand)
    graph.add_conditional_edges(RETRIEVE, _route_after_retrieve_to_solve_or_finalize)
    graph.add_conditional_edges(SOLVE, _route_after_solve_to_finalize)
    graph.add_edge(FINALIZE, END)
    return graph.compile(checkpointer=MemorySaver())


def run_financial_workflow(
    question: str,
    *,
    db_path: str | Path | None = None,
    thread_id: str | None = None,
    deps: OrchestratorDependencies | None = None,
    max_retrieval_rounds: int = 3,
    max_review_rounds: int = 2,
) -> OrchestratorState:
    """Run the orchestrator graph for one user question."""

    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string.")
    graph = build_graph(deps)
    thread_id = thread_id or new_id("thread")
    LOGGER.info(
        "[orchestrator] start workflow thread_id=%s db_path=%s max_retrieval_rounds=%s max_review_rounds=%s",
        thread_id,
        db_path,
        max_retrieval_rounds,
        max_review_rounds,
    )
    initial_state: OrchestratorState = {
        "thread_id": thread_id,
        "user_question": question.strip(),
        "db_path": str(db_path) if db_path is not None else None,
        "max_retrieval_rounds": max_retrieval_rounds,
        "max_review_rounds": max_review_rounds,
    }
    final_state = graph.invoke(
        initial_state,
        config={"configurable": {"thread_id": thread_id}},
    )
    LOGGER.info(
        "[orchestrator] finish workflow thread_id=%s session_id=%s status=%s final_node=%s",
        thread_id,
        final_state.get("session_id"),
        final_state.get("status"),
        final_state.get("current_node"),
    )
    return final_state


def _run_partial_workflow(
    question: str,
    *,
    graph: Any,
    db_path: str | Path | None,
    thread_id: str | None,
    max_retrieval_rounds: int = 1,
) -> OrchestratorState:
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string.")
    thread_id = thread_id or new_id("thread")
    initial_state: OrchestratorState = {
        "thread_id": thread_id,
        "user_question": question.strip(),
        "db_path": str(db_path) if db_path is not None else None,
        "max_retrieval_rounds": max_retrieval_rounds,
        "max_review_rounds": 0,
    }
    final_state = graph.invoke(
        initial_state,
        config={"configurable": {"thread_id": thread_id}},
    )
    LOGGER.info(
        "[orchestrator] finish partial workflow thread_id=%s session_id=%s status=%s final_node=%s",
        thread_id,
        final_state.get("session_id"),
        final_state.get("status"),
        final_state.get("current_node"),
    )
    return final_state


def run_expansion_retrieval_pipeline(
    question: str,
    *,
    db_path: str | Path | None = None,
    thread_id: str | None = None,
    deps: OrchestratorDependencies | None = None,
) -> OrchestratorState:
    """Run Expansion + Retrieval through LangGraph."""

    LOGGER.info("[orchestrator] start pipeline=expansion_retrieval thread_id=%s", thread_id)
    graph = build_expansion_retrieval_graph(deps)
    return _run_partial_workflow(
        question,
        graph=graph,
        db_path=db_path,
        thread_id=thread_id,
        max_retrieval_rounds=1,
    )


def run_expansion_retrieval_solving_pipeline(
    question: str,
    *,
    db_path: str | Path | None = None,
    thread_id: str | None = None,
    deps: OrchestratorDependencies | None = None,
) -> OrchestratorState:
    """Run Expansion + Retrieval + Solving through LangGraph."""

    LOGGER.info("[orchestrator] start pipeline=expansion_retrieval_solving thread_id=%s", thread_id)
    graph = build_expansion_retrieval_solving_graph(deps)
    return _run_partial_workflow(
        question,
        graph=graph,
        db_path=db_path,
        thread_id=thread_id,
        max_retrieval_rounds=1,
    )
