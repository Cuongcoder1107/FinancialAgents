"""FastAPI endpoints for the financial-report LangGraph workflow."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from agents import (
    MetadataExtractionError,
    QueryExpansionError,
    RetrievalError,
    ReviewerAgentError,
    SolvingAgentError,
    expand_query,
    extract_metadata,
    retrieve,
    retrieve_entity_plan,
    review_financial_answer,
    solve_financial_question,
)
from orchestrator.graph import (
    OrchestratorDependencies,
    run_expansion_retrieval_pipeline as run_langgraph_expansion_retrieval_pipeline,
    run_expansion_retrieval_solving_pipeline as run_langgraph_expansion_retrieval_solving_pipeline,
    run_financial_workflow,
)
from storage.database import DEFAULT_DATABASE_PATH, connect_database, initialize_database
from storage.repositories import ArtifactRepository, new_id


LOGGER = logging.getLogger(__name__)


def _configure_logging() -> None:
    level_name = os.getenv("APP_LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        force=False,
    )
    for logger_name in ("app", "agents", "orchestrator", "storage", "tools", "skills"):
        logging.getLogger(logger_name).setLevel(level)


_configure_logging()

app = FastAPI(
    title="Financial Report Agent API",
    description="Run the financial-report LangGraph workflow and inspect individual agent stages.",
    version="0.2.0",
)


class ExpansionRequest(BaseModel):
    question: str = Field(min_length=1, description="Câu hỏi tiếng Việt cần xử lý")
    thread_id: str | None = Field(default=None, description="Thread ID nếu muốn tự gom nhóm lần chạy")


class RetrievalRequest(BaseModel):
    expansion: dict[str, Any]
    top_k: int = Field(default=5, ge=1, le=50)
    vector_weight: float = Field(default=0.5, ge=0, allow_inf_nan=False)
    keyword_weight: float = Field(default=0.5, ge=0, allow_inf_nan=False)


class EntityRetrievalRequest(BaseModel):
    question: str = Field(min_length=1)
    entity_index: int = Field(ge=0)
    entity: dict[str, Any]
    entity_plan: dict[str, Any]
    top_k: int = Field(default=5, ge=1, le=50)
    vector_weight: float = Field(default=0.5, ge=0, allow_inf_nan=False)
    keyword_weight: float = Field(default=0.5, ge=0, allow_inf_nan=False)


class MetadataRequest(BaseModel):
    report_text: str = Field(min_length=1)
    source_name: str = ""
    stock_symbol_web_results: list[dict[str, Any]] | None = None


class SolvingRequest(BaseModel):
    question: str = Field(min_length=1)
    evidence: list[dict[str, Any]]


class ReviewerRequest(BaseModel):
    question: str = Field(min_length=1)
    answer: dict[str, Any]
    evidence: list[dict[str, Any]]
    tool_trace: dict[str, Any] | None = None
    prior_findings: list[dict[str, Any]] | None = None


class QueryRequest(ExpansionRequest):
    top_k: int = Field(default=5, ge=1, le=50)
    vector_weight: float = Field(default=0.5, ge=0, allow_inf_nan=False)
    keyword_weight: float = Field(default=0.5, ge=0, allow_inf_nan=False)


class WorkflowRequest(QueryRequest):
    thread_id: str | None = Field(default=None, description="Thread ID ổn định nếu client muốn tự quản lý")
    max_retrieval_rounds: int = Field(default=3, ge=0, le=10)
    max_review_rounds: int = Field(default=2, ge=0, le=10)


class WorkflowResponse(BaseModel):
    session_id: str
    thread_id: str
    status: str
    final_answer: str
    current_node: str
    evidence_ids: list[str]
    calculation_ids: list[str]
    review_ids: list[str]
    agent_run_ids: list[str]
    db_path: str


class PipelineResponse(BaseModel):
    session_id: str
    thread_id: str
    status: str
    expansion_run_id: str
    retrieval_run_id: str | None = None
    solving_run_id: str | None = None
    evidence_ids: list[str]
    calculation_ids: list[str]
    expansion: dict[str, Any]
    retrieval: dict[str, Any] | None = None
    solving: dict[str, Any] | None = None
    db_path: str


class ClearDatabaseRequest(BaseModel):
    confirm: bool = Field(
        default=False,
        description="Phải đặt true để xác nhận xóa toàn bộ dữ liệu runtime trong MySQL.",
    )


def _check_weights(vector_weight: float, keyword_weight: float) -> None:
    if vector_weight + keyword_weight <= 0:
        raise HTTPException(
            status_code=422,
            detail="At least one of vector_weight and keyword_weight must be greater than zero.",
        )


def _expand(question: str) -> dict[str, Any]:
    LOGGER.info("[api] expansion start question_chars=%s", len(question))
    try:
        result = expand_query(question)
        LOGGER.info(
            "[api] expansion finish intent=%s entities=%s entity_plans=%s",
            result.get("intent"),
            len(result.get("entities") or []),
            len(result.get("entity_plans") or []),
        )
        return result
    except QueryExpansionError as error:
        LOGGER.exception("[api] expansion failed")
        raise HTTPException(
            status_code=502,
            detail={"stage": "expansion", "message": str(error)},
        ) from error


def _run_persisted_expansion(request: ExpansionRequest) -> dict[str, Any]:
    """Run the standalone Expansion API and persist its artifacts to MySQL."""

    initialize_database()
    connection = connect_database()
    repo = ArtifactRepository(connection)
    session_id = new_id("session")
    thread_id = request.thread_id or new_id("thread")
    run_id: str | None = None
    try:
        repo.create_session(
            session_id=session_id,
            thread_id=thread_id,
            user_question=request.question,
            status="running",
        )
        run_id = repo.create_agent_run(
            session_id=session_id,
            agent_name="expansion",
            input_payload={"question": request.question, "api_endpoint": "/agents/expansion"},
            round_no=0,
        )
        result = _expand(request.question)
        repo.finish_agent_run(run_id, status="completed", output_payload=result)
        repo.save_expansion_result(
            session_id=session_id,
            agent_run_id=run_id,
            expansion_output=result,
        )
        repo.update_session_status(session_id, status="completed", final_answer=None)
        LOGGER.info(
            "[api] expansion persisted session_id=%s thread_id=%s run_id=%s",
            session_id,
            thread_id,
            run_id,
        )
        return result
    except Exception as error:
        if run_id is not None:
            try:
                repo.finish_agent_run(
                    run_id,
                    status="failed",
                    error_payload={"type": type(error).__name__, "message": str(error)},
                )
            except Exception:
                LOGGER.exception("[api] failed to persist expansion run failure")
        try:
            repo.update_session_status(session_id, status="failed")
        except Exception:
            LOGGER.exception("[api] failed to update expansion session failure")
        raise
    finally:
        connection.close()


def _run_expansion_retrieval_pipeline(request: QueryRequest) -> PipelineResponse:
    """Run Expansion + Retrieval through LangGraph and persist artifacts."""

    _check_weights(request.vector_weight, request.keyword_weight)
    try:
        state = run_langgraph_expansion_retrieval_pipeline(
            request.question,
            db_path=DEFAULT_DATABASE_PATH,
            thread_id=request.thread_id,
            deps=_workflow_deps(
                top_k=request.top_k,
                vector_weight=request.vector_weight,
                keyword_weight=request.keyword_weight,
            ),
        )
    except (QueryExpansionError, RetrievalError) as error:
        raise HTTPException(
            status_code=502,
            detail={"stage": "pipeline", "message": str(error)},
        ) from error
    except Exception as error:
        LOGGER.exception("[api] expansion-retrieval pipeline failed")
        raise HTTPException(
            status_code=500,
            detail={"stage": "pipeline", "message": str(error)},
        ) from error
    return _state_to_pipeline_response(state)


def _run_expansion_retrieval_solving_pipeline(request: QueryRequest) -> PipelineResponse:
    """Run Expansion + Retrieval + Solving through LangGraph and persist artifacts."""

    _check_weights(request.vector_weight, request.keyword_weight)
    try:
        state = run_langgraph_expansion_retrieval_solving_pipeline(
            request.question,
            db_path=DEFAULT_DATABASE_PATH,
            thread_id=request.thread_id,
            deps=_workflow_deps(
                top_k=request.top_k,
                vector_weight=request.vector_weight,
                keyword_weight=request.keyword_weight,
            ),
        )
    except (QueryExpansionError, RetrievalError, SolvingAgentError) as error:
        raise HTTPException(
            status_code=502,
            detail={"stage": "pipeline", "message": str(error)},
        ) from error
    except Exception as error:
        LOGGER.exception("[api] expansion-retrieval-solving pipeline failed")
        raise HTTPException(
            status_code=500,
            detail={"stage": "pipeline", "message": str(error)},
        ) from error
    return _state_to_pipeline_response(state)


def _retrieve(
    expansion: dict[str, Any],
    *,
    top_k: int,
    vector_weight: float,
    keyword_weight: float,
) -> dict[str, Any]:
    _check_weights(vector_weight, keyword_weight)
    LOGGER.info(
        "[api] retrieval start intent=%s entities=%s top_k=%s vector_weight=%s keyword_weight=%s",
        expansion.get("intent"),
        len(expansion.get("entities") or []),
        top_k,
        vector_weight,
        keyword_weight,
    )
    try:
        result = retrieve(
            expansion,
            top_k=top_k,
            vector_weight=vector_weight,
            keyword_weight=keyword_weight,
        )
        LOGGER.info(
            "[api] retrieval finish result_groups=%s chunks=%s",
            len(result.get("results") or []),
            sum(len(group.get("chunks") or []) for group in result.get("results") or [] if isinstance(group, dict)),
        )
        return result
    except RetrievalError as error:
        LOGGER.exception("[api] retrieval failed")
        raise HTTPException(
            status_code=502,
            detail={"stage": "retrieval", "message": str(error)},
        ) from error


def _retrieve_entity(request: EntityRetrievalRequest) -> dict[str, Any]:
    _check_weights(request.vector_weight, request.keyword_weight)
    LOGGER.info(
        "[api] entity retrieval start entity_index=%s intent=%s top_k=%s",
        request.entity_index,
        request.entity_plan.get("intent"),
        request.top_k,
    )
    try:
        result = retrieve_entity_plan(
            {
                "question": request.question,
                "entity_index": request.entity_index,
                "entity": request.entity,
                "entity_plan": request.entity_plan,
            },
            top_k=request.top_k,
            vector_weight=request.vector_weight,
            keyword_weight=request.keyword_weight,
        )
        LOGGER.info(
            "[api] entity retrieval finish entity_index=%s status=%s groups=%s missing=%s",
            result.get("entity_index"),
            result.get("status"),
            len(result.get("evidence_groups") or []),
            len(result.get("missing_operands") or []),
        )
        return result
    except RetrievalError as error:
        LOGGER.exception("[api] entity retrieval failed")
        raise HTTPException(
            status_code=502,
            detail={"stage": "retrieval", "message": str(error)},
        ) from error


def _extract_metadata(request: MetadataRequest) -> dict[str, Any]:
    LOGGER.info(
        "[api] metadata start text_chars=%s source=%s",
        len(request.report_text),
        request.source_name,
    )
    try:
        result = extract_metadata(
            request.report_text,
            source_name=request.source_name,
            stock_symbol_web_results=request.stock_symbol_web_results,
        )
        LOGGER.info(
            "[api] metadata finish company_code=%s report_year=%s",
            result.get("company_code"),
            result.get("report_year"),
        )
        return result
    except MetadataExtractionError as error:
        LOGGER.exception("[api] metadata failed")
        raise HTTPException(
            status_code=502,
            detail={"stage": "metadata", "message": str(error)},
        ) from error


def _solve(request: SolvingRequest) -> dict[str, Any]:
    LOGGER.info(
        "[api] solving start question_chars=%s evidence=%s",
        len(request.question),
        len(request.evidence),
    )
    try:
        result = solve_financial_question(request.question, request.evidence)
        LOGGER.info(
            "[api] solving finish status=%s metric=%s missing_fields=%s",
            result.get("status"),
            result.get("metric"),
            len(result.get("missing_fields") or []),
        )
        return result
    except SolvingAgentError as error:
        LOGGER.exception("[api] solving failed")
        raise HTTPException(
            status_code=502,
            detail={"stage": "solving", "message": str(error)},
        ) from error


def _review(request: ReviewerRequest) -> dict[str, Any]:
    LOGGER.info(
        "[api] reviewer start question_chars=%s evidence=%s prior_findings=%s",
        len(request.question),
        len(request.evidence),
        len(request.prior_findings or []),
    )
    try:
        result = review_financial_answer(
            request.question,
            request.answer,
            request.evidence,
            tool_trace=request.tool_trace,
            prior_findings=request.prior_findings,
        )
        LOGGER.info(
            "[api] reviewer finish verdict=%s findings=%s",
            result.get("verdict"),
            len(result.get("findings") or []),
        )
        return result
    except ReviewerAgentError as error:
        LOGGER.exception("[api] reviewer failed")
        raise HTTPException(
            status_code=502,
            detail={"stage": "reviewer", "message": str(error)},
        ) from error


def _workflow_deps(
    *,
    top_k: int,
    vector_weight: float,
    keyword_weight: float,
) -> OrchestratorDependencies:
    def retrieve_with_request_options(expansion: dict[str, Any]) -> dict[str, Any]:
        return _retrieve(
            expansion,
            top_k=top_k,
            vector_weight=vector_weight,
            keyword_weight=keyword_weight,
        )

    return OrchestratorDependencies(retrieve=retrieve_with_request_options)


def _state_to_response(state: dict[str, Any]) -> WorkflowResponse:
    return WorkflowResponse(
        session_id=state["session_id"],
        thread_id=state["thread_id"],
        status=state.get("status", "unknown"),
        final_answer=state.get("final_answer", ""),
        current_node=state.get("current_node", ""),
        evidence_ids=list(state.get("evidence_ids", [])),
        calculation_ids=list(state.get("calculation_ids", [])),
        review_ids=list(state.get("review_ids", [])),
        agent_run_ids=list(state.get("agent_run_ids", [])),
        db_path=str(DEFAULT_DATABASE_PATH),
    )


def _state_to_pipeline_response(state: dict[str, Any]) -> PipelineResponse:
    agent_run_ids = list(state.get("agent_run_ids", []))
    expansion_run_id = agent_run_ids[0] if len(agent_run_ids) >= 1 else ""
    retrieval_run_id = agent_run_ids[1] if len(agent_run_ids) >= 2 else None
    solving_run_id = agent_run_ids[2] if len(agent_run_ids) >= 3 else None
    return PipelineResponse(
        session_id=state["session_id"],
        thread_id=state["thread_id"],
        status=state.get("status", "unknown"),
        expansion_run_id=expansion_run_id,
        retrieval_run_id=retrieval_run_id,
        solving_run_id=solving_run_id,
        evidence_ids=list(state.get("evidence_ids", [])),
        calculation_ids=list(state.get("calculation_ids", [])),
        expansion=state.get("expansion_output", {}),
        retrieval=state.get("retrieval_result"),
        solving=state.get("solving_output"),
        db_path=str(DEFAULT_DATABASE_PATH),
    )


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "db_path": str(DEFAULT_DATABASE_PATH)}


@app.post("/dev/clear-database")
def clear_database(request: ClearDatabaseRequest) -> dict[str, Any]:
    """Delete all runtime rows from MySQL while keeping tables and schema."""

    if not request.confirm:
        raise HTTPException(
            status_code=422,
            detail="Set confirm=true to clear all runtime database rows.",
        )
    initialize_database()
    connection = connect_database()
    try:
        repo = ArtifactRepository(connection)
        deleted = repo.clear_all_data()
    finally:
        connection.close()
    LOGGER.warning("[api] cleared runtime database rows deleted=%s", deleted)
    return {
        "status": "cleared",
        "db_path": str(DEFAULT_DATABASE_PATH),
        "deleted": deleted,
    }


@app.post("/agents/expansion")
def run_expansion(request: ExpansionRequest) -> dict[str, Any]:
    return _run_persisted_expansion(request)


@app.post("/agents/retrieval")
def run_retrieval(request: RetrievalRequest) -> dict[str, Any]:
    return _retrieve(
        request.expansion,
        top_k=request.top_k,
        vector_weight=request.vector_weight,
        keyword_weight=request.keyword_weight,
    )


@app.post("/agents/retrieval/entity")
def run_entity_retrieval(request: EntityRetrievalRequest) -> dict[str, Any]:
    return _retrieve_entity(request)


@app.post("/agents/metadata")
def run_metadata(request: MetadataRequest) -> dict[str, Any]:
    return _extract_metadata(request)


@app.post("/agents/solving")
def run_solving(request: SolvingRequest) -> dict[str, Any]:
    return _solve(request)


@app.post("/agents/reviewer")
def run_reviewer(request: ReviewerRequest) -> dict[str, Any]:
    return _review(request)


@app.post("/query")
def run_query(request: QueryRequest) -> dict[str, Any]:
    """Debug endpoint: run Expansion and Retrieval only."""

    expansion = _expand(request.question)
    retrieval = _retrieve(
        expansion,
        top_k=request.top_k,
        vector_weight=request.vector_weight,
        keyword_weight=request.keyword_weight,
    )
    return {
        "question": request.question,
        "expansion": expansion,
        "retrieval": retrieval,
    }


@app.post("/pipeline/expansion-retrieval", response_model=PipelineResponse)
def run_expansion_retrieval_pipeline(request: QueryRequest) -> PipelineResponse:
    """Run Expansion + Retrieval and persist artifacts."""

    return _run_expansion_retrieval_pipeline(request)


@app.post("/pipeline/expansion-retrieval-solving", response_model=PipelineResponse)
def run_expansion_retrieval_solving_pipeline(request: QueryRequest) -> PipelineResponse:
    """Run Expansion + Retrieval + Solving and persist artifacts."""

    return _run_expansion_retrieval_solving_pipeline(request)


@app.post("/workflow/query", response_model=WorkflowResponse)
def run_workflow_query(request: WorkflowRequest) -> WorkflowResponse:
    """Run the full LangGraph workflow and persist artifacts to MySQL."""

    _check_weights(request.vector_weight, request.keyword_weight)
    LOGGER.info(
        "[api] workflow query thread_id=%s top_k=%s max_retrieval_rounds=%s max_review_rounds=%s",
        request.thread_id,
        request.top_k,
        request.max_retrieval_rounds,
        request.max_review_rounds,
    )
    try:
        state = run_financial_workflow(
            request.question,
            db_path=DEFAULT_DATABASE_PATH,
            thread_id=request.thread_id,
            deps=_workflow_deps(
                top_k=request.top_k,
                vector_weight=request.vector_weight,
                keyword_weight=request.keyword_weight,
            ),
            max_retrieval_rounds=request.max_retrieval_rounds,
            max_review_rounds=request.max_review_rounds,
        )
    except (QueryExpansionError, RetrievalError) as error:
        raise HTTPException(
            status_code=502,
            detail={"stage": "workflow", "message": str(error)},
        ) from error
    except Exception as error:
        LOGGER.exception("[api] workflow query failed")
        raise HTTPException(
            status_code=500,
            detail={"stage": "workflow", "message": str(error)},
        ) from error

    return _state_to_response(state)
