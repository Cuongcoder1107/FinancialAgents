"""API entry point for testing each LangGraph agent independently.

Run from ``VietFinDocAgent/``:
    python -m uvicorn main.app:app --reload --port 8000
Open http://127.0.0.1:8000 for the chatbot or /docs for the API.
"""

from __future__ import annotations

import logging
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from fastapi import FastAPI, HTTPException, Path as PathParameter  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from langgraph_agents.expansion.graph import build_expansion_graph  # noqa: E402
from langgraph_agents.expansion.validators import QueryExpansionError  # noqa: E402
from langgraph_agents.integration.expansion_retrieval import (  # noqa: E402
    build_expansion_retrieval_graph,
)
from langgraph_agents.integration.expansion_retrieval_solving import (  # noqa: E402
    build_expansion_retrieval_solving_graph,
)
from langgraph_agents.integration.answer_generation import (
    AnswerGenerationError,
    AnswerGenerationModelError,
)
from langgraph_agents.reviewer.validators import ReviewerError  # noqa: E402
from langgraph_agents.retrieval.errors import RetrievalError  # noqa: E402
from langgraph_agents.retrieval.graph import build_retrieval_graph  # noqa: E402
from langgraph_agents.retrieval.neo4j_store import close_driver, query_chunk_text  # noqa: E402
from langgraph_agents.shared.chat_model import ChatModelConfigError  # noqa: E402
from langgraph_agents.solving.graph import build_solving_graph  # noqa: E402
from langgraph_agents.solving.run_log import solving_log_session  # noqa: E402
from langgraph_agents.solving.validators import SolvingError  # noqa: E402
from storage.database import connect_database, initialize_database  # noqa: E402
from storage.repositories import ArtifactRepository, StorageRepositoryError, new_id  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
LOGGER = logging.getLogger(__name__)

app = FastAPI(title="Financial report agents (LangGraph)", version="0.1.0")
app.mount("/assets/fonts", StaticFiles(directory=Path(__file__).with_name("assets") / "fonts"), name="chatbot_fonts")


@app.get("/", response_class=FileResponse, include_in_schema=False)
def chatbot() -> FileResponse:
    return FileResponse(Path(__file__).with_name("chatbot.html"), media_type="text/html")


@app.get("/assets/markdown-it.min.js", response_class=FileResponse, include_in_schema=False)
def chatbot_markdown_script() -> FileResponse:
    return FileResponse(
        Path(__file__).with_name("vendor") / "markdown-it.min.js",
        media_type="text/javascript",
    )


@app.get("/assets/financial-report.webp", response_class=FileResponse, include_in_schema=False)
def chatbot_report_illustration() -> FileResponse:
    return FileResponse(
        Path(__file__).with_name("assets") / "financial-report.webp",
        media_type="image/webp",
    )


@app.get("/sources/{evidence_id}", include_in_schema=False)
def chatbot_source(evidence_id: str = PathParameter(pattern=r"^[a-f0-9]{64}$")) -> dict[str, str]:
    try:
        text = query_chunk_text(evidence_id)
    except RetrievalError as error:
        raise HTTPException(status_code=503, detail="Không thể tải nội dung nguồn.") from error
    if text is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy đoạn trích.")
    return {"text": text}


class ExpansionRequest(BaseModel):
    question: str = Field(min_length=1, examples=["ROE của VNM năm 2023 là bao nhiêu?"])
    session_id: str | None = Field(
        default=None,
        description="Optional existing session id. Leave null to create a new session.",
    )
    thread_id: str | None = Field(
        default=None,
        description="Optional workflow thread id. Leave null to create one.",
    )
    include_trace: bool = Field(default=False, description="Return per-node updates for debugging.")

    model_config = {
        "json_schema_extra": {
            "examples": [{"question": "Tính ROE của AAA năm 2024 trong báo cáo hợp nhất."}]
        }
    }


class ExpansionResponse(BaseModel):
    result: dict[str, Any]
    trace: list[dict[str, Any]] | None = None
    session_id: str | None = None
    thread_id: str | None = None
    agent_run_id: str | None = None
    expansion_output_ids: list[str] = Field(default_factory=list)


@lru_cache(maxsize=1)
def _expansion_graph():
    return build_expansion_graph()


@lru_cache(maxsize=8)
def _retrieval_graph(top_k: int):
    return build_retrieval_graph(top_k=top_k)


@lru_cache(maxsize=1)
def _expansion_retrieval_graph():
    return build_expansion_retrieval_graph(
        expansion_graph=_expansion_graph(), retrieval_graph=_retrieval_graph(5)
    )


@lru_cache(maxsize=1)
def _solving_graph():
    return build_solving_graph()


@lru_cache(maxsize=5)
def _expansion_retrieval_solving_graph(max_review_rounds: int = 2):
    return build_expansion_retrieval_solving_graph(
        expansion_graph=_expansion_graph(),
        retrieval_graph=_retrieval_graph(5),
        solving_graph=_solving_graph(),
        max_review_rounds=max_review_rounds,
    )


@app.on_event("shutdown")
def _shutdown() -> None:
    close_driver()


def _run_graph(graph: Any, payload: dict[str, Any], include_trace: bool) -> tuple[dict[str, Any], list | None]:
    """Invoke a graph; with tracing, also collect the per-node updates."""

    if not include_trace:
        return graph.invoke(payload)["result"], None
    trace: list[dict[str, Any]] = []
    result: dict[str, Any] | None = None
    for update in graph.stream(payload, stream_mode="updates"):
        for node, data in update.items():
            trace.append({"node": node, "update": data})
            if data and "result" in data:
                result = data["result"]
    if result is None:
        raise HTTPException(status_code=500, detail="Graph produced no result.")
    return result, trace


def _raise_http(error: Exception) -> None:
    if isinstance(error, (ChatModelConfigError, AnswerGenerationModelError)):
        raise HTTPException(status_code=503, detail=str(error)) from error
    if isinstance(
        error,
        (
            QueryExpansionError,
            RetrievalError,
            SolvingError,
            AnswerGenerationError,
            ReviewerError,
        ),
    ):
        raise HTTPException(status_code=422, detail=str(error)) from error
    if isinstance(error, StorageRepositoryError):
        raise HTTPException(status_code=500, detail=str(error)) from error
    raise error


def _start_agent_run(
    *,
    user_question: str,
    session_id: str | None,
    thread_id: str | None,
    agent_name: str,
    input_payload: dict[str, Any],
) -> tuple[Any, ArtifactRepository, str, str, str]:
    initialize_database()
    connection = connect_database()
    repo = ArtifactRepository(connection)
    resolved_session_id = session_id or new_id("session")
    resolved_thread_id = thread_id or resolved_session_id
    existing_session = repo.get_session(resolved_session_id)
    if existing_session is None:
        repo.create_session(
            session_id=resolved_session_id,
            thread_id=resolved_thread_id,
            user_question=user_question,
            status="running",
        )
    else:
        repo.update_session_status(resolved_session_id, status="running")
    run_id = repo.create_agent_run(
        session_id=resolved_session_id,
        agent_name=agent_name,
        input_payload=input_payload,
    )
    return connection, repo, resolved_session_id, resolved_thread_id, run_id


class RetrievalRequest(BaseModel):
    question: str = Field(min_length=1)
    entity_index: int = Field(default=0, ge=0)
    entity: dict[str, Any]
    entity_plan: dict[str, Any]
    top_k: int = Field(default=5, ge=1, le=50)
    include_trace: bool = False

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "question": "Tính ROE của AAA năm 2024",
                    "entity_index": 0,
                    "entity": {
                        "company_code": "AAA",
                        "company_name": "Công ty Cổ phần Nhựa An Phát Xanh",
                        "report_year": 2024,
                        "reporting_period": "cả năm",
                        "report_type": "hợp nhất",
                    },
                    "entity_plan": {
                        "intent": "search",
                        "retrieval_plan": {
                            "semantic_query": "doanh thu thuần năm 2024",
                            "keywords": ["doanh thu thuần"],
                            "required_chunk_type": "table",
                        },
                    },
                }
            ]
        }
    }


class SolvingRequest(BaseModel):
    question: str = Field(min_length=1, examples=["Tính ROE của AAA năm 2024."])
    entity_index: int = Field(ge=0)
    entity: dict[str, Any]
    entity_plan: dict[str, Any]
    retrieval_result: dict[str, Any]
    include_trace: bool = Field(default=False, description="Return per-node updates for debugging.")


class PipelineRequest(BaseModel):
    question: str = Field(min_length=1)
    include_trace: bool = False

    model_config = {
        "extra": "forbid",
        "json_schema_extra": {
            "examples": [{"question": "Chiến lược kinh doanh của AAA năm 2024 là gì?"}]
        },
    }


class ReviewPipelineRequest(PipelineRequest):
    max_review_rounds: int = Field(default=2, ge=1, le=5)

    model_config = {
        "extra": "forbid",
        "json_schema_extra": {
            "examples": [
                {
                    "question": "Tính ROE của AAA năm 2024 trong báo cáo hợp nhất.",
                    "max_review_rounds": 2,
                }
            ]
        },
    }


class ClearMySQLRecordsRequest(BaseModel):
    confirm: bool = Field(
        description="Must be true to permanently delete all application records in MySQL."
    )


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/dev/clear-database")
def clear_mysql_records(request: ClearMySQLRecordsRequest) -> dict[str, Any]:
    """Delete application records from MySQL while preserving its schema and Neo4j data."""

    if not request.confirm:
        raise HTTPException(
            status_code=400,
            detail="Set confirm=true to delete all application records from MySQL.",
        )

    connection = None
    try:
        connection = connect_database()
        deleted_records = ArtifactRepository(connection).clear_all_data()
        return {"status": "cleared", "deleted_records_by_table": deleted_records}
    except Exception as error:
        LOGGER.exception("Failed to clear application records from MySQL.")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to clear MySQL records: {error}",
        ) from error
    finally:
        if connection is not None:
            connection.close()


@app.post("/agents/expansion", response_model=ExpansionResponse)
def run_expansion(request: ExpansionRequest) -> ExpansionResponse:
    """Run the Expansion agent alone: question -> entities + per-entity plans."""

    question = request.question.strip()
    payload = {"question": question}
    connection = None
    repo = None
    session_id = None
    thread_id = None
    run_id = None
    output_ids: list[str] = []
    try:
        connection, repo, session_id, thread_id, run_id = _start_agent_run(
            user_question=question,
            session_id=request.session_id,
            thread_id=request.thread_id,
            agent_name="expansion",
            input_payload=payload,
        )
        result, trace = _run_graph(_expansion_graph(), payload, request.include_trace)
        output_ids = repo.save_expansion_result(
            session_id=session_id,
            agent_run_id=run_id,
            expansion_output=result,
        )
        repo.finish_agent_run(run_id, status="completed", output_payload=result)
        repo.update_session_status(session_id, status="completed")
    except (ChatModelConfigError, QueryExpansionError, StorageRepositoryError) as error:
        if repo is not None and run_id is not None:
            repo.finish_agent_run(
                run_id,
                status="failed",
                error_payload={"type": type(error).__name__, "message": str(error)},
            )
        if repo is not None and session_id is not None:
            repo.update_session_status(session_id, status="failed")
        _raise_http(error)
    finally:
        if connection is not None:
            connection.close()
    return ExpansionResponse(
        result=result,
        trace=trace,
        session_id=session_id,
        thread_id=thread_id,
        agent_run_id=run_id,
        expansion_output_ids=output_ids,
    )


@app.post("/agents/retrieval", response_model=ExpansionResponse)
def run_retrieval(request: RetrievalRequest) -> ExpansionResponse:
    """Run the Retrieval agent alone for one entity and its plan (real Neo4j + embeddings)."""

    payload = {
        "question": request.question.strip(),
        "entity_index": request.entity_index,
        "entity": request.entity,
        "entity_plan": request.entity_plan,
    }
    try:
        result, trace = _run_graph(_retrieval_graph(request.top_k), payload, request.include_trace)
    except RetrievalError as error:
        _raise_http(error)
    return ExpansionResponse(result=result, trace=trace)


@app.post("/agents/solving", response_model=ExpansionResponse)
def run_solving(request: SolvingRequest) -> ExpansionResponse:
    """Run Solving for one entity using its Expansion plan and Retrieval evidence."""

    payload = {
        "question": request.question.strip(),
        "entity_index": request.entity_index,
        "entity": request.entity,
        "entity_plan": request.entity_plan,
        "retrieval_result": request.retrieval_result,
    }
    try:
        with solving_log_session():
            result, trace = _run_graph(_solving_graph(), payload, request.include_trace)
    except (ChatModelConfigError, SolvingError) as error:
        _raise_http(error)
    return ExpansionResponse(result=result, trace=trace)


@app.post("/pipelines/expansion-retrieval", response_model=ExpansionResponse)
def run_expansion_retrieval(request: PipelineRequest) -> ExpansionResponse:
    """Run Expansion then Retrieval (one entity at a time) on a real question."""

    try:
        result, trace = _run_graph(
            _expansion_retrieval_graph(), {"question": request.question.strip()}, request.include_trace
        )
    except (
        ChatModelConfigError,
        QueryExpansionError,
        RetrievalError,
        AnswerGenerationError,
    ) as error:
        _raise_http(error)
    return ExpansionResponse(result=result, trace=trace)


@app.post("/pipelines/expansion-retrieval-solving", response_model=ExpansionResponse)
def run_expansion_retrieval_solving(request: ReviewPipelineRequest) -> ExpansionResponse:
    """Run Expansion, Retrieval, and Solving to produce financial calculation answers."""

    try:
        with solving_log_session():
            result, trace = _run_graph(
                _expansion_retrieval_solving_graph(request.max_review_rounds),
                {"question": request.question.strip()},
                request.include_trace,
            )
    except (
        ChatModelConfigError,
        QueryExpansionError,
        RetrievalError,
        SolvingError,
        AnswerGenerationError,
        ReviewerError,
    ) as error:
        _raise_http(error)
    return ExpansionResponse(result=result, trace=trace)
