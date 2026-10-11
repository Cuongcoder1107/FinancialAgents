"""API entry point for testing each LangGraph agent independently.

Run from ``Test/``:
    python -m uvicorn main.app:app --reload --port 8000
Then open http://127.0.0.1:8000/docs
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

from fastapi import FastAPI, HTTPException  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from langgraph_agents.expansion.graph import build_expansion_graph  # noqa: E402
from langgraph_agents.expansion.validators import QueryExpansionError  # noqa: E402
from langgraph_agents.integration.expansion_retrieval import (  # noqa: E402
    build_expansion_retrieval_graph,
)
from langgraph_agents.retrieval.errors import RetrievalError  # noqa: E402
from langgraph_agents.retrieval.graph import build_retrieval_graph  # noqa: E402
from langgraph_agents.retrieval.neo4j_store import close_driver  # noqa: E402
from langgraph_agents.shared.chat_model import ChatModelConfigError  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

app = FastAPI(title="Financial report agents (LangGraph)", version="0.1.0")


class ExpansionRequest(BaseModel):
    question: str = Field(min_length=1, examples=["ROE của VNM năm 2023 là bao nhiêu?"])
    review_findings: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Optional feedback from the Reviewer agent. Leave empty when testing alone.",
        examples=[[]],
    )
    missing_fields: list[str] = Field(
        default_factory=list,
        description="Optional fields the Reviewer reported missing. Leave empty when testing alone.",
        examples=[[]],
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
    if isinstance(error, ChatModelConfigError):
        raise HTTPException(status_code=503, detail=str(error)) from error
    if isinstance(error, (QueryExpansionError, RetrievalError)):
        raise HTTPException(status_code=422, detail=str(error)) from error
    raise error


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


class PipelineRequest(BaseModel):
    question: str = Field(min_length=1)
    include_trace: bool = False

    model_config = {
        "json_schema_extra": {"examples": [{"question": "Tính ROE của AAA năm 2024 trong báo cáo hợp nhất."}]}
    }


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/agents/expansion", response_model=ExpansionResponse)
def run_expansion(request: ExpansionRequest) -> ExpansionResponse:
    """Run the Expansion agent alone: question -> entities + per-entity plans."""

    payload = {
        "question": request.question.strip(),
        "review_findings": request.review_findings,
        "missing_fields": request.missing_fields,
    }
    try:
        result, trace = _run_graph(_expansion_graph(), payload, request.include_trace)
    except (ChatModelConfigError, QueryExpansionError) as error:
        _raise_http(error)
    return ExpansionResponse(result=result, trace=trace)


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


@app.post("/pipelines/expansion-retrieval", response_model=ExpansionResponse)
def run_expansion_retrieval(request: PipelineRequest) -> ExpansionResponse:
    """Run Expansion then Retrieval (one entity at a time) on a real question."""

    try:
        result, trace = _run_graph(
            _expansion_retrieval_graph(), {"question": request.question.strip()}, request.include_trace
        )
    except (ChatModelConfigError, QueryExpansionError, RetrievalError) as error:
        _raise_http(error)
    return ExpansionResponse(result=result, trace=trace)

