"""build_retrieval_graph() and the retrieve_entity() convenience wrapper."""

from __future__ import annotations

import math
from functools import partial
from typing import Any

from langchain_core.runnables import Runnable
from langgraph.graph import END, START, StateGraph

from langgraph_agents.retrieval import nodes
from langgraph_agents.retrieval.errors import RetrievalError
from langgraph_agents.retrieval.skills.ranking_policy import (
    DEFAULT_KEYWORD_WEIGHT,
    DEFAULT_RRF_K,
    DEFAULT_TOP_K,
    DEFAULT_VECTOR_WEIGHT,
)
from langgraph_agents.retrieval.state import (
    RetrievalInput,
    RetrievalOutput,
    RetrievalState,
)
from langgraph_agents.retrieval.tools import embed_queries, fetch_entity_chunks
from langgraph_agents.solving.run_log import LoggedGraph


def _validate_settings(top_k: int, rrf_k: int, vector_weight: float, keyword_weight: float) -> None:
    if any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in (top_k, rrf_k)):
        raise RetrievalError("top_k and rrf_k must be positive integers.")
    if (
        not math.isfinite(vector_weight)
        or not math.isfinite(keyword_weight)
        or vector_weight < 0
        or keyword_weight < 0
        or vector_weight + keyword_weight <= 0
    ):
        raise RetrievalError("RRF weights must be non-negative and have a positive sum.")


def build_retrieval_graph(
    *,
    embed: Runnable | None = None,
    fetch_chunks: Runnable | None = None,
    top_k: int = DEFAULT_TOP_K,
    rrf_k: int = DEFAULT_RRF_K,
    vector_weight: float = DEFAULT_VECTOR_WEIGHT,
    keyword_weight: float = DEFAULT_KEYWORD_WEIGHT,
    max_retries: int = 1,
):
    """Compile the Retrieval subgraph (input: one entity and its plan).

    START -> build_tasks -> [Send] retrieve_task (xN, parallel) -> collect
          -(needs evidence, retries left)-> broaden -> [Send] retrieve_task ... -> collect -> END
    """

    _validate_settings(top_k, rrf_k, vector_weight, keyword_weight)
    deps = nodes.RetrievalDeps(
        embed=embed or embed_queries,
        fetch_chunks=fetch_chunks or fetch_entity_chunks,
        top_k=top_k,
        rrf_k=rrf_k,
        vector_weight=vector_weight,
        keyword_weight=keyword_weight,
        max_retries=max_retries,
    )

    builder = StateGraph(RetrievalState, input_schema=RetrievalInput, output_schema=RetrievalOutput)
    builder.add_node("build_tasks", nodes.build_tasks)
    builder.add_node("retrieve_task", partial(nodes.retrieve_task, deps=deps))
    builder.add_node("collect", nodes.collect)
    builder.add_node("broaden", nodes.broaden)

    builder.add_edge(START, "build_tasks")
    builder.add_conditional_edges("build_tasks", nodes.fan_out_tasks, ["retrieve_task", "collect"])
    builder.add_edge("retrieve_task", "collect")
    builder.add_conditional_edges(
        "collect", partial(nodes.route_after_collect, deps=deps), ["broaden", END]
    )
    builder.add_conditional_edges("broaden", nodes.fan_out_tasks, ["retrieve_task", "collect"])
    return LoggedGraph(builder.compile(name="retrieval_agent"), agent="retrieval")


def retrieve_entity(request: dict[str, Any], **graph_kwargs: Any) -> dict[str, Any]:
    """Run the Retrieval subgraph once for ``{question, entity_index, entity, entity_plan}``."""

    return build_retrieval_graph(**graph_kwargs).invoke(request)["result"]
