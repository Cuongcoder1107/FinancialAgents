"""build_expansion_graph() and the expand_query() compatibility wrapper."""

from __future__ import annotations

from functools import partial
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.runnables import Runnable
from langgraph.graph import END, START, StateGraph

from langgraph_agents.expansion import nodes
from langgraph_agents.expansion.state import (
    ExpansionInput,
    ExpansionOutput,
    ExpansionState,
)
from langgraph_agents.expansion.tools import (
    get_formula_plan_for_metric,
    list_supported_formula_metrics,
    lookup_company_by_symbol,
    search_companies_by_name,
)
from langgraph_agents.expansion.validators import QueryExpansionError
from langgraph_agents.shared.chat_model import build_chat_model
from langgraph_agents.solving.run_log import LoggedGraph


def build_expansion_graph(
    *,
    llm: BaseChatModel | None = None,
    lookup_by_symbol: Runnable | None = None,
    search_candidates: Runnable | None = None,
    get_formula_plan: Runnable | None = None,
    list_metrics: Runnable | None = None,
    max_retries: int = 2,
):
    """Compile the Expansion subgraph.

    START -> extract_entities -(retry | other)-> resolve_companies
          -> [Send] plan_entity (xN, parallel) -> finalize -> END
    """

    deps = nodes.ExpansionDeps(
        llm=llm or build_chat_model("expansion", max_tokens=800),
        lookup_by_symbol=lookup_by_symbol or lookup_company_by_symbol,
        search_candidates=search_candidates or search_companies_by_name,
        get_formula_plan=get_formula_plan or get_formula_plan_for_metric,
        list_metrics=list_metrics or list_supported_formula_metrics,
        max_retries=max_retries,
    )

    builder = StateGraph(ExpansionState, input_schema=ExpansionInput, output_schema=ExpansionOutput)
    builder.add_node("extract_entities", partial(nodes.extract_entities, deps=deps))
    builder.add_node("resolve_companies", partial(nodes.resolve_companies, deps=deps))
    builder.add_node("plan_entity", partial(nodes.plan_entity, deps=deps))
    builder.add_node("finalize", nodes.finalize)

    builder.add_edge(START, "extract_entities")
    builder.add_conditional_edges(
        "extract_entities",
        nodes.route_after_extraction,
        ["extract_entities", "resolve_companies", "finalize"],
    )
    builder.add_conditional_edges("resolve_companies", nodes.fan_out_plans, ["plan_entity", "finalize"])
    builder.add_edge("plan_entity", "finalize")
    builder.add_edge("finalize", END)
    return LoggedGraph(builder.compile(name="expansion_agent"), agent="expansion")


def expand_query(
    question: str,
    *,
    review_findings: list[dict[str, Any]] | None = None,
    missing_fields: list[str] | None = None,
    **graph_kwargs: Any,
) -> dict[str, Any]:
    """Drop-in replacement for the legacy ``expand_query`` backed by the subgraph."""

    if not question or not question.strip():
        raise QueryExpansionError("The user question cannot be empty.")
    graph = build_expansion_graph(**graph_kwargs)
    output = graph.invoke(
        {
            "question": question.strip(),
            "review_findings": review_findings or [],
            "missing_fields": missing_fields or [],
        }
    )
    return output["result"]
