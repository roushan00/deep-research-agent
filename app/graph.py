"""Assembles the research agent as a LangGraph StateGraph.

The multi-hop loop is expressed as a conditional edge from check_coverage
back to planner (another hop) or forward to generate_report (done) — this
is the part that replaces a hand-rolled while-loop with something the
framework can checkpoint, interrupt, and resume.
"""

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from app.nodes import check_coverage, generate_report, planner, search_and_extract
from app.state import ResearchState


def route_after_coverage(state: ResearchState) -> str:
    if state["coverage_sufficient"]:
        return "generate_report"
    return "planner"


def route_after_planner(state: ResearchState) -> str:
    if state["next_query"] is None:
        return "generate_report"
    return "search_and_extract"


def build_graph(checkpointer=None):
    graph = StateGraph(ResearchState)

    graph.add_node("planner", planner)
    graph.add_node("search_and_extract", search_and_extract)
    graph.add_node("check_coverage", check_coverage)
    graph.add_node("generate_report", generate_report)

    graph.add_edge(START, "planner")
    graph.add_conditional_edges(
        "planner", route_after_planner,
        {"search_and_extract": "search_and_extract", "generate_report": "generate_report"},
    )
    graph.add_edge("search_and_extract", "check_coverage")
    graph.add_conditional_edges(
        "check_coverage", route_after_coverage,
        {"planner": "planner", "generate_report": "generate_report"},
    )
    graph.add_edge("generate_report", END)

    checkpointer = checkpointer or MemorySaver()

    return graph.compile(checkpointer=checkpointer)
