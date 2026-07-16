"""Assembles the research agent as a LangGraph StateGraph.

The multi-hop loop is expressed as a conditional edge from check_coverage
back to planner (another hop) or forward to generate_report (done) — this
is the part that replaces a hand-rolled while-loop with something the
framework can checkpoint, interrupt, and resume.
"""

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from app.nodes import check_coverage, extract_claims, generate_report, planner, search_fetch
from app.state import ResearchState


def route_after_coverage(state: ResearchState) -> str:
    if state["coverage_sufficient"]:
        return "generate_report"
    return "planner"


def route_after_planner(state: ResearchState) -> str:
    if state["next_query"] is None:
        return "generate_report"
    return "search_fetch"


def build_graph(checkpointer=None):
    graph = StateGraph(ResearchState)

    graph.add_node("planner", planner)
    graph.add_node("search_fetch", search_fetch)
    graph.add_node("extract_claims", extract_claims)
    graph.add_node("check_coverage", check_coverage)
    graph.add_node("generate_report", generate_report)

    graph.add_edge(START, "planner")
    graph.add_conditional_edges(
        "planner", route_after_planner, {"search_fetch": "search_fetch", "generate_report": "generate_report"}
    )
    graph.add_edge("search_fetch", "extract_claims")
    graph.add_edge("extract_claims", "check_coverage")
    graph.add_conditional_edges(
        "check_coverage", route_after_coverage, {"planner": "planner", "generate_report": "generate_report"}
    )
    graph.add_edge("generate_report", END)

    # Swap MemorySaver() for PostgresSaver.from_conn_string(DSN) in production —
    # the graph definition above doesn't change at all.
    checkpointer = checkpointer or MemorySaver()

    # To pause for human review whenever contradictions are found, compile with:
    #   graph.compile(checkpointer=checkpointer, interrupt_before=["generate_report"])
    # then check state["contradictions"] before calling graph.invoke(None, config)
    # to resume.
    return graph.compile(checkpointer=checkpointer)
