"""State schema for the multi-hop research agent.

Accumulator fields (Annotated[list, add]) grow across hops and survive
checkpoint restarts. Plain fields are overwritten each time a node returns
them — use those only for point-in-time state, never for anything you want
to keep a history of.
"""

from operator import add
from typing import Annotated, TypedDict


class Claim(TypedDict):
    text: str
    source_url: str
    source_domain: str
    snippet: str
    hop: int


class Contradiction(TypedDict):
    claim_a: Claim
    claim_b: Claim
    note: str


class ResearchState(TypedDict):
    # set once at the start, never overwritten
    question: str

    # accumulate across hops
    sub_queries: Annotated[list[str], add]
    claims: Annotated[list[Claim], add]
    visited_urls: Annotated[list[str], add]
    contradictions: Annotated[list[Contradiction], add]

    # overwritten each hop — current status, not history
    hop_count: int
    next_query: str | None
    coverage_sufficient: bool

    # written once at the end
    final_report: str


def make_initial_state(question: str) -> ResearchState:
    return ResearchState(
        question=question,
        sub_queries=[],
        claims=[],
        visited_urls=[],
        contradictions=[],
        hop_count=0,
        next_query=None,
        coverage_sufficient=False,
        final_report="",
    )
