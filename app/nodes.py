"""Node functions for the research graph.

Each node takes the current ResearchState and returns a *partial* update —
LangGraph merges it in via the reducers defined in state.py. Nodes never
mutate state in place.
"""

import os

from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

from app.state import Claim, Contradiction, ResearchState
from app.tools import dedup_results, domain_of, fetch_clean_text, search

MAX_HOPS = int(os.environ.get("MAX_HOPS", 4))
DOMAIN_DIVERSITY_MIN = int(os.environ.get("DOMAIN_DIVERSITY_MIN", 2))

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)


# ---------- structured outputs for the two LLM-judgment steps ----------

class PlannerDecision(BaseModel):
    next_query: str = Field(description="The next search query to run, or empty if done")
    done: bool = Field(description="True if enough evidence has been gathered")
    reasoning: str = Field(description="One sentence on why")


class ExtractedClaims(BaseModel):
    claims: list[str] = Field(description="Atomic factual claims found in this source")


class CoverageCheck(BaseModel):
    sufficient: bool
    contradiction_notes: list[str] = Field(default_factory=list)


# ---------------------------- nodes -------------------------------------

def planner(state: ResearchState) -> dict:
    """Decide the next search query, or signal that research is complete."""
    if state["hop_count"] >= MAX_HOPS:
        return {"next_query": None, "coverage_sufficient": True}

    claims_summary = "\n".join(f"- {c['text']} ({c['source_domain']})" for c in state["claims"])
    prompt = (
        f"Research question: {state['question']}\n\n"
        f"Claims gathered so far:\n{claims_summary or '(none yet)'}\n\n"
        "Decide the next search query needed to make progress on the question, "
        "or mark done=true if there is enough evidence from at least "
        f"{DOMAIN_DIVERSITY_MIN} distinct domains to answer it fully."
    )
    decision = llm.with_structured_output(PlannerDecision).invoke(prompt)

    return {
        "next_query": None if decision.done else decision.next_query,
        "coverage_sufficient": decision.done,
        "sub_queries": [decision.next_query] if not decision.done else [],
    }


def search_fetch(state: ResearchState) -> dict:
    """Run the planned query, fetch top results, dedup against visited URLs."""
    query = state["next_query"]
    results = search(query)
    results = dedup_results(results, state["visited_urls"])[:3]

    fetched = []
    for r in results:
        text = fetch_clean_text(r["link"])
        if text:
            fetched.append({**r, "text": text[:4000]})  # cap length fed to the LLM

    return {
        "visited_urls": [r["link"] for r in results],
        "_fetched": fetched,  # transient, consumed by extract_claims below
    } | {"hop_count": state["hop_count"] + 1}


def extract_claims(state: ResearchState) -> dict:
    """Pull atomic, source-attached claims out of freshly fetched pages.

    This is the node that prevents citation hallucination: claims are
    extracted per-source, with the source URL attached at extraction time —
    never reconstructed later from the model's memory of the conversation.
    """
    fetched = state.get("_fetched", [])
    new_claims: list[Claim] = []

    for page in fetched:
        prompt = (
            f"Extract atomic factual claims relevant to: {state['question']}\n\n"
            f"Source text:\n{page['text']}"
        )
        result = llm.with_structured_output(ExtractedClaims).invoke(prompt)
        for text in result.claims:
            new_claims.append(
                Claim(
                    text=text,
                    source_url=page["link"],
                    source_domain=domain_of(page["link"]),
                    snippet=page["snippet"],
                    hop=state["hop_count"],
                )
            )

    return {"claims": new_claims}


def check_coverage(state: ResearchState) -> dict:
    """Check for contradictions between claims and confirm domain diversity.
    This node's output drives the conditional edge back to `planner` or
    forward to `generate_report` — see graph.py.
    """
    domains = {c["source_domain"] for c in state["claims"]}
    if len(domains) < DOMAIN_DIVERSITY_MIN and state["hop_count"] < MAX_HOPS:
        return {"coverage_sufficient": False}

    claims_text = "\n".join(f"- {c['text']} [{c['source_domain']}]" for c in state["claims"])
    prompt = (
        f"Question: {state['question']}\n\nClaims:\n{claims_text}\n\n"
        "Do any of these claims conflict with each other? List each conflict "
        "as a short note. If none conflict, return an empty list."
    )
    result = llm.with_structured_output(CoverageCheck).invoke(prompt)

    new_contradictions: list[Contradiction] = [
        Contradiction(claim_a=state["claims"][0], claim_b=state["claims"][-1], note=n)
        for n in result.contradiction_notes
    ]

    return {
        "coverage_sufficient": state["coverage_sufficient"] or result.sufficient,
        "contradictions": new_contradictions,
    }


def generate_report(state: ResearchState) -> dict:
    """Write the final report. Only reads from state['claims'] — never
    free-writes from the model's running memory of the conversation.
    """
    claims_text = "\n".join(
        f"- {c['text']} (source: {c['source_url']})" for c in state["claims"]
    )
    contradictions_text = "\n".join(f"- {c['note']}" for c in state["contradictions"]) or "None found."

    prompt = (
        f"Question: {state['question']}\n\n"
        f"Claims (each MUST be cited by its source URL in the report):\n{claims_text}\n\n"
        f"Known contradictions to surface explicitly:\n{contradictions_text}\n\n"
        "Write a concise report answering the question. Cite the source URL "
        "inline after every factual sentence. If claims conflict, say so "
        "explicitly rather than silently picking one."
    )
    response = llm.invoke(prompt)
    return {"final_report": response.content}
