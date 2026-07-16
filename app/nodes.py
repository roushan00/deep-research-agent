"""Node functions for the research graph.

Each node takes the current ResearchState and returns a *partial* update —
LangGraph merges it in via the reducers defined in state.py. Nodes never
mutate state in place.
"""

import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

from app.state import Claim, Contradiction, ResearchState
from app.tools import dedup_results, domain_of, fetch_clean_text, search

logger = logging.getLogger(__name__)

MAX_HOPS = int(os.environ.get("MAX_HOPS", 4))
DOMAIN_DIVERSITY_MIN = int(os.environ.get("DOMAIN_DIVERSITY_MIN", 2))

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)


# ---------- structured outputs for the LLM-judgment steps ----------

class PlannerDecision(BaseModel):
    next_query: str = Field(description="The next search query to run, or empty if done")
    done: bool = Field(description="True if enough evidence has been gathered")
    reasoning: str = Field(description="One sentence on why")


class ExtractedClaims(BaseModel):
    claims: list[str] = Field(description="Atomic factual claims found in this source")


class ConflictPair(BaseModel):
    claim_a_index: int = Field(description="Zero-based index of the first conflicting claim")
    claim_b_index: int = Field(description="Zero-based index of the second conflicting claim")
    note: str = Field(description="Short description of the conflict")


class CoverageCheck(BaseModel):
    sufficient: bool
    conflicts: list[ConflictPair] = Field(default_factory=list)


# ---------------------------- nodes -------------------------------------

def planner(state: ResearchState) -> dict:
    """Decide the next search query, or signal that research is complete."""
    if state["hop_count"] >= MAX_HOPS:
        logger.info("Max hops (%d) reached, stopping research", MAX_HOPS)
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
    logger.info("Planner decision: done=%s, query=%r, reason=%s", decision.done, decision.next_query, decision.reasoning)

    return {
        "next_query": None if decision.done else decision.next_query,
        "coverage_sufficient": decision.done,
        "sub_queries": [decision.next_query] if not decision.done else [],
    }


def search_and_extract(state: ResearchState) -> dict:
    """Search, fetch pages, and extract claims in a single node.

    Merging search+fetch+extract avoids passing transient fetched page data
    through the state, which would break checkpoint serialization.
    """
    query = state["next_query"]
    logger.info("Hop %d: searching for %r", state["hop_count"] + 1, query)

    results = search(query)
    results = dedup_results(results, state["visited_urls"])[:3]
    logger.info("Got %d results after dedup", len(results))

    new_claims: list[Claim] = []
    new_urls: list[str] = [r["link"] for r in results]

    # Fetch pages in parallel
    fetched: dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        future_to_result = {pool.submit(fetch_clean_text, r["link"]): r for r in results}
        for future in as_completed(future_to_result):
            r = future_to_result[future]
            text = future.result()
            if text:
                fetched[r["link"]] = {**r, "text": text[:4000]}
            else:
                logger.warning("Failed to fetch %s", r["link"])

    logger.info("Fetched %d/%d pages successfully", len(fetched), len(results))

    # Extract claims from each fetched page
    for link, page in fetched.items():
        prompt = (
            f"Extract atomic factual claims relevant to: {state['question']}\n\n"
            f"Source text:\n{page['text']}"
        )
        extracted = llm.with_structured_output(ExtractedClaims).invoke(prompt)
        logger.info("Extracted %d claims from %s", len(extracted.claims), link)

        for claim_text in extracted.claims:
            new_claims.append(
                Claim(
                    text=claim_text,
                    source_url=link,
                    source_domain=domain_of(link),
                    snippet=page["snippet"],
                    hop=state["hop_count"] + 1,
                )
            )

    return {
        "visited_urls": new_urls,
        "claims": new_claims,
        "hop_count": state["hop_count"] + 1,
    }


def check_coverage(state: ResearchState) -> dict:
    """Check for contradictions between claims and confirm domain diversity."""
    domains = {c["source_domain"] for c in state["claims"]}
    logger.info("Coverage check: %d claims from %d domains", len(state["claims"]), len(domains))

    if len(domains) < DOMAIN_DIVERSITY_MIN and state["hop_count"] < MAX_HOPS:
        logger.info("Insufficient domain diversity (%d < %d), continuing", len(domains), DOMAIN_DIVERSITY_MIN)
        return {"coverage_sufficient": False}

    numbered_claims = "\n".join(
        f"[{i}] {c['text']} [{c['source_domain']}]" for i, c in enumerate(state["claims"])
    )
    prompt = (
        f"Question: {state['question']}\n\n"
        f"Claims (indexed):\n{numbered_claims}\n\n"
        "Do any of these claims conflict with each other? For each conflict, "
        "return the zero-based indices of the two conflicting claims and a "
        "short note. If none conflict, return an empty list."
    )
    result = llm.with_structured_output(CoverageCheck).invoke(prompt)

    claims = state["claims"]
    new_contradictions: list[Contradiction] = []
    for conflict in result.conflicts:
        idx_a = conflict.claim_a_index
        idx_b = conflict.claim_b_index
        if 0 <= idx_a < len(claims) and 0 <= idx_b < len(claims):
            new_contradictions.append(
                Contradiction(claim_a=claims[idx_a], claim_b=claims[idx_b], note=conflict.note)
            )
            logger.info("Contradiction found: [%d] vs [%d] — %s", idx_a, idx_b, conflict.note)

    logger.info("Coverage sufficient=%s, contradictions=%d", result.sufficient, len(new_contradictions))
    return {
        "coverage_sufficient": result.sufficient,
        "contradictions": new_contradictions,
    }


def generate_report(state: ResearchState) -> dict:
    """Write the final report using only collected claims."""
    logger.info("Generating report from %d claims and %d contradictions", len(state["claims"]), len(state["contradictions"]))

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
    logger.info("Report generated (%d chars)", len(response.content))
    return {"final_report": response.content}
