"""Runs the research graph against eval/questions.json and scores:
  - citation validity: does every cited URL actually appear in state['claims']?
  - contradiction detection: for questions marked expects_contradiction, did
    the report surface a conflict rather than silently picking a side?
  - hop efficiency: how many hops were used vs. the labeled requires_hops.

This is intentionally simple — no LLM-as-judge for factual correctness yet.
Add that once the grounding and contradiction checks are solid; a judge
model is only trustworthy once you trust the thing feeding it evidence.
"""

import json
import re
import uuid
from pathlib import Path

from dotenv import load_dotenv

from app.graph import build_graph

load_dotenv()

QUESTIONS_PATH = Path(__file__).parent / "questions.json"
URL_RE = re.compile(r"https?://[^\s)]+")


def score_one(item: dict) -> dict:
    graph = build_graph()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    initial_state = {
        "question": item["question"],
        "sub_queries": [],
        "claims": [],
        "visited_urls": [],
        "contradictions": [],
        "hop_count": 0,
        "next_query": None,
        "coverage_sufficient": False,
        "final_report": "",
    }
    result = graph.invoke(initial_state, config)

    cited_urls = set(URL_RE.findall(result["final_report"]))
    known_urls = {c["source_url"] for c in result["claims"]}
    grounded = cited_urls.issubset(known_urls) if cited_urls else False

    contradiction_ok = True
    if item.get("expects_contradiction"):
        contradiction_ok = len(result["contradictions"]) > 0

    return {
        "id": item["id"],
        "citation_grounded": grounded,
        "cited_url_count": len(cited_urls),
        "hop_count": result["hop_count"],
        "requires_hops": item["requires_hops"],
        "contradiction_check_passed": contradiction_ok,
        "report": result["final_report"],
    }


def main():
    questions = json.loads(QUESTIONS_PATH.read_text())
    results = [score_one(q) for q in questions]

    grounded_rate = sum(r["citation_grounded"] for r in results) / len(results)
    contradiction_rate = sum(r["contradiction_check_passed"] for r in results) / len(results)

    print(f"Citation grounding rate: {grounded_rate:.0%}")
    print(f"Contradiction handling rate: {contradiction_rate:.0%}")
    for r in results:
        print(f"  {r['id']}: grounded={r['citation_grounded']} hops={r['hop_count']}/{r['requires_hops']}")


if __name__ == "__main__":
    main()
