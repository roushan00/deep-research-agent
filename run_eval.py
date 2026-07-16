"""Runs the research graph against questions.json and scores:
  - citation validity: does every cited URL actually appear in state['claims']?
  - fact recall: does the report mention each expected fact?
  - contradiction detection: for questions marked expects_contradiction, did
    the report surface a conflict rather than silently picking a side?
  - hop efficiency: how many hops were used vs. the labeled requires_hops.
"""

import json
import logging
import re
import uuid
from pathlib import Path

from dotenv import load_dotenv

from app.graph import build_graph
from app.state import make_initial_state

load_dotenv()
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)

QUESTIONS_PATH = Path(__file__).parent / "questions.json"
URL_RE = re.compile(r"https?://[^\s)\]]+")


def check_fact_recall(report: str, expected_facts: list[str]) -> dict:
    """Check how many expected facts are mentioned in the report.

    Uses simple case-insensitive substring matching. Each expected fact is a
    short phrase that should appear (or be paraphrased) in the report.
    """
    report_lower = report.lower()
    hits = []
    misses = []
    for fact in expected_facts:
        # Split the fact into key terms and check if most are present
        terms = [t.strip().lower() for t in re.split(r"[,\s]+", fact) if len(t.strip()) > 3]
        matched_terms = sum(1 for t in terms if t in report_lower)
        if terms and matched_terms / len(terms) >= 0.5:
            hits.append(fact)
        else:
            misses.append(fact)
    return {
        "recall": len(hits) / len(expected_facts) if expected_facts else 1.0,
        "hits": hits,
        "misses": misses,
    }


def score_one(item: dict) -> dict:
    logger.info("Evaluating %s: %s", item["id"], item["question"][:80])
    graph = build_graph()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    result = graph.invoke(make_initial_state(item["question"]), config)

    cited_urls = set(URL_RE.findall(result["final_report"]))
    known_urls = {c["source_url"] for c in result["claims"]}
    grounded = cited_urls.issubset(known_urls) if cited_urls else False

    fact_result = check_fact_recall(
        result["final_report"], item.get("expected_facts", [])
    )

    contradiction_ok = True
    if item.get("expects_contradiction"):
        contradiction_ok = len(result["contradictions"]) > 0

    return {
        "id": item["id"],
        "citation_grounded": grounded,
        "cited_url_count": len(cited_urls),
        "hop_count": result["hop_count"],
        "requires_hops": item["requires_hops"],
        "fact_recall": fact_result["recall"],
        "fact_hits": fact_result["hits"],
        "fact_misses": fact_result["misses"],
        "contradiction_check_passed": contradiction_ok,
        "report": result["final_report"],
    }


def main():
    questions = json.loads(QUESTIONS_PATH.read_text())
    results = [score_one(q) for q in questions]

    grounded_rate = sum(r["citation_grounded"] for r in results) / len(results)
    contradiction_rate = sum(r["contradiction_check_passed"] for r in results) / len(results)
    avg_fact_recall = sum(r["fact_recall"] for r in results) / len(results)

    print(f"\n{'='*60}")
    print(f"Citation grounding rate: {grounded_rate:.0%}")
    print(f"Fact recall rate:        {avg_fact_recall:.0%}")
    print(f"Contradiction handling:  {contradiction_rate:.0%}")
    print(f"{'='*60}")
    for r in results:
        status = "PASS" if r["citation_grounded"] and r["fact_recall"] >= 0.5 else "FAIL"
        print(f"  [{status}] {r['id']}: grounded={r['citation_grounded']} "
              f"recall={r['fact_recall']:.0%} hops={r['hop_count']}/{r['requires_hops']}")
        if r["fact_misses"]:
            print(f"         missed: {r['fact_misses']}")


if __name__ == "__main__":
    main()
