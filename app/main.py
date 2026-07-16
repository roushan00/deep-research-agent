import sys
import uuid

from dotenv import load_dotenv

from app.graph import build_graph

load_dotenv()


def run(question: str) -> str:
    graph = build_graph()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    initial_state = {
        "question": question,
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
    return result["final_report"]


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -m app.main '<research question>'")
        sys.exit(1)
    print(run(sys.argv[1]))
