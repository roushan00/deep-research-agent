import logging
import sys
import uuid

from dotenv import load_dotenv

from app.graph import build_graph
from app.state import make_initial_state

load_dotenv()
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s %(levelname)s %(message)s",
)


def run(question: str) -> str:
    graph = build_graph()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    result = graph.invoke(make_initial_state(question), config)
    return result["final_report"]


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -m app.main '<research question>'")
        sys.exit(1)
    print(run(sys.argv[1]))
