# Multi-hop research agent (LangGraph)

A citation-grounded research agent built on LangGraph. Given a question, it plans
search hops, extracts source-attached claims, checks for contradictions or gaps,
and loops back for another hop until it has enough evidence — then writes a
report where every claim traces to a source.

## Structure

```
app/
  state.py    # ResearchState schema + reducers
  tools.py    # search (Serper) + fetch + dedup
  nodes.py    # planner, search_fetch, extract_claims, check_coverage, generate_report
  graph.py    # StateGraph assembly, conditional edges, checkpointer
  main.py     # CLI entrypoint
eval/
  questions.json  # sample multi-hop question set with expected facts
  run_eval.py     # scores the graph against questions.json
```

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # fill in ANTHROPIC_API_KEY and SERPER_API_KEY
```

## Run

```bash
python -m app.main "How did the two companies that merged to form X compare in revenue the year before the merger?"
```

## Design notes

- **State schema** (`app/state.py`) uses accumulator reducers (`Annotated[list, add]`)
  for anything that should grow across hops — claims, sources, contradictions —
  and plain overwrite fields for point-in-time state like `hop_count`. This is the
  single most consequential design decision in a LangGraph project; get it wrong
  and parallel/looped writes silently clobber each other.
- **The loop is a conditional edge**, not a Python `while`. `check_coverage` routes
  back to `planner` for another hop, or forward to `generate_report` when coverage
  is sufficient or the hop budget is hit. This is the part that's actually worth
  screenshotting for a portfolio writeup — it's the graph, not prose, that encodes
  "keep researching until you have enough."
- **Every claim keeps its source** (`app/nodes.py::extract_claims`). The report
  generator is only ever allowed to read from the `claims` list — it never free-
  writes from its own memory of the conversation, which is what prevents citation
  hallucination.
- **Checkpointing** defaults to `MemorySaver` for local dev. Swap in
  `PostgresSaver` for resumable, multi-instance production runs — the interface
  doesn't change, only the constructor.
- **Human-in-the-loop** hook is included but commented out in `graph.py`: compiling
  with `interrupt_before=["generate_report"]` pauses the graph whenever
  `contradictions` is non-empty, so a human can inspect conflicting sources before
  the final report is written.

## Next steps to harden this further

1. Add `sqlglot`-style validation if you extend `tools.py` with a SQL tool later.
2. Swap `MemorySaver` for `PostgresSaver` and wire a `thread_id` per research session.
3. Add LangSmith tracing (`LANGSMITH_TRACING=true`) or OpenInference instrumentation
   for node-level spans.
4. Expand `eval/questions.json` past the 5 samples — aim for 20-30 covering easy,
   contradiction-heavy, and genuinely multi-hop cases.
