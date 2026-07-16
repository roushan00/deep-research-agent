"""Search + fetch tools. Kept dependency-light and framework-agnostic —
these are plain functions, not LangChain tool objects, so they're easy to
unit test in isolation from the graph.
"""

import logging
import os
from urllib.parse import urlparse

import httpx
import trafilatura

logger = logging.getLogger(__name__)

SERPER_URL = "https://google.serper.dev/search"


def domain_of(url: str) -> str:
    return urlparse(url).netloc.replace("www.", "")


def search(query: str, num_results: int = 5) -> list[dict]:
    """Serper web search. Returns [{title, link, snippet}, ...]."""
    logger.info("Searching: %r (num=%d)", query, num_results)
    api_key = os.environ["SERPER_API_KEY"]
    resp = httpx.post(
        SERPER_URL,
        headers={"X-API-KEY": api_key, "Content-Type": "application/json"},
        json={"q": query, "num": num_results},
        timeout=15.0,
    )
    resp.raise_for_status()
    data = resp.json()
    results = [
        {"title": r.get("title", ""), "link": r["link"], "snippet": r.get("snippet", "")}
        for r in data.get("organic", [])
        if "link" in r
    ]
    logger.info("Search returned %d results", len(results))
    return results


def fetch_clean_text(url: str, timeout: float = 10.0) -> str | None:
    """Fetch a URL and extract readable article text. Returns None on failure
    rather than raising — the caller should treat a failed fetch as a dead
    end for that source, not a reason to crash the whole hop.
    """
    try:
        downloaded = trafilatura.fetch_url(url, no_ssl=True)
        if not downloaded:
            return None
        text = trafilatura.extract(downloaded, include_comments=False, favor_recall=True)
        return text
    except Exception:
        logger.warning("Exception fetching %s", url, exc_info=True)
        return None


def dedup_results(
    results: list[dict], already_visited: list[str], min_new_domains: int = 0
) -> list[dict]:
    """Drop URLs already visited this session. Domain-diversity enforcement
    (min_new_domains) is left to the planner node, which has visibility into
    visited_urls across the whole state — this helper only removes exact
    duplicates.
    """
    seen = set(already_visited)
    out = []
    for r in results:
        if r["link"] not in seen:
            out.append(r)
            seen.add(r["link"])
    return out
