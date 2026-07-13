from tavily import TavilyClient

from .config import settings

_client = None


def get_tavily_client() -> TavilyClient:
    global _client
    if _client is None:
        if not settings.tavily_api_key:
            raise RuntimeError("TAVILY_API_KEY is not set")
        _client = TavilyClient(api_key=settings.tavily_api_key)
    return _client


def web_search(query: str, max_results: int = 5) -> list[dict]:
    """Run a Tavily web search and return a normalized list of results."""
    client = get_tavily_client()
    resp = client.search(
        query=query,
        max_results=max_results,
        include_answer=False,
        search_depth="advanced",
    )
    results = []
    for r in resp.get("results", []):
        results.append(
            {
                "title": r.get("title", "") or "Untitled source",
                "url": r.get("url", ""),
                "content": r.get("content", ""),
                "score": r.get("score", 0.0),
            }
        )
    return results
