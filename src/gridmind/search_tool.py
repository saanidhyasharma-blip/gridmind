from __future__ import annotations

try:
    from langchain_core.tools import tool
except ImportError:  # pragma: no cover
    def tool(func):  # type: ignore[no-redef]
        return func


@tool
def mock_searxng_search(query: str) -> str:
    """Return hardcoded recent-news style context for a search query."""

    query_lower = query.lower()

    if any(keyword in query_lower for keyword in ["crypto", "bitcoin", "etf"]):
        return "Bitcoin hits new all-time high amid regulatory ETF approvals."

    if any(keyword in query_lower for keyword in ["ai", "openai", "model", "automation"]):
        return "Major AI labs release new coding models as companies rethink junior developer hiring."

    if any(keyword in query_lower for keyword in ["market", "rates", "interest", "fed", "trading"]):
        return "Markets rally as traders price in possible interest-rate cuts later this year."

    if any(keyword in query_lower for keyword in ["ev", "electric vehicle", "battery"]):
        return "New EV battery studies show slower degradation and improved long-term capacity retention."

    if any(keyword in query_lower for keyword in ["privacy", "social media", "billionaire"]):
        return "Privacy advocates warn that social platforms are expanding behavioral data collection."

    return "Technology and markets remain volatile as public trust in institutions keeps shifting."
