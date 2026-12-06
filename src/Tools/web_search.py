from langchain_community.tools import DuckDuckGoSearchResults
from langchain_core.tools import tool

try:
    from langchain_tavily import TavilySearch
except ImportError:
    TavilySearch = None


@tool
def search(query: str) -> str:
    """Search the web for relevant information."""
    if TavilySearch is not None:
        try:
            tavily = TavilySearch(max_results=5)
            return str(tavily.invoke(query))
        except Exception as exc:
            print(f"Tavily unavailable, using DuckDuckGo: {exc}")

    try:
        duckduckgo = DuckDuckGoSearchResults(max_results=5)
        return str(duckduckgo.invoke(query))
    except Exception as exc:
        return f"Web search failed: {exc}"