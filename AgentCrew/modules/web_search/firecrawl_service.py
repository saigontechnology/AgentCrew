import json
import os
import urllib.error
import urllib.request
from typing import Any

from dotenv import load_dotenv

FIRECRAWL_BASE_URL = "https://api.firecrawl.dev"
FIRECRAWL_APP_TITLE = "AgentCrew"


class FirecrawlSearchService:
    """Web search and page fetch through the Firecrawl API.

    Search uses ``POST /v2/search`` and page fetch uses ``POST /v2/scrape``.
    Both work without a key within a rate limit; FIRECRAWL_API_KEY is sent as
    ``Authorization: Bearer <key>`` when set. Crawling is not supported.
    """

    def __init__(self, timeout: float = 30):
        load_dotenv()
        self.api_key = (os.getenv("FIRECRAWL_API_KEY") or "").strip() or None
        self.timeout = timeout

    def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "User-Agent": FIRECRAWL_APP_TITLE,
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        request = urllib.request.Request(
            FIRECRAWL_BASE_URL + path,
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    def search(
        self,
        query: str,
        search_depth: str = "basic",
        topic: str = "general",
        include_domains: list[str] | None = None,
        exclude_domains: list[str] | None = None,
        max_results: int = 5,
    ) -> dict[str, Any]:
        """Search the web. Returns results in the same shape as Tavily."""
        body: dict[str, Any] = {"query": query, "limit": max(1, min(int(max_results), 100))}
        if include_domains:
            body["includeDomains"] = list(include_domains)
        if exclude_domains:
            body["excludeDomains"] = list(exclude_domains)
        try:
            data = self._post("/v2/search", body)
        except Exception as e:
            print(f"❌ Search error: {e!s}")
            return {"error": str(e)}

        payload = data.get("data") if isinstance(data, dict) else None
        if isinstance(payload, dict):
            items = payload.get("web") or []
        elif isinstance(payload, list):
            items = payload
        else:
            items = []

        return {
            "results": [
                {
                    "title": item.get("title") or "No title",
                    "url": item.get("url", ""),
                    "content": item.get("description") or item.get("markdown") or "",
                }
                for item in items
                if isinstance(item, dict) and item.get("url")
            ]
        }

    def extract(self, url: str, include_images: bool = False) -> dict[str, Any]:
        """Fetch a page as Markdown. Returns results in the same shape as Tavily."""
        try:
            data = self._post("/v2/scrape", {"url": url, "formats": ["markdown"]})
        except Exception as e:
            print(f"❌ Extract error: {e!s}")
            return {"failed_results": [{"url": url, "error": str(e)}]}

        page = data.get("data") if isinstance(data, dict) else None
        if not isinstance(page, dict):
            page = {}
        metadata = page.get("metadata") or {}
        return {
            "results": [
                {
                    "url": metadata.get("sourceURL") or metadata.get("url") or url,
                    "raw_content": page.get("markdown") or "",
                    "images": [],
                }
            ]
        }

    def format_search_results(self, results: dict[str, Any]) -> str:
        if "error" in results:
            return f"Search error: {results['error']}"

        search_results = results.get("results") or []
        if not search_results:
            return "0 results"

        lines = [f"{len(search_results)} results"]
        for i, result in enumerate(search_results, 1):
            lines.append(f"{i}. {result['title']}")
            lines.append(result["url"])
            if result["content"]:
                lines.append(result["content"])
        return "\n".join(lines)
