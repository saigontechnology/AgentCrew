import json
import os
import urllib.parse
import urllib.request
from typing import Any

from dotenv import load_dotenv

TINYFISH_SEARCH_URL = "https://api.search.tinyfish.ai"
TINYFISH_FETCH_URL = "https://api.fetch.tinyfish.ai"
TINYFISH_CLIENT_NAME = "AgentCrew"
# TinySearch answers one page of up to 10 results per request
TINYFISH_MAX_RESULTS = 10
TINYFISH_MAX_QUERY = 2000


class TinyfishSearchService:
    """Web search and page fetch through TinyFish's TinySearch and TinyFetch APIs.

    Search uses ``GET https://api.search.tinyfish.ai`` and page fetch uses
    ``POST https://api.fetch.tinyfish.ai``. Both need TINYFISH_API_KEY, sent as
    ``X-API-Key``. Crawling is not supported.
    """

    def __init__(self, timeout: float = 30):
        load_dotenv()
        self.api_key = (os.getenv("TINYFISH_API_KEY") or "").strip()
        if not self.api_key:
            raise ValueError("TINYFISH_API_KEY not found in environment variables")
        # http.client quotes a bad header value, key included, in its error
        if any(c.isspace() or not c.isprintable() for c in self.api_key):
            raise ValueError("TINYFISH_API_KEY contains spaces or control characters")
        self.timeout = timeout

    def _headers(self) -> dict[str, str]:
        return {
            "Accept": "application/json",
            "User-Agent": TINYFISH_CLIENT_NAME,
            "X-API-Key": self.api_key,
            "X-TF-Client-Name": TINYFISH_CLIENT_NAME,
        }

    def _open(self, request: urllib.request.Request) -> dict[str, Any]:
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
        params: dict[str, str] = {"query": query[:TINYFISH_MAX_QUERY]}
        if topic == "news":
            params["domain_type"] = "news"
        if include_domains:
            params["include_domains"] = ",".join(include_domains)
        if exclude_domains:
            params["exclude_domains"] = ",".join(exclude_domains)
        request = urllib.request.Request(
            TINYFISH_SEARCH_URL + "/?" + urllib.parse.urlencode(params),
            headers=self._headers(),
        )
        try:
            data = self._open(request)
        except Exception as e:
            print(f"❌ Search error: {e!s}")
            return {"error": str(e)}

        limit = max(1, min(int(max_results), TINYFISH_MAX_RESULTS))
        items = data.get("results") if isinstance(data, dict) else None
        return {
            "results": [
                {
                    "title": item.get("title") or "No title",
                    "url": item["url"],
                    "content": item.get("snippet") or "",
                }
                for item in (items or [])
                if isinstance(item, dict) and item.get("url")
            ][:limit]
        }

    def extract(self, url: str, include_images: bool = False) -> dict[str, Any]:
        """Fetch a page as Markdown. Returns results in the same shape as Tavily."""
        headers = self._headers()
        headers["Content-Type"] = "application/json"
        request = urllib.request.Request(
            TINYFISH_FETCH_URL,
            data=json.dumps({"urls": [url], "format": "markdown"}).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            data = self._open(request)
        except Exception as e:
            print(f"❌ Extract error: {e!s}")
            return {"failed_results": [{"url": url, "error": str(e)}]}

        pages = data.get("results") if isinstance(data, dict) else None
        page = next((p for p in pages or [] if isinstance(p, dict)), None)
        if page is None:
            # TinyFetch reports a page it could not read in errors[] with a 200
            errors = data.get("errors") if isinstance(data, dict) else None
            error = next((e for e in errors or [] if isinstance(e, dict)), {})
            return {
                "failed_results": [
                    {"url": url, "error": error.get("error") or "no content returned"}
                ]
            }
        return {
            "results": [
                {
                    "url": page.get("final_url") or page.get("url") or url,
                    "raw_content": page.get("text") or "",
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
