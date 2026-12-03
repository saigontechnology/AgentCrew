import json
import os
import urllib.parse
import urllib.request
from typing import Any

from dotenv import load_dotenv

SPECSTREAM_BASE_URL = "https://api.specstream.ai"
SPECSTREAM_APP_TITLE = "AgentCrew"


class SpecStreamSearchService:
    """Web search through the SpecStream API.

    Needs SPECSTREAM_API_KEY. Each search result carries the best passages
    read from its page. Crawling is not supported.
    """

    def __init__(self, timeout: float = 30):
        load_dotenv()
        self.api_key = os.getenv("SPECSTREAM_API_KEY")
        if not self.api_key:
            raise ValueError("SPECSTREAM_API_KEY not found in environment variables")
        self.timeout = timeout

    def _request(
        self,
        path: str,
        params: dict[str, Any] | None = None,
        body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        headers = {
            "Accept": "application/json",
            "Authorization": f"Bearer {self.api_key}",
            "User-Agent": SPECSTREAM_APP_TITLE,
        }
        url = SPECSTREAM_BASE_URL + path
        if params:
            url += "?" + urllib.parse.urlencode(params)
        data = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"

        request = urllib.request.Request(url, data=data, headers=headers)
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
        # Replies are wrapped as {"data": {...}} or {"error": {...}}
        if payload.get("error"):
            raise RuntimeError(payload["error"].get("message") or "SpecStream error")
        return payload.get("data") or {}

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
        # Domain filters go into the query as site: operators
        if include_domains:
            query += " " + " OR ".join(f"site:{d}" for d in include_domains)
        if exclude_domains:
            query += "".join(f" -site:{d}" for d in exclude_domains)
        params: dict[str, Any] = {"q": query, "num": max_results, "passages": "true"}
        if search_depth != "advanced":
            # "basic" uses the fast tier; "advanced" uses the default tier
            params["speed"] = "fast"
        if topic == "news":
            params["news"] = "true"
        try:
            data = self._request("/v1/web-search", params)
        except Exception as e:
            print(f"❌ Search error: {e!s}")
            return {"error": str(e)}

        results = []
        for source in data.get("sources") or []:
            highlights = [h for h in source.get("highlights") or [] if h]
            results.append(
                {
                    "title": source.get("title") or "No title",
                    "url": source.get("url", ""),
                    "content": "\n".join(highlights) or source.get("snippet") or "",
                }
            )
        answer = data.get("answer") or {}
        return {"answer": answer.get("value") or "", "results": results}

    def extract(self, url: str, include_images: bool = False) -> dict[str, Any]:
        """Fetch a page as text. Returns results in the same shape as Tavily."""
        try:
            data = self._request("/v1/extract", body={"urls": [url]})
        except Exception as e:
            print(f"❌ Extract error: {e!s}")
            return {"failed_results": [{"url": url, "error": str(e)}]}

        pages = data.get("results") or []
        if not pages or pages[0].get("status") != "ok":
            status = pages[0].get("status") if pages else "no result"
            return {"failed_results": [{"url": url, "error": f"page {status}"}]}

        return {
            "results": [
                {
                    "url": pages[0].get("url") or url,
                    "raw_content": pages[0].get("text") or "",
                    "images": [],
                }
            ]
        }

    def format_search_results(self, results: dict[str, Any]) -> str:
        if "error" in results:
            return f"Search error: {results['error']}"

        lines = []
        if results.get("answer"):
            lines.append(f"summary: {results['answer']}")

        search_results = results.get("results") or []
        if not search_results:
            lines.append("0 results")
            return "\n".join(lines)

        lines.append(f"{len(search_results)} results")
        for i, result in enumerate(search_results, 1):
            lines.append(f"{i}. {result['title']}")
            lines.append(result["url"])
            if result["content"]:
                lines.append(result["content"])
        return "\n".join(lines)
