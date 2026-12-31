import json
import os
import re
import urllib.parse
import urllib.request
from typing import Any

from dotenv import load_dotenv

from AgentCrew.modules.web_search.firecrawl_service import FirecrawlSearchService

SEARCHAPI_URL = "https://www.searchapi.io/api/v1/search"
NO_RESULTS_ERROR = "Google didn't return any results."
GOOGLE_REDIRECT_PREFIX = "https://www.google.com/goto?"


def _site(domain: str) -> str:
    """Reduce a domain or URL to the part Google's ``site:`` operator expects."""
    return re.sub(r"^(https?://)?(www\.)?", "", domain.strip().lower()).rstrip("/")


def _on_site(host: str, sites: list[str]) -> bool:
    """Tell whether ``host`` is one of ``sites`` or a subdomain of one."""
    names = [site.split("/")[0] for site in sites]
    return any(host == name or host.endswith(f".{name}") for name in names)


class SearchApiSearchService:
    """Google web search through SearchApi (https://www.searchapi.io/docs/google).

    Needs SEARCHAPI_API_KEY. SearchApi is only used for search: page fetch goes
    through Firecrawl, which works without a key. Crawling is not supported.
    """

    def __init__(self, timeout: float = 30):
        load_dotenv()
        self.api_key = (os.getenv("SEARCHAPI_API_KEY") or "").strip()
        if not self.api_key:
            raise ValueError("SEARCHAPI_API_KEY not found in environment variables")
        if not re.fullmatch(r"[!-~]+", self.api_key):
            raise ValueError(
                "SEARCHAPI_API_KEY contains characters that are not valid in a key"
            )
        self.timeout = timeout
        self._pages = FirecrawlSearchService(timeout=timeout)

    def _request(self, query: str) -> list[dict[str, Any]]:
        request = urllib.request.Request(
            SEARCHAPI_URL
            + "?"
            + urllib.parse.urlencode({"engine": "google", "q": query}),
            headers={
                "Accept": "application/json",
                "Authorization": f"Bearer {self.api_key}",
                "User-Agent": "AgentCrew",
            },
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            data = json.loads(response.read().decode("utf-8"))

        # An unfinished or failed search can also come back as HTTP 200.
        if (data.get("search_metadata") or {}).get("status") != "Success":
            raise RuntimeError("SearchApi did not finish the search")
        error = data.get("error")
        if error == NO_RESULTS_ERROR:
            return []
        if error:
            raise RuntimeError("SearchApi reported an error for this search")
        items = data.get("organic_results") or []
        rows = [item for item in items if item.get("link")]
        if items and not rows:
            raise RuntimeError("SearchApi returned results without links")
        return rows

    def search(
        self,
        query: str,
        search_depth: str = "basic",
        topic: str = "general",
        include_domains: list[str] | None = None,
        exclude_domains: list[str] | None = None,
        max_results: int = 5,
    ) -> dict[str, Any]:
        """Search Google. Returns results in the same shape as Tavily.

        One result page is requested, so at most 10 results come back.
        """
        included = [_site(domain) for domain in include_domains or [] if _site(domain)]
        excluded = [_site(domain) for domain in exclude_domains or [] if _site(domain)]
        if included:
            query += " (" + " OR ".join(f"site:{site}" for site in included) + ")"
        query += "".join(f" -site:{site}" for site in excluded)
        try:
            items = self._request(query)
        except Exception as e:
            print(f"❌ Search error: {e!s}")
            return {"error": str(e)}

        results = []
        for item in items[: max(1, int(max_results))]:
            title = item.get("title") or "No title"
            if item["link"].startswith(GOOGLE_REDIRECT_PREFIX):
                # The link hides the site, so check the filters and name it here
                host = _site(item.get("domain") or "")
                if included and not _on_site(host, included):
                    continue
                if excluded and (not host or _on_site(host, excluded)):
                    continue
                site = host or item.get("source")
                if site:
                    title = f"{title} ({site})"
            results.append(
                {
                    "title": title,
                    "url": item["link"],
                    "content": item.get("snippet") or "",
                }
            )
        return {"results": results}

    def extract(self, url: str, include_images: bool = False) -> dict[str, Any]:
        """Fetch a page through Firecrawl."""
        if url.startswith(GOOGLE_REDIRECT_PREFIX):
            # Google answers these with a verification page, not the article
            error = (
                "This link is a Google redirect and cannot be read. "
                "Search for the page title to find a direct link."
            )
            return {"failed_results": [{"url": url, "error": error}]}
        return self._pages.extract(url, include_images=include_images)

    def format_search_results(self, results: dict[str, Any]) -> str:
        return self._pages.format_search_results(results)
