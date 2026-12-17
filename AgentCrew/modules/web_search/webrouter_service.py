import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any

WEBROUTER_TIMEOUT = 20.0
WEBROUTER_MAX_CONTENT = 500


class WebRouterSearchService:
    """Web search and page fetch through WebRouter's keyless backends.

    Needs the optional ``webrouter`` extra. The router is built with
    ``use_environment=False``, so it never reads vendor API keys from the
    environment and only uses backends that work without a key. Crawling is
    not supported.
    """

    def __init__(self, timeout: float = WEBROUTER_TIMEOUT):
        try:
            import web_router
        except ImportError as e:
            raise ImportError(
                "WebRouter is not installed. Install it with: "
                "pip install 'agentcrew-ai[webrouter]'"
            ) from e
        self._module = web_router
        self._router = None
        self._lock = threading.Lock()
        # The tool handlers call search() and extract() from the event loop,
        # as they do for Tavily and Keenable. Running WebRouter's synchronous
        # client in a worker thread keeps it from warning on every call; the
        # handler still waits for the result, as with the other providers.
        self._executor = ThreadPoolExecutor(
            max_workers=4, thread_name_prefix="webrouter"
        )
        self.timeout = timeout

    def _get_router(self):
        if self._router is None:
            with self._lock:
                if self._router is None:
                    self._router = self._module.WebRouter(use_environment=False)
        return self._router

    def _run(self, call, *args, **kwargs):
        return self._executor.submit(call, *args, **kwargs).result()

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
        try:
            response = self._run(
                self._get_router().search,
                query,
                max_results=max_results,
                include_domains=include_domains or None,
                exclude_domains=exclude_domains or None,
                timeout=self.timeout,
                data_apis=False,
            )
        except Exception as e:
            print(f"❌ Search error: {e!s}")
            return {"error": str(e)}

        return {
            "results": [
                {
                    "title": item.title or "No title",
                    "url": item.url,
                    "content": item.description
                    or (item.content or "")[:WEBROUTER_MAX_CONTENT],
                }
                for item in response.results
                if item.url
            ]
        }

    def extract(self, url: str, include_images: bool = False) -> dict[str, Any]:
        """Fetch a page as text. Returns results in the same shape as Tavily."""
        try:
            response = self._run(
                self._get_router().extract,
                url,
                timeout=self.timeout,
                data_apis=False,
            )
        except Exception as e:
            print(f"❌ Extract error: {e!s}")
            return {"failed_results": [{"url": url, "error": str(e)}]}

        return {
            "results": [
                {"url": doc.url or url, "raw_content": doc.content, "images": []}
                for doc in response.documents
            ],
            "failed_results": [
                {"url": failure.url, "error": failure.error}
                for failure in response.failures
            ],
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
