import io
import json
import unittest
import urllib.error
import urllib.parse
from unittest.mock import patch

from AgentCrew.modules.web_search.tinyfish_service import TinyfishSearchService
from AgentCrew.modules.web_search.tool import (
    get_web_extract_tool_handler,
    get_web_search_tool_handler,
    register,
)

# Shape of a real TinySearch answer, trimmed
SEARCH_RESPONSE = {
    "query": "python asyncio",
    "results": [
        {
            "position": 1,
            "site_name": "docs.python.org",
            "title": "asyncio — Asynchronous I/O",
            "snippet": "asyncio is a library to write concurrent code",
            "url": "https://docs.python.org/3/library/asyncio.html",
            "date": "Jul 17, 2026",
        },
        {
            "position": 2,
            "site_name": "realpython.com",
            "title": "",
            "snippet": "",
            "url": "https://realpython.com/async-io-python/",
        },
        {"position": 3, "title": "No URL", "snippet": "dropped"},
    ],
}

FETCH_RESPONSE = {
    "results": [
        {
            "url": "https://python.org/",
            "final_url": "https://www.python.org/",
            "title": "Welcome to Python.org",
            "language": "en",
            "format": "markdown",
            "text": "# Welcome to Python.org",
        }
    ],
    "errors": [],
}

FETCH_FAILED = {
    "results": [],
    "errors": [
        {"url": "https://example.com/gone", "error": "page_not_found", "status": 404}
    ],
    "request_id": "8f14e45f-ceea-467a-9575-e7d5f3a1b2c4",
}


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def fake_urlopen(payload):
    def _urlopen(request, timeout=None):
        _urlopen.request = request
        return FakeResponse(json.dumps(payload).encode("utf-8"))

    return _urlopen


def query_of(request):
    return dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(request.full_url).query))


class TinyfishSearchServiceTest(unittest.IsolatedAsyncioTestCase):
    def make_service(self, api_key="tf-test-key"):
        env = {"TINYFISH_API_KEY": api_key} if api_key else {}
        with (
            patch("AgentCrew.modules.web_search.tinyfish_service.load_dotenv"),
            patch.dict("os.environ", env, clear=True),
        ):
            return TinyfishSearchService()

    def test_needs_a_key(self):
        with self.assertRaisesRegex(ValueError, "TINYFISH_API_KEY"):
            self.make_service(api_key="")
        with self.assertRaisesRegex(ValueError, "TINYFISH_API_KEY"):
            self.make_service(api_key="   ")

    def test_search_sends_key_and_client_name(self):
        service = self.make_service()
        opener = fake_urlopen(SEARCH_RESPONSE)
        with patch("urllib.request.urlopen", opener):
            results = service.search("python asyncio", max_results=5)

        request = opener.request
        self.assertTrue(request.full_url.startswith("https://api.search.tinyfish.ai/?"))
        self.assertEqual(request.get_method(), "GET")
        self.assertEqual(request.get_header("X-api-key"), "tf-test-key")
        self.assertEqual(request.get_header("X-tf-client-name"), "AgentCrew")
        self.assertEqual(query_of(request), {"query": "python asyncio"})
        self.assertEqual(
            results["results"],
            [
                {
                    "title": "asyncio — Asynchronous I/O",
                    "url": "https://docs.python.org/3/library/asyncio.html",
                    "content": "asyncio is a library to write concurrent code",
                },
                {
                    "title": "No title",
                    "url": "https://realpython.com/async-io-python/",
                    "content": "",
                },
            ],
        )

    def test_search_maps_domains_news_and_long_queries(self):
        service = self.make_service()
        opener = fake_urlopen(SEARCH_RESPONSE)
        with patch("urllib.request.urlopen", opener):
            service.search(
                "q" * 2500,
                topic="news",
                include_domains=["python.org", "realpython.com"],
                exclude_domains=["pinterest.com"],
            )

        params = query_of(opener.request)
        self.assertEqual(len(params["query"]), 2000)
        self.assertEqual(params["domain_type"], "news")
        self.assertEqual(params["include_domains"], "python.org,realpython.com")
        self.assertEqual(params["exclude_domains"], "pinterest.com")

    def test_search_keeps_max_results(self):
        service = self.make_service()
        with patch("urllib.request.urlopen", fake_urlopen(SEARCH_RESPONSE)):
            results = service.search("python asyncio", max_results=1)

        self.assertEqual(len(results["results"]), 1)

    def test_search_error_is_returned(self):
        service = self.make_service()
        with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("boom")):
            results = service.search("python")

        self.assertIn("error", results)
        self.assertTrue(
            service.format_search_results(results).startswith("Search error")
        )

    def test_a_key_with_inner_whitespace_is_refused_without_echoing_it(self):
        for bad in ("tf-SECRET\nabc", "tf-SECRET abc", "tf-SECRET\x00abc"):
            with self.assertRaises(ValueError) as caught:
                self.make_service(api_key=bad)
            self.assertNotIn("SECRET", str(caught.exception))

    async def test_errors_never_carry_the_key(self):
        service = self.make_service()
        error = urllib.error.URLError("boom")
        with patch("urllib.request.urlopen", side_effect=error):
            search = await get_web_search_tool_handler(service)(query="python")
            fetch = await get_web_extract_tool_handler(service)(
                url="https://python.org/"
            )

        self.assertNotIn("tf-test-key", search)
        self.assertNotIn("tf-test-key", fetch)

    async def test_search_handler_formats_results(self):
        service = self.make_service()
        handler = get_web_search_tool_handler(service)
        with patch("urllib.request.urlopen", fake_urlopen(SEARCH_RESPONSE)):
            output = await handler(
                query="python asyncio", search_depth="basic", topic="general"
            )

        self.assertIn("2 results", output)
        self.assertIn("https://docs.python.org/3/library/asyncio.html", output)

    async def test_extract_handler_uses_tinyfetch(self):
        service = self.make_service()
        handler = get_web_extract_tool_handler(service)
        opener = fake_urlopen(FETCH_RESPONSE)
        with patch("urllib.request.urlopen", opener):
            blocks = await handler(url="https://python.org/", include_images=True)

        request = opener.request
        self.assertEqual(request.full_url, "https://api.fetch.tinyfish.ai")
        self.assertEqual(request.get_method(), "POST")
        self.assertEqual(request.get_header("X-api-key"), "tf-test-key")
        self.assertEqual(request.get_header("X-tf-client-name"), "AgentCrew")
        self.assertEqual(
            json.loads(request.data),
            {"urls": ["https://python.org/"], "format": "markdown"},
        )
        self.assertEqual(
            blocks,
            [
                {
                    "type": "text",
                    "text": "https://www.python.org/\n# Welcome to Python.org",
                }
            ],
        )

    async def test_extract_reports_a_page_tinyfetch_could_not_read(self):
        service = self.make_service()
        handler = get_web_extract_tool_handler(service)
        with patch("urllib.request.urlopen", fake_urlopen(FETCH_FAILED)):
            output = await handler(url="https://example.com/gone")

        self.assertEqual(output, "Extract failed: page_not_found")

    async def test_extract_error_is_reported(self):
        service = self.make_service()
        handler = get_web_extract_tool_handler(service)
        with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("boom")):
            output = await handler(url="https://www.python.org/")

        self.assertTrue(output.startswith("Extract failed"))

    def test_register_skips_crawl(self):
        service = self.make_service()
        with patch(
            "AgentCrew.modules.tools.registration.register_tool"
        ) as register_tool:
            register(service)

        names = [c.args[0]()["function"]["name"] for c in register_tool.call_args_list]
        self.assertEqual(names, ["search_web", "fetch_webpage"])


class TinyfishProviderSelectionTest(unittest.TestCase):
    def _resolve(self, env: dict[str, str]) -> str:
        from AgentCrew.setup import resolve_web_search_provider

        with patch.dict("os.environ", env, clear=True):
            return resolve_web_search_provider()

    def test_explicit_tinyfish(self):
        self.assertEqual(self._resolve({"WEB_SEARCH_PROVIDER": "TinyFish"}), "tinyfish")

    def test_switches_to_tinyfish_when_only_tinyfish_key_provided(self):
        self.assertEqual(self._resolve({"TINYFISH_API_KEY": "tf-key"}), "tinyfish")

    def test_tinyfish_comes_after_the_other_keys(self):
        self.assertEqual(
            self._resolve({"KEENABLE_API_KEY": "kn-key", "TINYFISH_API_KEY": "tf-key"}),
            "keenable",
        )
        self.assertEqual(self._resolve({"TINYFISH_API_KEY": "  "}), "firecrawl")


if __name__ == "__main__":
    unittest.main()
