import io
import json
import unittest
import urllib.error
import urllib.parse
from unittest.mock import patch

from AgentCrew.modules.web_search.specstream_service import SpecStreamSearchService
from AgentCrew.modules.web_search.tool import (
    get_web_extract_tool_handler,
    get_web_search_tool_handler,
    register,
)

SEARCH_RESPONSE = {
    "data": {
        "answer": {
            "value": "asyncio is the standard library for async I/O.",
            "page": "https://docs.python.org/3/library/asyncio.html",
        },
        "sources": [
            {
                "url": "https://docs.python.org/3/library/asyncio.html",
                "title": "asyncio docs",
                "snippet": "asyncio is a library to write concurrent code",
                "highlights": [
                    "asyncio is a library to write concurrent code.",
                    "It uses the async/await syntax.",
                ],
            },
            {
                "url": "https://realpython.com/async-io-python/",
                "title": "",
                "snippet": "A walkthrough of async IO in Python",
            },
        ],
        "passages": [],
    }
}

EXTRACT_RESPONSE = {
    "data": {
        "results": [
            {
                "url": "https://www.python.org/",
                "status": "ok",
                "title": "Welcome to Python.org",
                "text": "# Welcome to Python.org",
                "text_truncated": False,
            }
        ]
    }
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


def query_params(request):
    parsed = urllib.parse.urlsplit(request.full_url)
    return parsed, dict(urllib.parse.parse_qsl(parsed.query))


class SpecStreamSearchServiceTest(unittest.IsolatedAsyncioTestCase):
    def make_service(self, api_key="test-key"):
        env = {"SPECSTREAM_API_KEY": api_key} if api_key else {}
        with (
            patch("AgentCrew.modules.web_search.specstream_service.load_dotenv"),
            patch.dict("os.environ", env, clear=True),
        ):
            return SpecStreamSearchService()

    def test_missing_key_raises(self):
        with self.assertRaises(ValueError):
            self.make_service(api_key=None)

    def test_search_basic_uses_fast_tier(self):
        service = self.make_service()
        opener = fake_urlopen(SEARCH_RESPONSE)
        with patch("urllib.request.urlopen", opener):
            results = service.search("python asyncio", max_results=3)

        request = opener.request
        parsed, params = query_params(request)
        self.assertEqual(
            f"{parsed.scheme}://{parsed.netloc}{parsed.path}",
            "https://api.specstream.ai/v1/web-search",
        )
        self.assertEqual(
            params,
            {"q": "python asyncio", "num": "3", "passages": "true", "speed": "fast"},
        )
        self.assertEqual(request.get_header("Authorization"), "Bearer test-key")
        self.assertEqual(request.get_header("User-agent"), "AgentCrew")
        self.assertEqual(
            results["answer"], "asyncio is the standard library for async I/O."
        )
        self.assertEqual(
            results["results"],
            [
                {
                    "title": "asyncio docs",
                    "url": "https://docs.python.org/3/library/asyncio.html",
                    "content": "asyncio is a library to write concurrent code.\n"
                    "It uses the async/await syntax.",
                },
                {
                    "title": "No title",
                    "url": "https://realpython.com/async-io-python/",
                    "content": "A walkthrough of async IO in Python",
                },
            ],
        )

    def test_search_advanced_news_uses_default_tier(self):
        service = self.make_service()
        opener = fake_urlopen({"data": {"sources": [], "answer": None}})
        with patch("urllib.request.urlopen", opener):
            results = service.search("election", search_depth="advanced", topic="news")

        _, params = query_params(opener.request)
        self.assertNotIn("speed", params)
        self.assertEqual(params["news"], "true")
        self.assertEqual(service.format_search_results(results), "0 results")

    def test_search_maps_domains_to_site_operators(self):
        service = self.make_service()
        opener = fake_urlopen({"data": {"sources": []}})
        with patch("urllib.request.urlopen", opener):
            service.search(
                "asyncio",
                include_domains=["python.org", "realpython.com"],
                exclude_domains=["pinterest.com"],
            )

        _, params = query_params(opener.request)
        self.assertEqual(
            params["q"],
            "asyncio site:python.org OR site:realpython.com -site:pinterest.com",
        )

    def test_search_error_envelope_is_returned(self):
        service = self.make_service()
        payload = {"error": {"code": "invalid_query", "message": "q is required"}}
        with patch("urllib.request.urlopen", fake_urlopen(payload)):
            results = service.search("python")

        self.assertEqual(results, {"error": "q is required"})

    def test_search_error_is_returned(self):
        service = self.make_service()
        error = urllib.error.URLError("boom")
        with patch("urllib.request.urlopen", side_effect=error):
            results = service.search("python")

        self.assertIn("error", results)
        self.assertTrue(
            service.format_search_results(results).startswith("Search error")
        )

    async def test_search_handler_formats_results(self):
        service = self.make_service()
        handler = get_web_search_tool_handler(service)
        with patch("urllib.request.urlopen", fake_urlopen(SEARCH_RESPONSE)):
            output = await handler(
                query="python asyncio", search_depth="basic", topic="general"
            )

        lines = output.splitlines()
        self.assertEqual(
            lines[0], "summary: asyncio is the standard library for async I/O."
        )
        self.assertEqual(lines[1], "2 results")
        self.assertIn("https://docs.python.org/3/library/asyncio.html", output)

    async def test_extract_handler_uses_extract_endpoint(self):
        service = self.make_service()
        handler = get_web_extract_tool_handler(service)
        opener = fake_urlopen(EXTRACT_RESPONSE)
        with patch("urllib.request.urlopen", opener):
            blocks = await handler(url="https://www.python.org/")

        request = opener.request
        self.assertEqual(request.full_url, "https://api.specstream.ai/v1/extract")
        self.assertEqual(request.get_method(), "POST")
        self.assertEqual(
            json.loads(request.data), {"urls": ["https://www.python.org/"]}
        )
        self.assertEqual(request.get_header("Authorization"), "Bearer test-key")
        self.assertEqual(
            blocks,
            [
                {
                    "type": "text",
                    "text": "https://www.python.org/\n# Welcome to Python.org",
                }
            ],
        )

    async def test_extract_blocked_page_is_reported(self):
        service = self.make_service()
        handler = get_web_extract_tool_handler(service)
        payload = {
            "data": {
                "results": [{"url": "https://www.python.org/", "status": "blocked"}]
            }
        }
        with patch("urllib.request.urlopen", fake_urlopen(payload)):
            output = await handler(url="https://www.python.org/")

        self.assertEqual(output, "Extract failed: page blocked")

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


if __name__ == "__main__":
    unittest.main()
