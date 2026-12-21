
import io
import json
import unittest
import urllib.error
from unittest.mock import patch

from AgentCrew.modules.web_search.firecrawl_service import FirecrawlSearchService
from AgentCrew.modules.web_search.tool import (
    get_web_extract_tool_handler,
    get_web_search_tool_handler,
    register,
)

SEARCH_RESPONSE = {
    "success": True,
    "data": {
        "web": [
            {
                "title": "asyncio docs",
                "url": "https://docs.python.org/3/library/asyncio.html",
                "description": "asyncio is a library to write concurrent code",
                "position": 1,
            }
        ]
    },
}

SCRAPE_RESPONSE = {
    "success": True,
    "data": {
        "markdown": "# Welcome to Python.org",
        "metadata": {"sourceURL": "https://www.python.org/"},
    },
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


class FirecrawlSearchServiceTest(unittest.IsolatedAsyncioTestCase):
    def make_service(self, api_key=None):
        env = {"FIRECRAWL_API_KEY": api_key} if api_key else {}
        with (
            patch("AgentCrew.modules.web_search.firecrawl_service.load_dotenv"),
            patch.dict("os.environ", env, clear=True),
        ):
            return FirecrawlSearchService()

    def test_search_without_key_sends_no_authorization(self):
        service = self.make_service()
        opener = fake_urlopen(SEARCH_RESPONSE)
        with patch("urllib.request.urlopen", opener):
            results = service.search(
                "python asyncio", max_results=3, include_domains=["docs.python.org"]
            )

        request = opener.request
        self.assertEqual(request.full_url, "https://api.firecrawl.dev/v2/search")
        self.assertEqual(request.get_method(), "POST")
        self.assertIsNone(request.get_header("Authorization"))
        self.assertEqual(
            json.loads(request.data),
            {
                "query": "python asyncio",
                "limit": 3,
                "includeDomains": ["docs.python.org"],
            },
        )
        self.assertEqual(
            results["results"][0],
            {
                "title": "asyncio docs",
                "url": "https://docs.python.org/3/library/asyncio.html",
                "content": "asyncio is a library to write concurrent code",
            },
        )

    def test_search_with_key_sends_bearer_token(self):
        service = self.make_service(api_key="test-key")
        opener = fake_urlopen(SEARCH_RESPONSE)
        with patch("urllib.request.urlopen", opener):
            service.search("python asyncio")

        self.assertEqual(opener.request.get_header("Authorization"), "Bearer test-key")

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

        self.assertIn("1 results", output)
        self.assertIn("https://docs.python.org/3/library/asyncio.html", output)

    async def test_extract_handler_uses_scrape_endpoint(self):
        service = self.make_service()
        handler = get_web_extract_tool_handler(service)
        opener = fake_urlopen(SCRAPE_RESPONSE)
        with patch("urllib.request.urlopen", opener):
            blocks = await handler(url="https://www.python.org/")

        self.assertEqual(opener.request.full_url, "https://api.firecrawl.dev/v2/scrape")
        self.assertEqual(
            json.loads(opener.request.data),
            {"url": "https://www.python.org/", "formats": ["markdown"]},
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
