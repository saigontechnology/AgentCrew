import sys
import threading
import types
import unittest
from typing import ClassVar
from unittest.mock import patch

from AgentCrew.modules.web_search.tool import (
    get_web_extract_tool_handler,
    get_web_search_tool_handler,
    register,
)
from AgentCrew.modules.web_search.webrouter_service import WebRouterSearchService


def result(url, title="", description="", content=""):
    return types.SimpleNamespace(
        url=url, title=title, description=description, content=content
    )


class FakeRouter:
    instances: ClassVar[list] = []

    def __init__(self, use_environment=True):
        self.use_environment = use_environment
        self.search_calls = []
        self.extract_calls = []
        self.search_response = types.SimpleNamespace(results=[])
        self.extract_response = types.SimpleNamespace(documents=[], failures=[])
        self.error = None
        FakeRouter.instances.append(self)

    def search(self, query, **kwargs):
        self.search_thread = threading.current_thread().name
        self.search_calls.append((query, kwargs))
        if self.error:
            raise self.error
        return self.search_response

    def extract(self, url, **kwargs):
        self.extract_calls.append((url, kwargs))
        if self.error:
            raise self.error
        return self.extract_response


class WebRouterSearchServiceTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        FakeRouter.instances = []
        fake_module = types.ModuleType("web_router")
        fake_module.WebRouter = FakeRouter
        patcher = patch.dict(sys.modules, {"web_router": fake_module})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_router_ignores_environment_keys_and_is_shared(self):
        service = WebRouterSearchService()
        service.search("first")
        service.search("second")

        self.assertEqual(len(FakeRouter.instances), 1)
        self.assertFalse(FakeRouter.instances[0].use_environment)

    def test_router_is_built_once_across_threads(self):
        service = WebRouterSearchService()
        threads = [
            threading.Thread(target=service.search, args=(f"q{i}",)) for i in range(8)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        self.assertEqual(len(FakeRouter.instances), 1)

    def test_search_maps_results_to_tavily_shape(self):
        service = WebRouterSearchService()
        router = service._get_router()
        router.search_response.results = [
            result("https://a.example", "A", description="short"),
            result("https://b.example", "", content="x" * 900),
            result("", "no url"),
        ]

        results = service.search(
            "python asyncio", include_domains=["python.org"], max_results=3
        )

        self.assertEqual(
            results["results"][0],
            {"title": "A", "url": "https://a.example", "content": "short"},
        )
        self.assertEqual(results["results"][1]["title"], "No title")
        self.assertEqual(len(results["results"][1]["content"]), 500)
        self.assertEqual(len(results["results"]), 2)
        query, kwargs = router.search_calls[0]
        self.assertEqual(query, "python asyncio")
        self.assertEqual(kwargs["max_results"], 3)
        self.assertEqual(kwargs["include_domains"], ["python.org"])
        self.assertFalse(kwargs["data_apis"])
        self.assertEqual(kwargs["timeout"], service.timeout)

    async def test_search_runs_off_the_event_loop_thread(self):
        service = WebRouterSearchService()
        handler = get_web_search_tool_handler(service)

        await handler(query="q", search_depth="basic", topic="general")

        self.assertTrue(service._get_router().search_thread.startswith("webrouter"))

    def test_search_error_is_returned(self):
        service = WebRouterSearchService()
        service._get_router().error = RuntimeError("every backend failed")

        results = service.search("anything")

        self.assertEqual(results, {"error": "every backend failed"})
        self.assertEqual(
            service.format_search_results(results),
            "Search error: every backend failed",
        )

    async def test_search_handler_formats_results(self):
        service = WebRouterSearchService()
        service._get_router().search_response.results = [
            result("https://a.example", "A", description="snippet")
        ]
        handler = get_web_search_tool_handler(service)

        output = await handler(query="q", search_depth="basic", topic="general")

        self.assertEqual(output, "1 results\n1. A\nhttps://a.example\nsnippet")

    async def test_extract_handler_returns_page_text(self):
        service = WebRouterSearchService()
        router = service._get_router()
        router.extract_response.documents = [
            types.SimpleNamespace(url="https://www.python.org/", content="# Python")
        ]
        handler = get_web_extract_tool_handler(service)

        output = await handler(url="https://www.python.org/")

        self.assertEqual(
            output, [{"type": "text", "text": "https://www.python.org/\n# Python"}]
        )
        self.assertFalse(router.extract_calls[0][1]["data_apis"])

    async def test_extract_failure_is_reported(self):
        service = WebRouterSearchService()
        service._get_router().extract_response.failures = [
            types.SimpleNamespace(url="https://x.example", error="HTTP 403")
        ]
        handler = get_web_extract_tool_handler(service)

        output = await handler(url="https://x.example")

        self.assertEqual(output, "Extract failed: HTTP 403")

    def test_register_skips_crawl(self):
        service = WebRouterSearchService()
        with patch(
            "AgentCrew.modules.tools.registration.register_tool"
        ) as register_tool:
            register(service)

        names = [c.args[0]()["function"]["name"] for c in register_tool.call_args_list]
        self.assertEqual(names, ["search_web", "fetch_webpage"])


class WebRouterMissingTest(unittest.TestCase):
    def test_missing_package_says_how_to_install(self):
        with (
            patch.dict(sys.modules, {"web_router": None}),
            self.assertRaises(ImportError) as ctx,
        ):
            WebRouterSearchService()

        self.assertIn("agentcrew-ai[webrouter]", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
