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


class WebSearchProviderSelectionTest(unittest.TestCase):
    def _resolve(self, env: dict[str, str]) -> str:
        from AgentCrew.setup import resolve_web_search_provider

        with patch.dict("os.environ", env, clear=True):
            return resolve_web_search_provider()

    def test_defaults_to_firecrawl_when_no_keys_provided(self):
        self.assertEqual(self._resolve({}), "firecrawl")

    def test_switches_to_tavily_when_only_tavily_key_provided(self):
        self.assertEqual(self._resolve({"TAVILY_API_KEY": "tvly-key"}), "tavily")

    def test_switches_to_keenable_when_only_keenable_key_provided(self):
        self.assertEqual(self._resolve({"KEENABLE_API_KEY": "kn-key"}), "keenable")

    def test_uses_firecrawl_when_only_firecrawl_key_provided(self):
        self.assertEqual(self._resolve({"FIRECRAWL_API_KEY": "fc-key"}), "firecrawl")

    def test_key_priority_order_tavily_then_firecrawl_then_keenable(self):
        self.assertEqual(
            self._resolve(
                {
                    "TAVILY_API_KEY": "tvly-key",
                    "FIRECRAWL_API_KEY": "fc-key",
                    "KEENABLE_API_KEY": "kn-key",
                }
            ),
            "tavily",
        )
        self.assertEqual(
            self._resolve(
                {
                    "TAVILY_API_KEY": "tvly-key",
                    "FIRECRAWL_API_KEY": "fc-key",
                }
            ),
            "tavily",
        )
        self.assertEqual(
            self._resolve(
                {
                    "TAVILY_API_KEY": "tvly-key",
                    "KEENABLE_API_KEY": "kn-key",
                }
            ),
            "tavily",
        )
        self.assertEqual(
            self._resolve(
                {
                    "FIRECRAWL_API_KEY": "fc-key",
                    "KEENABLE_API_KEY": "kn-key",
                }
            ),
            "firecrawl",
        )

    def test_whitespace_keys_are_ignored(self):
        self.assertEqual(
            self._resolve({"TAVILY_API_KEY": "   ", "KEENABLE_API_KEY": "kn-key"}),
            "keenable",
        )
        self.assertEqual(
            self._resolve(
                {
                    "TAVILY_API_KEY": " ",
                    "FIRECRAWL_API_KEY": "",
                    "KEENABLE_API_KEY": "\t",
                }
            ),
            "firecrawl",
        )

    def test_explicit_provider_overrides_keys(self):
        all_keys = {
            "TAVILY_API_KEY": "tvly-key",
            "FIRECRAWL_API_KEY": "fc-key",
            "KEENABLE_API_KEY": "kn-key",
        }
        self.assertEqual(
            self._resolve({**all_keys, "WEB_SEARCH_PROVIDER": "firecrawl"}),
            "firecrawl",
        )
        self.assertEqual(
            self._resolve({**all_keys, "WEB_SEARCH_PROVIDER": "keenable"}),
            "keenable",
        )
        self.assertEqual(
            self._resolve({"WEB_SEARCH_PROVIDER": "TAVILY"}),
            "tavily",
        )

    def test_setup_services_instantiates_expected_provider(self):
        import sys
        from types import SimpleNamespace

        from AgentCrew.modules.agents import AgentManager
        from AgentCrew.modules.config import ConfigManagement
        from AgentCrew.modules.config.global_config import GlobalConfig
        from AgentCrew.modules.llm.model_registry import ModelRegistry
        from AgentCrew.modules.llm.model_selection import RuntimeModelInput
        from AgentCrew.modules.llm.service_manager import ServiceManager
        from AgentCrew.setup import ApplicationSetup

        class FakeTavily:
            pass

        class FakeFirecrawl:
            pass

        class FakeKeenable:
            pass

        class _Broken:
            def __init__(self, *args, **kwargs):
                raise RuntimeError("unused in test")

        fake_web_search = SimpleNamespace(
            TavilySearchService=FakeTavily,
            FirecrawlSearchService=FakeFirecrawl,
            KeenableSearchService=FakeKeenable,
        )
        fake_modules = {
            "AgentCrew.modules.clipboard": SimpleNamespace(
                ClipboardService=lambda: SimpleNamespace()
            ),
            "AgentCrew.modules.web_search": fake_web_search,
            "AgentCrew.modules.code_analysis": SimpleNamespace(
                CodeAnalysisService=_Broken
            ),
            "AgentCrew.modules.browser_automation": SimpleNamespace(
                BrowserAutomationService=_Broken
            ),
            "AgentCrew.modules.file_editing": SimpleNamespace(
                FileEditingService=_Broken
            ),
            "AgentCrew.modules.command_execution": SimpleNamespace(
                CommandExecutionService=SimpleNamespace(
                    get_instance=staticmethod(
                        lambda: (_ for _ in ()).throw(RuntimeError())
                    )
                )
            ),
            "AgentCrew.modules.skills": SimpleNamespace(SkillsService=_Broken),
            "AgentCrew.modules.image_generation": SimpleNamespace(
                ImageGenerationService=_Broken
            ),
        }

        fake_llm = SimpleNamespace(
            provider_name="openai",
            model="gpt-5",
            reasoning_effort=None,
            set_think=lambda *a, **k: None,
        )
        fake_manager = SimpleNamespace(
            get_service_for_selection=lambda *a, **k: fake_llm,
            initialize_auxiliary_service=lambda *a, **k: None,
            close_service=lambda *a, **k: None,
        )
        fake_registry = SimpleNamespace(
            get_model=lambda *a, **k: None,
            get_provider_models=lambda *a, **k: [],
            get_default_model_for_provider=lambda *a, **k: "gpt-5",
        )
        runtime = RuntimeModelInput(
            provider="openai",
            explicit_provider=True,
            explicit_model_id="gpt-5",
            detected_model_id=None,
        )

        cases = [
            ({}, FakeFirecrawl),
            ({"TAVILY_API_KEY": "tvly-key"}, FakeTavily),
            ({"KEENABLE_API_KEY": "kn-key"}, FakeKeenable),
            ({"FIRECRAWL_API_KEY": "fc-key", "KEENABLE_API_KEY": "kn-key"}, FakeFirecrawl),
            (
                {
                    "TAVILY_API_KEY": "tvly-key",
                    "FIRECRAWL_API_KEY": "fc-key",
                    "KEENABLE_API_KEY": "kn-key",
                },
                FakeTavily,
            ),
            (
                {"TAVILY_API_KEY": "tvly-key", "WEB_SEARCH_PROVIDER": "keenable"},
                FakeKeenable,
            ),
        ]

        for env, expected_cls in cases:
            with (
                self.subTest(env=env),
                patch.dict("os.environ", env, clear=True),
                patch.dict(sys.modules, fake_modules),
                patch.object(ModelRegistry, "get_instance", return_value=fake_registry),
                patch.object(ServiceManager, "get_instance", return_value=fake_manager),
                patch.object(GlobalConfig, "get_last_used_model", return_value=None),
                patch.object(GlobalConfig, "get_last_used_provider", return_value=None),
                patch.object(GlobalConfig, "set_last_used_model", return_value=None),
            ):
                AgentManager._instance = None
                setup = ApplicationSetup(
                    ConfigManagement(), trusted_project_plugins=False
                )
                services = setup.setup_services(runtime, need_memory=False)
                self.assertIsInstance(services["web_search"], expected_cls)
                AgentManager._instance = None


if __name__ == "__main__":
    unittest.main()
