"""Offline checks of the SearchApi web search service."""

from __future__ import annotations

import asyncio
import io
import json
import sys
import urllib.error
import urllib.parse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# The Tavily SDK imports urllib3, which binds a socket to look for IPv6
with patch.dict(sys.modules, {"tavily": SimpleNamespace(TavilyClient=None)}):
    from AgentCrew.modules.web_search import searchapi_service
    from AgentCrew.modules.web_search.tool import (
        get_web_extract_tool_handler,
        get_web_search_tool_handler,
    )

KEY = "fictional-offline-key"
REDIRECT = "https://www.google.com/goto?url=abc"
OK = {"search_metadata": {"status": "Success"}}


@pytest.fixture
def api(monkeypatch):
    """Answers every request with ``api.answer`` and records it."""

    class Api:
        def __init__(self):
            self.answer = None
            self.requests = []

        def urlopen(self, request, timeout=None):
            self.requests.append(request)
            if isinstance(self.answer, Exception):
                raise self.answer
            return io.BytesIO(json.dumps(self.answer).encode())

        def query(self):
            url = urllib.parse.urlsplit(self.requests[-1].full_url)
            return dict(urllib.parse.parse_qsl(url.query))

    api = Api()
    monkeypatch.setattr(searchapi_service, "load_dotenv", lambda: None)
    monkeypatch.setattr(
        "AgentCrew.modules.web_search.firecrawl_service.load_dotenv", lambda: None
    )
    monkeypatch.setattr("urllib.request.urlopen", api.urlopen)
    monkeypatch.delenv("FIRECRAWL_API_KEY", raising=False)
    monkeypatch.setenv("SEARCHAPI_API_KEY", f" {KEY}\n")
    return api


def test_search_request_and_results(api):
    api.answer = OK | {
        "organic_results": [
            {"title": "No link"},
            {"title": "Docs", "link": "https://docs.python.org/3/", "snippet": "text"},
            {"title": "Post", "link": REDIRECT, "domain": "www.example.com"},
            {"title": "Story", "link": REDIRECT, "source": "Medium"},
            {"title": "Over the limit", "link": "https://example.com/4"},
        ]
    }
    results = searchapi_service.SearchApiSearchService().search(
        "python & asyncio", max_results=3
    )
    assert results["results"] == [
        {"title": "Docs", "url": "https://docs.python.org/3/", "content": "text"},
        {"title": "Post (example.com)", "url": REDIRECT, "content": ""},
        {"title": "Story (Medium)", "url": REDIRECT, "content": ""},
    ]
    request = api.requests[0]
    assert request.full_url.startswith("https://www.searchapi.io/api/v1/search?")
    assert request.get_header("Authorization") == f"Bearer {KEY}"
    assert api.query() == {"engine": "google", "q": "python & asyncio"}


def test_domain_filters(api):
    api.answer = OK | {
        "organic_results": [
            {"title": "Sub", "link": REDIRECT, "domain": "docs.python.org"},
            {"title": "Lookalike", "link": REDIRECT, "domain": "notpython.org"},
            {"title": "Unknown", "link": REDIRECT},
            {"title": "Path", "link": REDIRECT, "domain": "pypi.org"},
            {"title": "Direct", "link": "https://python.org/a"},
        ]
    }
    service = searchapi_service.SearchApiSearchService()

    found = service.search(
        "q", include_domains=["https://www.python.org/", "pypi.org/project"]
    )
    assert api.query()["q"] == "q (site:python.org OR site:pypi.org/project)"
    assert [r["title"] for r in found["results"]] == [
        "Sub (docs.python.org)",
        "Path (pypi.org)",
        "Direct",
    ]

    found = service.search("q", exclude_domains=["python.org", " "])
    assert api.query()["q"] == "q -site:python.org"
    assert [r["title"] for r in found["results"]] == [
        "Lookalike (notpython.org)",
        "Path (pypi.org)",
        "Direct",
    ]


@pytest.mark.parametrize(
    "extra",
    [{}, {"organic_results": []}, {"error": searchapi_service.NO_RESULTS_ERROR}],
)
def test_empty_search(api, extra):
    api.answer = OK | extra
    handler = get_web_search_tool_handler(searchapi_service.SearchApiSearchService())
    assert asyncio.run(handler(query="q")) == "0 results"


@pytest.mark.parametrize(
    "answer,reason",
    [
        (urllib.error.HTTPError("u", 401, "Unauthorized", None, None), "401"),
        (urllib.error.URLError("offline"), "offline"),
        ({"organic_results": []}, "did not finish"),
        (
            {
                "search_metadata": {"status": "Error"},
                "error": searchapi_service.NO_RESULTS_ERROR,
            },
            "did not finish",
        ),
        (OK | {"error": f"other {KEY}"}, "reported an error"),
        (OK | {"organic_results": [{"title": "No link"}]}, "without links"),
    ],
)
def test_failure_is_not_an_empty_search(api, capsys, answer, reason):
    api.answer = answer
    handler = get_web_search_tool_handler(searchapi_service.SearchApiSearchService())
    text = asyncio.run(handler(query="q"))
    assert text.startswith("Search error:") and reason in text
    assert KEY not in text + capsys.readouterr().out


@pytest.mark.parametrize("key", ["", " ", "bad key", "bad\u2013key"])
def test_key_is_required_and_checked(api, monkeypatch, key):
    monkeypatch.setenv("SEARCHAPI_API_KEY", key)
    with pytest.raises(ValueError, match="SEARCHAPI_API_KEY") as error:
        searchapi_service.SearchApiSearchService()
    assert "bad" not in str(error.value)


def test_page_fetch_uses_firecrawl_without_the_searchapi_key(api):
    api.answer = {"data": {"markdown": "# Page"}}
    service = searchapi_service.SearchApiSearchService()
    page = service.extract("https://example.com")
    assert page["results"][0]["raw_content"] == "# Page"
    request = api.requests[0]
    assert request.full_url == "https://api.firecrawl.dev/v2/scrape"
    assert KEY not in str(request.header_items())
    assert not hasattr(service, "crawl")


def test_page_fetch_reports_a_redirect_link_without_a_request(api):
    handler = get_web_extract_tool_handler(searchapi_service.SearchApiSearchService())
    text = asyncio.run(handler(url=REDIRECT))
    assert text.startswith("Extract failed: This link is a Google redirect")
    assert not api.requests
