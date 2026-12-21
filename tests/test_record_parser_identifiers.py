"""Identifier extraction must stay linear and recognize technical tokens."""

from __future__ import annotations

import time

from AgentCrew.modules.memory.record_parser import MAX_UNITS, _identifiers


def test_representative_technical_identifiers():
    text = (
        "See module.function, file_name.py and snake_case in src/modules/foo.py. "
        "Also /usr/bin/python, task_manager.py, __init__, and "
        "https://docs.example.invalid/orbit/recovery. HTTP OK."
    )
    found = set(_identifiers(text))
    assert {
        "module.function",
        "file_name.py",
        "snake_case",
        "src/modules/foo.py",
        "/usr/bin/python",
        "task_manager.py",
        "__init__",
        "https://docs.example.invalid/orbit/recovery",
        "HTTP",
        "OK",
    } <= found
    assert MAX_UNITS == 512


def test_repeated_underscore_digits_do_not_hang():
    text = "0_" * 20000
    started = time.perf_counter()
    found = _identifiers(text)
    elapsed = time.perf_counter() - started
    assert elapsed < 0.5
    assert found == (text,)
