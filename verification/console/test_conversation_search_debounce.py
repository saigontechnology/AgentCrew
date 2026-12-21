"""Verify conversation search debounce with synthetic histories and keyboard input.

Run from the repository root:
uv run --no-sync python -B verification/console/test_conversation_search_debounce.py
"""

import asyncio
import sys
import unittest
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from prompt_toolkit import PromptSession
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.keys import Keys
from prompt_toolkit.output import DummyOutput
from rich.console import Console


def load_browser_types():
    """Import browser classes without starting the application or services."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from AgentCrew.modules.console.conversation_browser import (
        ConversationBrowserInputHandler,
        ConversationBrowserUI,
    )

    return ConversationBrowserUI, ConversationBrowserInputHandler


def make_ui(ui_type):
    """Create an isolated browser backed only by synthetic conversation data."""
    history = Mock(return_value=[{"role": "user", "content": "agent body"}])
    ui = ui_type(Console(file=StringIO(), height=30), history)
    ui.set_conversations(
        [
            {"id": "other", "title": "Other"},
            {"id": "agent", "title": "Agent"},
        ]
    )
    return ui, history


class ConversationSearchDebounceVerification(unittest.IsolatedAsyncioTestCase):
    """Exercise real asyncio timers without reading persisted conversations."""

    @classmethod
    def setUpClass(cls):
        cls.ui_type, cls.handler_type = load_browser_types()

    def setUp(self):
        self.ui, self.history = make_ui(self.ui_type)
        self.ui.start_search_mode()
        self.search = self.enterContext(
            patch.object(
                self.ui._search_index, "filter", wraps=self.ui._search_index.filter
            )
        )
        self.render = self.enterContext(patch.object(self.ui, "render"))
        self.addCleanup(self.ui.stop_live)

    def queries(self):
        return [call.args[1] for call in self.search.call_args_list]

    async def test_rapid_edits_search_once_with_final_query(self):
        for char in "agent":
            self.ui.append_search_char(char)
            await asyncio.sleep(0.04)
        self.assertEqual(self.ui.search_query, "agent")
        self.search.assert_not_called()
        self.history.assert_not_called()
        await asyncio.sleep(0.35)
        self.assertEqual(self.queries(), ["agent"])
        self.assertEqual(len(self.ui.conversations), 2)
        self.render.assert_called_once_with()
        self.assertIsNone(self.ui._search_timer)

    async def test_separated_edits_each_search(self):
        self.ui.append_search_char("a")
        await asyncio.sleep(0.35)
        self.ui.append_search_char("g")
        await asyncio.sleep(0.35)
        self.assertEqual(self.queries(), ["a", "ag"])
        self.assertEqual(self.history.call_count, 1)

    async def test_backspace_reschedules_latest_query(self):
        self.ui.append_search_char("agentx")
        previous_timer = self.ui._search_timer
        await asyncio.sleep(0.1)
        self.ui.backspace_search()
        self.assertTrue(previous_timer.cancelled())
        self.assertEqual(self.ui.search_query, "agent")
        self.search.assert_not_called()
        await asyncio.sleep(0.35)
        self.assertEqual(self.queries(), ["agent"])

    async def test_backspace_to_empty_restores_immediately(self):
        self.ui.update_search_query("missing")
        self.assertEqual(self.ui.conversations, [])
        for _ in "missing":
            self.ui.backspace_search()
        self.assertEqual(self.ui.search_query, "")
        self.assertEqual(self.ui.conversations, self.ui._all_conversations)
        self.assertIsNone(self.ui._search_timer)
        self.assertEqual(self.queries(), ["missing", ""])
        await asyncio.sleep(0.35)
        self.assertEqual(self.queries(), ["missing", ""])

    async def test_escape_and_control_c_cancel_pending_search(self):
        handler = self.handler_type(self.ui)
        bindings = handler._create_key_bindings()
        for key in (Keys.Escape, Keys.ControlC):
            with self.subTest(key=key):
                self.ui.start_search_mode()
                self.ui.append_search_char("missing")
                pending_timer = self.ui._search_timer
                binding = next(
                    binding for binding in bindings.bindings if binding.keys == (key,)
                )
                binding.handler(SimpleNamespace())
                self.assertTrue(pending_timer.cancelled())
                self.assertFalse(self.ui.search_mode)
                self.assertEqual(self.ui.search_query, "")
                self.assertEqual(self.ui.conversations, self.ui._all_conversations)
                await asyncio.sleep(0.35)
                self.search.assert_not_called()

    async def test_enter_flushes_pending_search_without_duplicate(self):
        self.ui.append_search_char("missing")
        handler = self.handler_type(self.ui)
        enter = next(
            binding
            for binding in handler._create_key_bindings().bindings
            if binding.keys == (Keys.Enter,)
        )
        enter.handler(SimpleNamespace())
        self.assertEqual(self.queries(), ["missing"])
        self.assertFalse(self.ui.search_mode)
        self.assertEqual(self.ui.conversations, [])
        await asyncio.sleep(0.35)
        self.assertEqual(self.queries(), ["missing"])

    async def test_confirm_after_search_preserves_navigation_and_selection(self):
        self.ui.append_search_char("agent")
        await asyncio.sleep(0.35)
        self.ui.handle_navigation("down")
        self.ui.toggle_selection()
        self.ui.exit_search_mode()
        self.assertEqual(self.queries(), ["agent"])
        self.assertEqual(self.ui.selected_index, 1)
        self.assertEqual(self.ui.selected_items, {1})

    async def test_filter_resets_selection_and_scroll_only_when_applied(self):
        self.ui.selected_index = 1
        self.ui.scroll_offset = 1
        self.ui.selected_items = {1}
        self.ui.append_search_char("agent")
        self.assertEqual(self.ui.selected_index, 1)
        self.assertEqual(self.ui.scroll_offset, 1)
        self.assertEqual(self.ui.selected_items, {1})
        await asyncio.sleep(0.35)
        self.assertEqual(self.ui.selected_index, 0)
        self.assertEqual(self.ui.scroll_offset, 0)
        self.assertEqual(self.ui.selected_items, set())
        self.assertTrue(self.ui.handle_navigation("page_down"))
        self.assertTrue(self.ui.handle_navigation("page_up"))

    async def test_stop_live_cancels_pending_search(self):
        self.ui.append_search_char("agent")
        pending_timer = self.ui._search_timer
        self.ui.stop_live()
        self.assertTrue(pending_timer.cancelled())
        self.assertIsNone(self.ui._search_timer)
        await asyncio.sleep(0.35)
        self.search.assert_not_called()
        self.render.assert_not_called()

    async def test_replacing_conversations_cancels_pending_search(self):
        self.ui.append_search_char("agent")
        replacement = [{"id": "new", "title": "New"}]
        self.ui.set_conversations(replacement)
        await asyncio.sleep(0.35)
        self.search.assert_not_called()
        self.assertEqual(self.ui.conversations, replacement)
        self.assertEqual(self.ui.search_query, "")
        self.assertFalse(self.ui.search_mode)

    async def test_explicit_query_cancels_older_typed_query(self):
        self.ui.append_search_char("agent")
        self.ui.update_search_query("missing")
        self.assertEqual(self.queries(), ["missing"])
        await asyncio.sleep(0.35)
        self.assertEqual(self.queries(), ["missing"])
        self.assertEqual(self.ui.conversations, [])

    async def test_input_loop_failure_also_cleans_up_timer(self):
        handler = self.handler_type(self.ui)

        def interrupted_prompt(_):
            self.ui.append_search_char("agent")
            raise EOFError

        session = SimpleNamespace(prompt=interrupted_prompt)
        module = sys.modules[self.handler_type.__module__]
        with (
            patch.object(self.ui, "start_live"),
            patch.object(module, "PromptSession", return_value=session),
        ):
            self.assertIsNone(handler.run())
        self.assertIsNone(self.ui._search_timer)
        self.assertFalse(handler.is_running)
        await asyncio.sleep(0.35)
        self.search.assert_not_called()


class ConversationSearchKeyboardVerification(unittest.TestCase):
    """Check actual PromptSession callbacks and synchronous API compatibility."""

    @classmethod
    def setUpClass(cls):
        cls.ui_type, cls.handler_type = load_browser_types()

    def check_prompt_session(self, enter_delay):
        ui, _ = make_ui(self.ui_type)
        handler = self.handler_type(ui)
        module = sys.modules[self.handler_type.__module__]
        observations = []
        with (
            create_pipe_input() as pipe,
            patch.object(ui, "start_live"),
            patch.object(ui, "render"),
            patch.object(
                ui._search_index, "filter", wraps=ui._search_index.filter
            ) as search,
        ):

            def session_factory(**kwargs):
                session = PromptSession(input=pipe, output=DummyOutput(), **kwargs)

                def feed_keys():
                    loop = asyncio.get_running_loop()
                    pipe.send_text("/agent")
                    loop.call_later(
                        0.05,
                        lambda: observations.append(
                            (ui.search_query, search.call_count)
                        ),
                    )
                    loop.call_later(
                        0.4,
                        lambda: observations.append(
                            (ui.search_query, search.call_count)
                        ),
                    )
                    loop.call_later(enter_delay, pipe.send_text, "\r")
                    loop.call_later(enter_delay + 0.1, pipe.send_text, "\r")
                    loop.call_later(1.0, session.app.exit)

                session.app.pre_run_callables.append(feed_keys)
                return session

            with patch.object(module, "PromptSession", side_effect=session_factory):
                self.assertEqual(handler.run(), "other")
            self.assertEqual(
                [call.args[1] for call in search.call_args_list], ["agent"]
            )
            expected = [("agent", 0)]
            if enter_delay > 0.4:
                expected.append(("agent", 1))
            self.assertEqual(observations, expected)
            self.assertIsNone(ui._search_timer)
            self.assertFalse(handler.is_running)

    def test_prompt_session_enter_flushes_search_and_loads(self):
        self.check_prompt_session(0.1)

    def test_prompt_session_pause_applies_search_before_enter(self):
        self.check_prompt_session(0.5)

    def test_programmatic_edits_without_event_loop_still_filter(self):
        ui, _ = make_ui(self.ui_type)
        ui.append_search_char("missing")
        self.assertEqual(ui.conversations, [])
        ui.update_search_query("x")
        ui.backspace_search()
        self.assertEqual(ui.conversations, ui._all_conversations)
        self.assertIsNone(ui._search_timer)


if __name__ == "__main__":
    unittest.main(verbosity=2)
