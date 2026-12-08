"""Verify whole-turn console timing without starting the application or providers.

Run with uv run --no-sync python -B verification/console/test_turn_timer.py.
"""

import asyncio
import sys
import threading
import unittest
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from rich.console import Console


class TurnTimerVerification(unittest.IsolatedAsyncioTestCase):
    """Check the clock separately from spinner, tool, and response lifetimes."""

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from AgentCrew.modules.console import ui_effects
        from AgentCrew.modules.console.console_ui import ConsoleUI
        from AgentCrew.modules.console.display_handlers import DisplayHandlers
        from AgentCrew.modules.llm.token_usage import TokenUsage

        cls.module = ui_effects
        cls.console_type = ConsoleUI
        cls.display_type = DisplayHandlers
        cls.usage_type = TokenUsage

    def setUp(self):
        self.now = 100.0
        self.enterContext(
            patch.object(
                self.module,
                "time",
                SimpleNamespace(monotonic=lambda: self.now, sleep=MagicMock()),
            )
        )
        self.console = Console(width=120, file=StringIO(), force_terminal=False)
        self.ui = self.console_type.__new__(self.console_type)
        self.ui.console = self.console
        self.ui.message_handler = SimpleNamespace(
            agent=SimpleNamespace(history=[{"role": "user", "content": "hello"}]),
            process_user_input=AsyncMock(return_value=(False, False)),
            get_assistant_response=AsyncMock(return_value=("done", self.usage_type())),
        )
        self.ui.ui_effects = self.module.UIEffects(self.ui)
        self.effects = self.ui.ui_effects
        self.thread_factory = self.enterContext(
            patch.object(self.module.threading, "Thread")
        )
        self.thread_factory.return_value.is_alive.return_value = False
        self.addCleanup(self.effects.cleanup)

    async def test_timer_includes_preprocessing_tools_waits_and_final_response(self):
        async def preprocess(_):
            self.assertIsNotNone(self.effects._turn_timer)
            self.now = 110.0
            return False, False

        async def respond():
            timer = self.effects._turn_timer
            self.now = 125.0
            self.effects.stop_loading_animation()
            self.now = 160.0
            self.effects.cleanup()
            self.assertIs(self.effects._turn_timer, timer)
            self.effects.start_loading_animation()
            self.assertIs(self.thread_factory.call_args.kwargs["args"][1], timer)
            self.assertEqual(timer.elapsed, 60.0)
            self.now = 165.0
            return "done", self.usage_type()

        self.ui.message_handler.process_user_input.side_effect = preprocess
        self.ui.message_handler.get_assistant_response.side_effect = respond
        result = await self.ui._process_turn("hello")
        self.assertEqual(result[2], "done")
        self.assertEqual(self.effects.last_turn_elapsed, 65.0)
        self.assertIsNone(self.effects._turn_timer)
        self.now = 900.0
        self.assertEqual(self.effects.last_turn_elapsed, 65.0)

    async def test_failure_and_cancellation_freeze_last_run(self):
        for error in (RuntimeError("failed"), asyncio.CancelledError()):
            with self.subTest(error=type(error).__name__):

                async def respond(error=error):
                    self.now += 12.0
                    raise error

                self.ui.message_handler.get_assistant_response.side_effect = respond
                with self.assertRaises(type(error)):
                    await self.ui._process_turn("hello")
                self.assertEqual(self.effects.last_turn_elapsed, 12.0)
                self.assertIsNone(self.effects._turn_timer)

    async def test_preprocessing_failure_also_finishes(self):
        async def preprocess(_):
            self.now += 5.0
            raise ValueError("bad input")

        self.ui.message_handler.process_user_input.side_effect = preprocess
        with self.assertRaises(ValueError):
            await self.ui._process_turn("hello")
        self.assertEqual(self.effects.last_turn_elapsed, 5.0)
        self.assertIsNone(self.effects._turn_timer)

    async def test_commands_do_not_replace_last_run(self):
        self.effects.last_turn_elapsed = 65.0
        self.ui.message_handler.process_user_input.return_value = (False, True)
        await self.ui._process_turn("/help")
        self.assertEqual(self.effects.last_turn_elapsed, 65.0)
        self.thread_factory.assert_not_called()

    async def test_next_turn_gets_a_new_clock(self):
        timers = []

        async def respond():
            timers.append(self.effects._turn_timer)
            self.now += 12.0
            return "done", self.usage_type()

        self.ui.message_handler.get_assistant_response.side_effect = respond
        await self.ui._process_turn("first")
        self.now = 800.0
        await self.ui._process_turn("second")
        self.assertIsNot(timers[0], timers[1])
        self.assertEqual(self.effects.last_turn_elapsed, 12.0)
        self.assertEqual(timers[0].elapsed, 12.0)

    def test_spinner_renders_whole_turn_elapsed_only_on_spinner_line(self):
        timer = self.effects.begin_turn()
        self.now = 165.0
        stop = threading.Event()
        live = MagicMock()
        rendered = []

        def update(content):
            if content:
                rendered.append(content)
                stop.set()

        live.update.side_effect = update
        with (
            patch.object(self.module, "Live") as factory,
            patch.object(self.module.time, "sleep"),
            patch.object(sys, "stdout", StringIO()),
        ):
            factory.return_value.__enter__.return_value = live
            self.effects._loading_animation(stop, timer)
        spinner, tip = rendered[0].renderables
        self.assertTrue(spinner.plain.endswith("  1:05"))
        self.assertNotIn("1:05", tip.plain)

    def test_you_timestamp_shows_only_finished_last_run(self):
        display = self.display_type(self.ui)
        display.print_divider("👤 YOU: ", with_time=True)
        self.assertNotIn("Last run", self.console.file.getvalue())
        self.console.file.seek(0)
        self.console.file.truncate(0)
        self.effects.last_turn_elapsed = 65.0
        display.print_divider("👤 YOU: ", with_time=True)
        output = self.console.file.getvalue()
        self.assertRegex(output, r"\d{2}:\d{2}:\d{2} · Last run 1:05")
        self.assertEqual(output.count("Last run"), 1)
        self.console.file.seek(0)
        self.console.file.truncate(0)
        display.print_divider("OTHER: ", with_time=True)
        self.assertNotIn("Last run", self.console.file.getvalue())


if __name__ == "__main__":
    unittest.main()
