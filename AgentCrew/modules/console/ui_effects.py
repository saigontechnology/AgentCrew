"""
UI effects and animations for console interface.
Handles loading animations, live displays, and other visual effects.
"""

from __future__ import annotations

import colorsys
import itertools
import math
import random
import threading
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, ClassVar

from rich.box import HORIZONTALS
from rich.console import Group
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.text import Text

from .constants import (
    CODE_THEME,
    COMMAND_HELP_MESSAGES,
    RICH_STYLE_GRAY,
    RICH_STYLE_GREEN,
    RICH_STYLE_WHITE,
)

if TYPE_CHECKING:
    from .console_ui import ConsoleUI


def format_elapsed(seconds: float) -> str:
    """Format a duration as M:SS, or H:MM:SS at or above one hour."""
    total = max(0, int(seconds))
    minutes, secs = divmod(total, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


@dataclass
class TurnTimer:
    """Track one complete turn independently of animation lifetimes."""

    started_at: float
    completed_at: float | None = None

    @property
    def elapsed(self) -> float:
        end = self.completed_at if self.completed_at is not None else time.monotonic()
        return max(0.0, end - self.started_at)


@dataclass
class DelegateRun:
    agent_name: str
    description: str
    entries: list[tuple[str, str]] = field(default_factory=list)
    completed: bool = False
    started_at: float = field(default_factory=time.monotonic)
    completed_at: float | None = None
    thinking_level: str | None = None


class UIEffects:
    """Handles UI effects like loading animations and live displays."""

    EVOLUTION_FRAMES: ClassVar[list[list[str]]] = [
        [
            "        ╭──────╮        ",
            "        │ ◠  ◠ │        ",
            "        │  ──  │        ",
            "        ╰──────╯        ",
            "         /   \\         ",
            "        /     \\        ",
            "       ╱       ╲        ",
        ],
        [
            "       ╭────────╮       ",
            "       │  ◠  ◠  │       ",
            "       │   ──   │       ",
            "       ╰────────╯       ",
            "        /     \\        ",
            "       / ·   · \\       ",
            "      ╱         ╲       ",
        ],
        [
            "    ·  ╭────────╮  ·    ",
            "   ·   │  ◉  ◉  │   ·   ",
            "  ·    │   ──   │    ·  ",
            "   ·   ╰────────╯   ·   ",
            "    ·   /     \\   ·    ",
            "   ·   / ·· ·· \\   ·   ",
            "  ·   ╱         ╲  ·    ",
        ],
        [
            "  ✦ · ╭──────────╮ · ✦ ",
            "  · ✦ │  ★    ★  │ ✦ · ",
            "  ✦ · │    ──    │ · ✦ ",
            "  · ✦ ╰──────────╯ ✦ · ",
            "  ✦ ·  /       \\   · ✦ ",
            "  · ✦ / ✦·   ·✦ \\  ✦ · ",
            "  ✦ ·╱           ╲ · ✦ ",
        ],
        [
            " ✦✦✦╭────────────╮✦✦✦  ",
            " ✦✦ │   ★    ★   │ ✦✦  ",
            " ✦  │     ══     │  ✦  ",
            " ✦✦ ╰────────────╯ ✦✦  ",
            " ✦✦  /         \\   ✦✦  ",
            " ✦  / ✦✦ ·✦· ✦✦ \\   ✦  ",
            " ✦ ╱             ╲  ✦  ",
        ],
        [
            "✦✧✦╭──────────────╮✦✧✦ ",
            "✧✦✧│   ✦★    ★✦   │✧✦✧ ",
            "✦✧✦│      ══      │✦✧✦ ",
            "✧✦✧╰──────────────╯✧✦✧ ",
            "✦✧✦  /         \\   ✦✧✦ ",
            "✧✦✧ /  ✦✧✦·✦✧✦  \\  ✧✦✧ ",
            "✦✧✦╱             ╲ ✦✧✦",
        ],
    ]

    EVOLUTION_LABELS: ClassVar[list[str]] = [
        "Gathering memories...",
        "Analyzing patterns...",
        "Extracting traits...",
        "Synthesizing...",
        "Evolving prompt...",
        "Modifying DNA...",
    ]

    def __init__(self, console_ui: ConsoleUI):
        """Initialize UI effects with a console instance."""
        self.console = console_ui.console
        self.live = None
        self._loading_stop_event = None
        self._loading_thread = None
        self._turn_timer: TurnTimer | None = None
        self.last_turn_elapsed: float | None = None
        self._visible_buffer = -1
        self._tracking_buffer = 0
        self.message_handler = console_ui.message_handler
        self.spinner = itertools.cycle(["⣾", "⣽", "⣻", "⢿", "⡿", "⣟", "⣯", "⣷"])
        self.updated_text = ""
        self.updated_planning_text = ""
        self._delegate_agents: dict[str, DelegateRun] = {}
        self._delegate_calls: dict[str, tuple[str, str, str | None, bool]] = {}
        self._delegate_lock = threading.RLock()
        self._delegate_live: Live | None = None
        self._delegate_clock_stop: threading.Event | None = None
        self._delegate_clock_thread: threading.Thread | None = None

    # Hue oscillates between (h_start - h_range/2) and (h_start + h_range/2)
    # using a cosine wave, so both ends of the string share the same hue →
    # zero jump at wrap-around and small per-character steps for smoothness.
    _GRADIENT_HUE_START = 0.45
    _GRADIENT_HUE_RANGE = 0.25
    _GRADIENT_SATURATION = 0.70
    _GRADIENT_VALUE = 1.0

    def _gradient_text(self, text: str, offset: float = 0.0) -> Text:
        """Create a Text with a left-to-right hue gradient that flows over time.

        Uses a cosine wave in HSV hue space for smooth cyclic transitions.
        Both ends of the string share the same hue, so there is no color
        jump at wrap-around, and the limited hue range keeps per-character
        steps small for a visually smooth gradient.

        Args:
            text: The string to render.
            offset: Normalized position offset (0.0–1.0) that shifts the gradient,
                creating a flowing effect when incremented per frame.
        """
        result = Text(text)
        n = len(text)
        if n == 0:
            return result

        h_start = self._GRADIENT_HUE_START
        h_range = self._GRADIENT_HUE_RANGE
        s = self._GRADIENT_SATURATION
        v = self._GRADIENT_VALUE

        for i in range(n):
            pos = ((i / max(n - 1, 1)) - offset) % 1.0
            # cosine wave: 0 → +1 → 0 → -1 → 0 across one full cycle
            wave = math.cos(2 * math.pi * pos)
            hue = (h_start + wave * h_range / 2) % 1.0
            r_f, g_f, b_f = colorsys.hsv_to_rgb(hue, s, v)
            r = int(r_f * 255)
            g = int(g_f * 255)
            b = int(b_f * 255)
            result.stylize(f"rgb({r},{g},{b})", i, i + 1)

        return result

    def begin_turn(self) -> TurnTimer:
        """Start a new turn clock before processing the submitted message."""
        timer = TurnTimer(started_at=time.monotonic())
        self._turn_timer = timer
        return timer

    def finish_turn(self, timer: TurnTimer):
        """Freeze the submitted turn duration without depending on UI events."""
        if timer.completed_at is None:
            timer.completed_at = time.monotonic()
        if self._turn_timer is timer:
            self.last_turn_elapsed = timer.elapsed
            self._turn_timer = None

    def _loading_animation(self, stop_event, timer: TurnTimer | None = None):
        """Display a loading animation in the terminal."""
        fun_words = [
            "Pondering",
            "Cogitating",
            "Ruminating",
            "Contemplating",
            "Brainstorming",
            "Calculating",
            "Processing",
            "Analyzing",
            "Deciphering",
            "Meditating",
            "Daydreaming",
            "Scheming",
            "Brewing",
            "Conjuring",
            "Inventing",
            "Imagining",
        ]
        fun_word = random.choice(fun_words)
        tips = COMMAND_HELP_MESSAGES
        tip_index = random.randint(0, len(tips) - 1)
        tip_timer = 0.0
        tip_interval = 5.0
        gradient_offset = 0.0
        if timer is None:
            timer = TurnTimer(started_at=time.monotonic())

        with Live(
            "", console=self.console, auto_refresh=True, refresh_per_second=30
        ) as live:
            while not stop_event.is_set():
                spin = next(self.spinner)
                elapsed = format_elapsed(timer.elapsed)
                tip_line = self._gradient_text(
                    f"  💡 {tips[tip_index]}", gradient_offset
                )
                spinner_line = self._gradient_text(
                    f"  {fun_word} {spin}  {elapsed}", gradient_offset
                )
                live.update(Group(spinner_line, tip_line))
                time.sleep(0.1)
                tip_timer += 0.1
                gradient_offset = (gradient_offset + 0.02) % 1.0
                if tip_timer >= tip_interval:
                    tip_timer = 0.0
                    tip_index = (tip_index + 1) % len(tips)
            live.update("")  # Clear the live display when done
            live.stop()  # Stop the live display
            import sys

            sys.stdout.write("\x1b[1A")  # cursor up one line
            sys.stdout.write("\x1b[2K")

    def _render_delegate_progress(self) -> Panel:
        width = max(1, self.console.width - 4)
        preview = []
        for index, run in enumerate(self._delegate_agents.values(), start=1):
            description = " ".join(run.description.split())
            if len(description) > 80:
                description = description[:77].rstrip() + "..."
            end = run.completed_at if run.completed_at is not None else time.monotonic()
            elapsed = format_elapsed(end - run.started_at)
            label = Text(f"#{index} {run.agent_name}", style="bold yellow")
            if run.thinking_level:
                label.append(f":{run.thinking_level}", style=RICH_STYLE_GREEN)
            label.append(f" {elapsed}:", style="bold yellow")
            label.append(f" {description}", style=RICH_STYLE_GRAY)
            if run.completed:
                label.append(" ✅ Completed", style=RICH_STYLE_GREEN)
            preview.append(label)
            content = Text()
            for kind, chunk in run.entries:
                content.append(
                    chunk,
                    style=RICH_STYLE_GRAY if kind == "thinking" else RICH_STYLE_WHITE,
                )
            rows = [row for row in content.wrap(self.console, width) if row.plain]
            preview.extend(rows[-5:])
        return Panel(Group(*preview), title="Delegating", border_style="yellow")

    def register_delegate_call(
        self, tool_id: str | None, agent_name: str, description: str
    ) -> None:
        """Record a delegate tool invocation in registration order."""
        if not tool_id:
            return
        with self._delegate_lock:
            self._delegate_calls[tool_id] = (agent_name, description, None, False)
            while len(self._delegate_calls) > 256:
                oldest = next(
                    (
                        call_id
                        for call_id, (_, _, run_id, _) in self._delegate_calls.items()
                        if run_id not in self._delegate_agents
                    ),
                    None,
                )
                if oldest is None:
                    break
                self._delegate_calls.pop(oldest)

    def complete_delegate_call(self, tool_id: str | None) -> None:
        """Reconcile an actual tool completion with its progress run."""
        if not tool_id:
            return
        with self._delegate_lock:
            call = self._delegate_calls.get(tool_id)
            if call is None:
                return
            agent_name, description, run_id, _ = call
            if run_id is None:
                self._delegate_calls[tool_id] = (agent_name, description, None, True)
                return
            self._delegate_calls.pop(tool_id, None)
        if run_id is not None:
            self.update_delegate_progress(run_id, agent_name, "finish", "")

    def update_delegate_progress(
        self,
        run_id: str,
        agent_name: str,
        kind: str,
        text: str,
        thinking_level: str | None = None,
    ) -> None:
        """Update the shared live preview for a single delegate run."""
        if kind == "tool":
            return
        clock_to_join = None
        with self._delegate_lock:
            if kind == "start":
                if run_id in self._delegate_agents:
                    return
                for tool_id, (agent, description, matched_run, completed) in list(
                    self._delegate_calls.items()
                ):
                    if (
                        agent == agent_name
                        and description == text
                        and matched_run is None
                    ):
                        if completed:
                            self._delegate_calls.pop(tool_id)
                            return
                        self._delegate_calls[tool_id] = (
                            agent,
                            description,
                            run_id,
                            False,
                        )
                        break
                level = (
                    thinking_level
                    if isinstance(thinking_level, str) and thinking_level
                    else None
                )
                self._delegate_agents[run_id] = DelegateRun(
                    agent_name, text, thinking_level=level
                )
            elif run_id not in self._delegate_agents:
                return
            elif kind == "finish":
                run = self._delegate_agents[run_id]
                if run.completed:
                    return
                run.completed = True
                if run.completed_at is None:
                    run.completed_at = time.monotonic()
            elif not self._delegate_agents[run_id].completed:
                entries = self._delegate_agents[run_id].entries
                entries.append((kind, text))
                total = sum(len(chunk) for _, chunk in entries)
                while total > 8192 and len(entries) > 1:
                    total -= len(entries.pop(0)[1])
                if total > 8192:
                    entries[0] = (entries[0][0], entries[0][1][-8192:])
            else:
                return
            if self._delegate_live is None:
                self._delegate_live = Live(
                    "", console=self.console, auto_refresh=False, transient=False
                )
                self._delegate_live.start()
            self._delegate_live.update(self._render_delegate_progress(), refresh=True)
            if all(run.completed for run in self._delegate_agents.values()):
                self._delegate_live.stop()
                self._delegate_live = None
                self._delegate_agents.clear()
                clock_to_join = self._stop_delegate_clock()
            elif any(not run.completed for run in self._delegate_agents.values()):
                self._ensure_delegate_clock()
        self._join_delegate_clock(clock_to_join)

    def _ensure_delegate_clock(self) -> None:
        """Start one daemon clock while a delegate run is still going."""
        thread = self._delegate_clock_thread
        stop = self._delegate_clock_stop
        if (
            thread is not None
            and thread.is_alive()
            and stop is not None
            and not stop.is_set()
        ):
            return
        stop = threading.Event()
        self._delegate_clock_stop = stop
        self._delegate_clock_thread = threading.Thread(
            target=self._delegate_clock_loop,
            args=(stop,),
            daemon=True,
            name="delegate-timer",
        )
        self._delegate_clock_thread.start()

    def _delegate_clock_loop(self, stop: threading.Event) -> None:
        while not stop.wait(1):
            with self._delegate_lock:
                if (
                    self._delegate_clock_stop is not stop
                    or self._delegate_live is None
                    or not self._delegate_agents
                    or all(run.completed for run in self._delegate_agents.values())
                ):
                    return
                self._delegate_live.update(
                    self._render_delegate_progress(), refresh=True
                )

    def _stop_delegate_clock(self) -> threading.Thread | None:
        if self._delegate_clock_stop is not None:
            self._delegate_clock_stop.set()
        thread = self._delegate_clock_thread
        self._delegate_clock_thread = None
        return thread

    def _join_delegate_clock(self, thread: threading.Thread | None) -> None:
        if (
            thread is None
            or thread is threading.current_thread()
            or not thread.is_alive()
        ):
            return
        thread.join(timeout=2)

    def start_loading_animation(self):
        """Start the loading animation."""
        if self._loading_thread and self._loading_thread.is_alive():
            return  # Already running

        self._loading_stop_event = threading.Event()
        self._loading_thread = threading.Thread(
            target=self._loading_animation,
            args=(self._loading_stop_event, self._turn_timer),
        )
        self._loading_thread.daemon = True
        self._loading_thread.start()

    def stop_loading_animation(self):
        """Stop the loading animation."""
        if self._loading_stop_event:
            self._loading_stop_event.set()
            self._loading_stop_event = None
        if self._loading_thread and self._loading_thread.is_alive():
            self._loading_thread.join(timeout=0.5)
            self._loading_thread = None

    def _evolution_animation(self, stop_event, agent_name: str):
        frames = self.EVOLUTION_FRAMES
        labels = self.EVOLUTION_LABELS
        total_frames = len(frames)
        frame_cycle = itertools.cycle(range(total_frames))
        label_cycle = itertools.cycle(labels)
        sparkle_cycle = itertools.cycle(["✦", "✧", "✦", "·", "✧", "✦"])
        start_time = time.time()
        ticks = 0
        current_frame_idx = next(frame_cycle)
        current_label = next(label_cycle)

        with Live(
            "", console=self.console, auto_refresh=True, refresh_per_second=4
        ) as live:
            while not stop_event.is_set():
                elapsed = time.time() - start_time

                if ticks > 0 and ticks % 10 == 0:
                    current_frame_idx = next(frame_cycle)
                    current_label = next(label_cycle)

                sparkle = next(sparkle_cycle)
                art = "\n".join(frames[current_frame_idx])

                panel_content = Text.from_markup(
                    f"[bold yellow]{art}[/]\n\n"
                    f"   {sparkle} [bold cyan]{current_label}[/] {sparkle}\n"
                    f"   [dim]{int(elapsed)}s elapsed[/]"
                )
                live.update(
                    Panel(
                        panel_content,
                        title=Text(
                            f"🧬 {agent_name} is evolving...",
                            style="bold yellow",
                        ),
                        border_style="yellow",
                        box=HORIZONTALS,
                        width=42,
                    )
                )
                ticks += 1
                time.sleep(0.3)
            live.update("")
            live.stop()
            import sys

            sys.stdout.write("\x1b[1A")
            sys.stdout.write("\x1b[2K")

    def start_evolution_animation(self, agent_name: str = "Agent"):
        if (
            hasattr(self, "_evolution_thread")
            and self._evolution_thread
            and self._evolution_thread.is_alive()
        ):
            return
        self._evolution_stop_event = threading.Event()
        self._evolution_thread = threading.Thread(
            target=self._evolution_animation,
            args=(self._evolution_stop_event, agent_name),
        )
        self._evolution_thread.daemon = True
        self._evolution_thread.start()

    def stop_evolution_animation(self):
        if hasattr(self, "_evolution_stop_event") and self._evolution_stop_event:
            self._evolution_stop_event.set()
            self._evolution_stop_event = None
        if (
            hasattr(self, "_evolution_thread")
            and self._evolution_thread
            and self._evolution_thread.is_alive()
        ):
            self._evolution_thread.join(timeout=1.0)
            self._evolution_thread = None

    def start_streaming_response(self, agent_name: str, is_thinking=False):
        """Start streaming the assistant's response."""
        from .constants import RICH_STYLE_GREEN_BOLD

        header = Text(
            f"💭 {agent_name.upper()}'s thinking:"
            if is_thinking
            else f"🤖 {agent_name.upper()}:",
            style=RICH_STYLE_GRAY if is_thinking else RICH_STYLE_GREEN_BOLD,
        )

        live_panel = Panel(
            "",
            title=header,
            box=HORIZONTALS,
            border_style=RICH_STYLE_GRAY if is_thinking else RICH_STYLE_GREEN,
        )

        self.live = Live(
            live_panel,
            auto_refresh=False,
            console=self.console,
            vertical_overflow="crop",
        )
        self.live.start()

    def _build_planning_panel(self, planning_content: str):
        return Panel(
            Markdown(planning_content.replace("\n", "  \n"), code_theme=CODE_THEME),
            title=Text("🧭 AGENT PLAN", style=RICH_STYLE_GRAY),
            box=HORIZONTALS,
            title_align="left",
            border_style=RICH_STYLE_GRAY,
        )

    def _build_response_renderable(
        self,
        response: str,
        planning_content: str = "",
        is_thinking: bool = False,
        subtitle: Text | None = None,
        height_limit: int | None = None,
    ):
        from .constants import RICH_STYLE_GREEN_BOLD

        renderables = []
        if planning_content.strip() and not is_thinking:
            renderables.append(self._build_planning_panel(planning_content.strip()))

        if response.strip() or is_thinking:
            agent_name = self.message_handler.agent.name
            header = Text(
                f"💭 {agent_name.upper()}'s thinking:"
                if is_thinking
                else f"🤖 {agent_name.upper()}:",
                style=RICH_STYLE_GRAY if is_thinking else RICH_STYLE_GREEN_BOLD,
            )
            panel_kwargs = {
                "title": header,
                "box": HORIZONTALS,
                "title_align": "left",
                "border_style": RICH_STYLE_GRAY if is_thinking else RICH_STYLE_GREEN,
            }
            if subtitle is not None:
                panel_kwargs["subtitle"] = subtitle
            if height_limit is not None:
                panel_kwargs["height"] = max(1, height_limit)
                panel_kwargs["expand"] = False
            renderables.append(
                Panel(
                    Markdown(response.replace("\n", "  \n"), code_theme=CODE_THEME),
                    **panel_kwargs,
                )
            )

        if not renderables:
            return Text("")
        if len(renderables) == 1:
            return renderables[0]
        return Group(*renderables)

    def scroll_live_display(self, direction: str):
        speed = 10
        if self._visible_buffer == -1:
            self._visible_buffer = self._tracking_buffer
        if direction == "up":
            self._visible_buffer = max(0, self._visible_buffer - speed)
        elif direction == "down":
            self._visible_buffer += speed
        if self.live:
            self.update_live_display(self.updated_text, self.updated_planning_text)

    def update_live_display(
        self,
        chunk: str,
        planning_content: str = "",
        is_thinking: bool = False,
    ):
        """Update the live display with a new chunk of the response."""
        if not self.live:
            self.start_streaming_response(self.message_handler.agent.name, is_thinking)

        if chunk != self.updated_text:
            self.updated_text = self.updated_text + chunk if is_thinking else chunk
        if not is_thinking:
            self.updated_planning_text = planning_content

        lines = self.updated_text.split("\n")
        height_limit = int(self.console.size.height * 0.9)
        if len(lines) > height_limit:
            if (
                self._visible_buffer == -1
                or self._visible_buffer > len(lines) - height_limit
            ):
                self._tracking_buffer = len(lines) - height_limit
                self._visible_buffer = -1
                lines = lines[-height_limit:]
            else:
                lines = lines[
                    self._visible_buffer : self._visible_buffer + height_limit
                ]

        if self.live:
            subtitle = Text(
                "(Use Ctrl+U/Ctrl+D to scroll)",
                style=RICH_STYLE_GRAY,
            )
            live_renderable = self._build_response_renderable(
                "\n".join(lines),
                planning_content=self.updated_planning_text,
                is_thinking=is_thinking,
                subtitle=subtitle if not is_thinking else None,
                height_limit=min(height_limit, len(lines)),
            )
            self.live.update(live_renderable, refresh=True)

    def finish_live_update(self):
        """Stop the live update display."""
        self._visible_buffer = -1
        self._tracking_buffer = 0
        self.updated_text = ""
        self.updated_planning_text = ""
        if self.live:
            self.console.print(self.live.get_renderable())
            self.live.update("")
            self.live.stop()
            self.live = None

    def finish_response(
        self,
        response: str,
        planning_content: str = "",
        is_thinking: bool = False,
    ):
        """Finalize and display the complete response."""
        self._visible_buffer = -1
        self._tracking_buffer = 0
        self.updated_text = ""
        self.updated_planning_text = ""

        if self.live:
            self.live.update(Text("", end=""))
            self.live.stop()
            self.live = None

        renderable = self._build_response_renderable(
            response,
            planning_content=planning_content,
            is_thinking=is_thinking,
        )
        if isinstance(renderable, Text) and not renderable.plain.strip():
            return
        self.console.print(renderable)

    def cleanup(self):
        """Clean up all running effects."""
        self.stop_loading_animation()
        self.stop_evolution_animation()
        self.finish_live_update()
        with self._delegate_lock:
            self._delegate_agents.clear()
            self._delegate_calls.clear()
            if self._delegate_live is not None:
                self._delegate_live.stop()
                self._delegate_live = None
            clock = self._stop_delegate_clock()
        self._join_delegate_clock(clock)
