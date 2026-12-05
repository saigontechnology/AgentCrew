"""Offline agent-name regressions; run with uv run --no-sync python -B <this file>.

Only temporary directories are written. Package shells bypass eager UI startup
imports; implementations, configuration parsers, registries and stores are real.
No providers, MCP servers, Redis connections or application services are started.
"""

import importlib
import json
import sys
import tempfile
import tomllib
import unicodedata
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from urllib.parse import quote

import tomli_w
from prompt_toolkit.document import Document

ROOT = Path(__file__).resolve().parents[2]
NAMES = (
    "Engineer",
    "Research Team",
    "Trợ lý Việt",
    "研究助手",
    "研究 助手",
    "𠀀 助手",
    unicodedata.normalize("NFD", "Trợ lý Việt"),
    "Research  Team",
    "Research_Team",
    "Research%20Team",
)


class AgentNameVerification(unittest.IsolatedAsyncioTestCase):
    """Exercise name boundaries without invoking an LLM or starting a UI."""

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(ROOT))
        cls.addClassCleanup(sys.path.remove, str(ROOT))
        packages = {}
        for name in ("chat", "console", "gui", "gui.components", "gui.widgets", "a2a"):
            full_name = f"AgentCrew.modules.{name}"
            package = ModuleType(full_name)
            package.__path__ = [
                str(ROOT / "AgentCrew/modules" / name.replace(".", "/"))
            ]
            packages[full_name] = package
        cls.enterClassContext(patch.dict(sys.modules, packages))
        modules = {
            "manager": "agents.manager",
            "local": "agents.local_agent",
            "config": "config.agents_config",
            "commands": "chat.message.commands.agent_commands",
            "handler": "chat.message.handler",
            "console": "console.completers",
            "gui": "gui.components.completers",
            "input": "gui.components.input_components",
            "registry": "a2a.registry",
            "stores": "a2a.session_store",
            "transfer": "agents.tools.transfer",
            "delegate": "agents.tools.delegate",
            "acp_mcp": "acp.mcp",
        }
        cls.modules = SimpleNamespace(
            **{
                key: importlib.import_module(f"AgentCrew.modules.{name}")
                for key, name in modules.items()
            }
        )

    def setUp(self):
        self.manager = object.__new__(self.modules.manager.AgentManager)
        self.manager._initialized = False
        self.manager.__init__()
        for name in NAMES:
            agent = self.modules.local.LocalAgent(name, "test", None, {}, [])
            agent.activate_async = AsyncMock(return_value=True)
            agent.deactivate_async = AsyncMock(return_value=True)
            self.manager.register_agent(agent)
        self.manager.current_agent = self.manager.get_agent("Engineer")

    async def test_config_round_trip_and_loading(self):
        config = self.modules.config.AgentsFileConfig.from_dict(
            {
                section: [{"name": name, "description": "test"} for name in NAMES]
                for section in ("agents", "remote_agents", "cursor_agents")
            }
        )
        encoded = tomli_w.dumps(config.to_dict())
        restored = self.modules.config.AgentsFileConfig.from_dict(
            tomllib.loads(encoded)
        )
        self.assertEqual(restored, config)
        with tempfile.TemporaryDirectory() as directory:
            for suffix, content in (
                ("toml", encoded),
                ("json", json.dumps(config.to_dict(), ensure_ascii=False)),
            ):
                path = Path(directory) / f"agents.{suffix}"
                path.write_text(content, encoding="utf-8")
                loaded = self.manager.load_agents_from_config(str(path))
                self.assertEqual([item["name"] for item in loaded], list(NAMES) * 2)

    async def test_registry_exact_names_and_selection(self):
        self.assertEqual(len(self.manager.agents), len(NAMES))
        for name in NAMES:
            with self.subTest(name=name):
                self.assertEqual(self.manager.get_agent(name).name, name)
                self.assertTrue(await self.manager.select_agent_async(name))
                self.assertEqual(self.manager.get_current_agent().name, name)
        self.assertIsNone(self.manager.get_agent("research team"))
        self.assertIsNone(self.manager.get_agent("Research   Team"))

    async def test_shared_agent_command_preserves_full_name_and_history(self):
        source = self.manager.current_agent
        source.history = [{"role": "user", "content": "previous turn"}]
        handler = SimpleNamespace(
            agent_manager=self.manager, agent=source, bus=MagicMock()
        )
        commands = self.modules.commands.AgentCommands(handler)
        with patch.object(self.modules.commands, "GlobalConfig") as config:
            for name in NAMES[1:]:
                with self.subTest(name=name):
                    success, _ = await commands.handle_agent(f"/agent {name}  ")
                    self.assertTrue(success)
                    self.assertEqual(handler.agent.name, name)
                    self.assertEqual(
                        handler.agent.history[0]["content"], "previous turn"
                    )
                    config.return_value.set_last_used_agent.assert_called_with(name)
            success, _ = await commands.handle_agent("/agent Missing Agent")
            self.assertFalse(success)
            success, _ = await commands.handle_agent("/agent")
            self.assertTrue(success)

    def test_mentions_preserve_names_and_choose_longest_match(self):
        self.manager.register_agent(
            SimpleNamespace(name="Research", description="test")
        )
        self.manager.register_agent(
            SimpleNamespace(name="C++ Team", description="test")
        )
        for name in (*NAMES, "C++ Team"):
            with self.subTest(name=name):
                text = f"Please ask @{name}: help with this"
                original, enhanced = self.modules.handler._resolve_at_mention(
                    text, self.manager
                )
                self.assertEqual(original, text)
                self.assertIn(f"Transfer to {name} with the user request:", enhanced)
        text = "@Unknown then @Research Team: help"
        self.assertIn(
            "Transfer to Research Team with",
            self.modules.handler._resolve_at_mention(text, self.manager)[1],
        )

    def test_mentions_do_not_match_identifier_prefixes(self):
        for suffix in ("Extra", "_Extra", "-Extra", ".Extra", "\u0301", "研究"):
            text = f"@Engineer{suffix} help"
            self.assertEqual(
                self.modules.handler._resolve_at_mention(text, self.manager),
                (text, text),
            )
        for text in ("No mention", "@Missing Agent help", "@engineer help"):
            self.assertEqual(
                self.modules.handler._resolve_at_mention(text, self.manager),
                (text, text),
            )

    def test_completers_replace_full_unicode_prefix_at_cursor(self):
        for name in NAMES:
            with self.subTest(name=name):
                partial = name[:-1]
                completer = self.modules.console.AgentCompleter.__new__(
                    self.modules.console.AgentCompleter
                )
                completer.agent_manager = self.manager
                for prefix in ("/agent ", "/export_agent Engineer,"):
                    before = prefix + partial
                    document = Document(
                        before + " trailing text", cursor_position=len(before)
                    )
                    completions = list(completer.get_completions(document, None))
                    completion = next(item for item in completions if item.text == name)
                    self.assertEqual(completion.start_position, -len(partial))
                at = self.modules.console.AtAgentCompleter.__new__(
                    self.modules.console.AtAgentCompleter
                )
                at.agent_manager = self.manager
                completions = list(
                    at.get_completions(Document(f"ask @{partial}"), None)
                )
                completion = next(item for item in completions if item.text == name)
                self.assertEqual(completion.start_position, -len(partial))
                for kind, text in (
                    ("GuiAgentCompleter", f"/agent {partial}"),
                    ("GuiAtAgentCompleter", f"ask @{partial}"),
                ):
                    gui_class = getattr(self.modules.gui, kind)
                    gui = gui_class.__new__(gui_class)
                    gui.agent_manager = self.manager
                    self.assertIn(name, gui.get_completions(text))

    def test_console_routing_keeps_spaces_in_names(self):
        chat = self.modules.console.ChatCompleter.__new__(
            self.modules.console.ChatCompleter
        )
        for attribute, kind in (
            ("agent_completer", "AgentCompleter"),
            ("at_agent_completer", "AtAgentCompleter"),
        ):
            completer_class = getattr(self.modules.console, kind)
            completer = completer_class.__new__(completer_class)
            completer.agent_manager = self.manager
            setattr(chat, attribute, completer)
        chat.file_completer = MagicMock()
        chat.file_completer.get_completions.return_value = iter(())
        for text in (
            "/agent Trợ lý V",
            "ask @Trợ lý V",
            "/export_agent Engineer,Trợ lý V",
        ):
            completions = list(chat.get_completions(Document(text), None))
            self.assertIn("Trợ lý Việt", [item.text for item in completions])
        list(
            chat.get_completions(
                Document("/export_agent Trợ lý Việt ./agents.toml"), None
            )
        )
        chat.file_completer.get_completions.assert_called_once()

    def gui_input(self, before, suffix=""):
        from PySide6.QtGui import QTextCursor, QTextDocument

        document = QTextDocument(before + suffix)
        cursor = QTextCursor(document)
        cursor.setPosition(len(before.encode("utf-16-le")) // 2)
        component = self.modules.input.InputComponents.__new__(
            self.modules.input.InputComponents
        )
        component.chat_window = MagicMock()
        for attribute in ("file_completer", "command_completer", "at_agent_completer"):
            getattr(
                component.chat_window, attribute
            ).popup.return_value.isVisible.return_value = False
        component.chat_window.message_input.toPlainText.side_effect = (
            document.toPlainText
        )
        component.chat_window.message_input.textCursor.side_effect = lambda: (
            QTextCursor(cursor)
        )
        gui_agent = self.modules.gui.GuiAgentCompleter.__new__(
            self.modules.gui.GuiAgentCompleter
        )
        gui_agent.agent_manager = self.manager
        gui_at = self.modules.gui.GuiAtAgentCompleter.__new__(
            self.modules.gui.GuiAtAgentCompleter
        )
        gui_at.agent_manager = self.manager
        component.chat_completer = SimpleNamespace(
            get_at_completions=gui_at.get_completions,
            get_completions=gui_agent.get_completions,
        )
        return component, document

    def test_gui_input_routes_spaced_mention_to_popup(self):
        text = "ask @Trợ lý V"
        component, document = self.gui_input(text)
        component._check_for_at_completion = MagicMock()
        component.check_for_path_completion()
        component._check_for_at_completion.assert_called_once_with(text)
        self.assertEqual(document.toPlainText(), text)

    def test_gui_command_insertion_replaces_entire_name_prefix(self):
        for name in NAMES:
            with self.subTest(name=name):
                component, document = self.gui_input(
                    f"/agent {name[:-1]}", " trailing text"
                )
                component.insert_command_completion(name)
                self.assertEqual(document.toPlainText(), f"/agent {name} trailing text")

    def test_gui_mention_insertion_preserves_supplementary_prefix_and_suffix(self):
        for prefix in ("𠀀 ", "first line\n𠀀 ", "𠀀\nsecond line "):
            for name in ("Trợ lý Việt", "𠀀 助手"):
                for suffix in ("", " trailing text\nnext line"):
                    with self.subTest(prefix=prefix, name=name, suffix=suffix):
                        component, document = self.gui_input(
                            f"{prefix}@{name[:-1]}", suffix
                        )
                        component.insert_at_completion(name)
                        self.assertEqual(
                            document.toPlainText(), f"{prefix}@{name}{suffix}"
                        )

    def test_gui_popups_use_unicode_prefix_before_real_midtext_cursor(self):
        name = "𠀀 助手"
        for before, attribute in (
            (f"/agent {name[:-1]}", "command_completer"),
            (f"ask @{name[:-1]}", "at_agent_completer"),
            (f"first line\n𠀀 @{name[:-1]}", "at_agent_completer"),
        ):
            with self.subTest(before=before):
                component, document = self.gui_input(before, " trailing text")
                component.check_for_path_completion()
                popup = getattr(component.chat_window, attribute)
                popup.complete.assert_called_once()
                model = popup.setModel.call_args.args[0]
                self.assertIn(name, model.stringList())
                self.assertEqual(document.toPlainText(), before + " trailing text")

    async def test_transfer_uses_name_as_argument_not_function_id(self):
        for name in NAMES[1:]:
            with self.subTest(name=name):
                manager = SimpleNamespace(
                    current_agent=SimpleNamespace(name="Engineer"),
                    perform_transfer_async=AsyncMock(
                        return_value={
                            "success": True,
                            "transfer": {"from": "Engineer", "to": name},
                        }
                    ),
                )
                result = await self.modules.transfer.get_transfer_tool_handler(manager)(
                    target_agent=name, task_description="help"
                )
                manager.perform_transfer_async.assert_awaited_once_with(name, "help")
                self.assertIn(f"<To>{name} (You)</To>", result)
        for module, function in (
            (self.modules.transfer, "get_transfer_tool_definition"),
            (self.modules.delegate, "get_delegate_tool_definition"),
        ):
            definition = getattr(module, function)()["function"]
            self.assertIn(definition["name"], ("transfer", "delegate"))
            self.assertEqual(
                definition["parameters"]["properties"]["target_agent"]["type"], "string"
            )
        configs = self.modules.acp_mcp.normalize_acp_mcp_servers(
            "session-id", "Trợ lý Việt", [{"name": "tools", "command": "unused"}]
        )
        self.assertEqual(configs[0].enabledForAgents, ["Trợ lý Việt"])
        self.assertRegex(configs[0].name, r"^[A-Za-z0-9_-]+$")

    async def test_a2a_urls_preserve_display_name_and_route(self):
        import httpx
        from starlette.applications import Starlette
        from starlette.responses import PlainTextResponse
        from starlette.routing import Mount, Route

        registry = self.modules.registry.AgentRegistry(self.manager, "http://test")
        routes = []
        for name in NAMES:

            async def endpoint(request, expected=name):
                return PlainTextResponse(expected)

            routes.append(Mount(f"/{name}", routes=[Route("/", endpoint)]))
        transport = httpx.ASGITransport(app=Starlette(routes=routes))
        async with httpx.AsyncClient(transport=transport) as client:
            for info in registry.list_agents():
                with self.subTest(name=info.name):
                    self.assertEqual(
                        info.endpoint, f"http://test/{quote(info.name, safe='')}/"
                    )
                    self.assertEqual(registry.get_agent_card(info.name).name, info.name)
                    response = await client.get(info.endpoint)
                    self.assertEqual(response.text, info.name)
                    registry.refresh_agent(info.name)
                    refreshed = (
                        registry.get_agent_card(info.name).supported_interfaces[0].url
                    )
                    self.assertEqual(refreshed, info.endpoint.rstrip("/"))
            card = registry.get_agent_card("Trợ lý Việt")
            card.ClearField("supported_interfaces")
            info = next(
                item for item in registry.list_agents() if item.name == "Trợ lý Việt"
            )
            self.assertEqual(info.endpoint, f"http://test/{quote(info.name, safe='')}/")

    async def test_a2a_state_namespaces_are_distinct_and_history_shared(self):
        stores = self.modules.stores
        encoded = [stores._safe_agent_name(name) for name in NAMES]
        self.assertEqual(len(set(encoded)), len(NAMES))
        for name in ("Engineer", "Research_Team", "研究助手", "Trợ", "agent-1.2"):
            self.assertEqual(stores._safe_agent_name(name), name)
        for name in (".", "..", "a/b", "a\\b", "a:b", "a%b"):
            self.assertNotIn(stores._safe_agent_name(name), (".", ".."))
            self.assertNotIn("/", stores._safe_agent_name(name))
            self.assertNotIn("\\", stores._safe_agent_name(name))
        with tempfile.TemporaryDirectory() as directory:
            pending = stores.FileSessionStore(directory)
            memory = stores.InMemorySessionStore()
            for name in NAMES:
                for store in (pending, memory):
                    await store.save_pending_tools(
                        "task", {"name": name}, [], agent_namespace=name
                    )
            for name in NAMES:
                for store in (pending, memory):
                    state = await store.get_pending_tools("task", agent_namespace=name)
                    self.assertEqual(state["ask_tool_use"]["name"], name)
                redis = stores.RedisSessionStore(agent_namespace=name)
                self.assertIn(
                    stores._safe_agent_name(name), redis._pk("task", "default")
                )
                self.assertEqual(
                    redis._pk("task", "default"), redis._pk("task", "default", name)
                )
            task_paths = set()
            for name in NAMES:
                task_store = stores.FileAgentCrewTaskStore(directory, name)
                task = stores.Task(id="task", context_id=name)
                await task_store.save(task, SimpleNamespace(tenant="default"))
                task_paths.add(task_store._base_dir)
            self.assertEqual(len(task_paths), len(NAMES))
            for name in NAMES:
                task_store = stores.FileAgentCrewTaskStore(directory, name)
                task = await task_store.get("task", SimpleNamespace(tenant="default"))
                self.assertEqual(task.context_id, name)
            await pending.append_history(
                "context", {"role": "user", "content": "shared"}
            )
            other_agent = stores.FileSessionStore(directory, "Trợ lý Việt")
            self.assertEqual(
                await other_agent.get_history("context"),
                [{"role": "user", "content": "shared"}],
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
