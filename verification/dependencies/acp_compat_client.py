"""Cross-version ACP client probe; only the real ACP SDK is required."""

from __future__ import annotations

import asyncio
import os
import sys
from importlib.metadata import version
from pathlib import Path

from acp import schema as s
from acp import spawn_agent_process


class ProbeClient:
    def __init__(self):
        self.updates = []
        self.permissions = []

    async def session_update(self, session_id, update, **kwargs):
        self.updates.append(
            (session_id, update.model_dump(by_alias=True, exclude_none=True))
        )

    async def request_permission(self, session_id, tool_call, options, **kwargs):
        self.permissions.append(tool_call.tool_call_id)
        return s.RequestPermissionResponse.model_validate(
            {"outcome": {"outcome": "selected", "optionId": "allow_once"}}
        )


async def main():
    server_python, server_script, root = sys.argv[1:]
    client = ProbeClient()
    async with spawn_agent_process(
        client,
        server_python,
        "-B",
        server_script,
        root,
        cwd=Path(root),
        env={
            "PATH": os.environ.get("PATH", ""),
            "HOME": root,
            "PYTHONPATH": str(Path(server_script).resolve().parents[2]),
            "PYTHON_DOTENV_DISABLED": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        },
        use_unstable_protocol=True,
    ) as (conn, _process):
        initialized = await conn.initialize(
            protocol_version=1, client_capabilities=s.ClientCapabilities()
        )
        assert initialized.protocol_version == 1
        sid = (await conn.new_session(cwd=root, mcp_servers=[])).session_id
        response = await conn.prompt(
            session_id=sid, prompt=[s.TextContentBlock(type="text", text="hello")]
        )
        assert response.stop_reason == "end_turn"
        assert client.permissions == ["call-fixed"]
        calls = [
            u
            for session, u in client.updates
            if session == sid and u.get("toolCallId") == "call-fixed"
        ]
        assert [u["sessionUpdate"] for u in calls] == ["tool_call", "tool_call_update"]
        assert calls[0]["rawInput"] == {"value": "synthetic"}
        assert calls[1]["status"] == "completed"
        assert calls[1]["rawOutput"] == {"ok": True}
        assert calls[1]["content"][0]["content"]["type"] == "text"
        await conn.set_session_mode(session_id=sid, mode_id="Other")
        await conn.set_config_option(
            session_id=sid, config_id="model", value="offline/other"
        )
        await conn.close_session(session_id=sid)
        resumed = await conn.resume_session(session_id=sid, cwd=root, mcp_servers=[])
        assert resumed.modes.current_mode_id == "Other"
        await conn.load_session(session_id=sid, cwd=root, mcp_servers=[])
        await conn.close_session(session_id=sid)
    print(f"ACP {version('agent-client-protocol')} stdio v1 compatibility passed")


if __name__ == "__main__":
    asyncio.run(asyncio.wait_for(main(), 20))
