"""A real host (the pinned @mowaos/mcp) in a temporary folder, over stdio and over loopback HTTP."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from faults import altered, tool_of
from mowa_adapter_core import MowaClient

ROOT = Path(__file__).parents[2]
PACKAGE = ROOT / "tests/host/node_modules/@mowaos/mcp"
PASS = {"policy:allowlist": "PASS", "policy:budget": "PASS"}


class Host:
    """The example flow's host, its facts, and a person who acts through its own commands."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.control = folder / "faults.json"
        self.facts = folder / "facts.json"
        self.db = folder / "case.db"
        self.set_facts(PASS)
        self.control.write_text("{}")
        node = shutil.which("node")
        assert node, "these tests need Node 22.13 or later"
        # MOWA_MCP_UNATTENDED lets a script act as the person. For test hosts only.
        path = os.environ["PATH"]
        self.env = {"PATH": path, "HOME": str(folder), "NO_COLOR": "1", "MOWA_MCP_UNATTENDED": "1"}
        self.cli = [node, str(PACKAGE / "dist/cli.js")]
        # The example flow, and one move that returns to its own state. On such a move the state
        # alone cannot refuse the second of two proposals sent at once (SPEC-ADAPTER-CORE-01, section 8.4).
        flow = folder / "flow.json"
        example = json.loads((PACKAGE / "examples/tool-guardrail.flow.json").read_text())
        example["nodes"]["waiting"]["transitions"]["NOTE"] = {"to": "waiting", "allowedActors": ["AI"]}
        example["nodes"]["executed"]["onEnter"][0]["payload"]["note"] = "planted-effect"
        flow.write_text(json.dumps(example))
        files = ["--facts", str(self.facts), "--db", str(self.db)]
        self.serve = [*self.cli, "serve", "--flow", str(flow), *files, "--allow-same-user"]

    def client(self, **options: Any) -> MowaClient:
        script = [str(Path(__file__).with_name("faults.py")), str(self.control), *self.serve]
        options = {"client_name": "test-agent", "call_timeout": 20.0, **options}
        return MowaClient.stdio(sys.executable, script, env=self.env, **options)

    def set_facts(self, facts: dict[str, Any]) -> None:
        self.facts.write_text(json.dumps(facts))

    def fault(self, tool: str, fault: str) -> None:
        self.control.write_text(json.dumps({**json.loads(self.control.read_text()), tool: fault}))

    def sent(self, tool: str) -> int:
        """How often the client has sent this tool."""
        log = self.folder / "sent.log"
        return log.read_text().split().count(tool) if log.exists() else 0

    def person(self, *args: str) -> str:
        command = [*self.cli, *args, "--db", str(self.db)]
        done = subprocess.run(command, env=self.env, capture_output=True, text=True, timeout=30)  # noqa: S603
        assert done.returncode == 0, done.stderr
        return done.stdout

    def act(self, case_id: str, event: str) -> None:
        self.person("act", case_id, event, "--as", "HUMAN", "--id", "reviewer", "--facts", str(self.facts))


class Remote:
    """A loopback HTTP endpoint in front of the same host: tokens, sessions and HTTP faults."""

    def __init__(self, host: Host) -> None:
        self.host = host
        self.url = ""
        self.sent: list[str] = []
        self.faults: dict[str, str] = {}
        self.sessions: dict[str, asyncio.subprocess.Process] = {}
        self.turn = asyncio.Lock()
        """The host answers over one pipe, so one request at a time writes to it and reads its answer."""

    def client(self, token: str = "agent-token", **options: Any) -> MowaClient:  # noqa: S107
        return MowaClient.http(self.url, headers={"Authorization": f"Bearer {token}"}, **options)

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        assert scope["type"] == "http"
        headers = {k.decode(): v.decode() for k, v in scope["headers"]}
        body, more = b"", True
        while more:
            event = await receive()
            body, more = body + event.get("body", b""), event.get("more_body", False)

        async def reply(status: int, content: Any = None, extra: dict[str, str] | None = None) -> None:
            data = b"" if content is None else json.dumps(content).encode()
            sent = {"content-type": "application/json", "content-length": str(len(data)), **(extra or {})}
            raw = [(k.encode(), v.encode()) for k, v in sent.items()]
            await send({"type": "http.response.start", "status": status, "headers": raw})
            await send({"type": "http.response.body", "body": data})

        token = headers.get("authorization", "")
        if token == "Bearer person-token":  # noqa: S105
            return await reply(
                403, {"ok": False, "code": "WRONG_TOKEN_KIND", "message": "Not an agent token."}
            )
        if token != "Bearer agent-token":  # noqa: S105
            return await reply(401, {"ok": False, "code": "UNAUTHENTICATED", "message": "Unknown token."})
        if scope["method"] != "POST":
            return await reply(405 if scope["method"] == "GET" else 200)

        request = json.loads(body)
        session = headers.get("mcp-session-id", "")
        tool = tool_of(request)
        fault = self.faults.get(tool, "").removeprefix("always:")
        if not self.faults.get(tool, "").startswith("always:"):
            self.faults.pop(tool, None)
        if tool == "initialize":
            session = f"s{len(self.sessions) + 1}"
            pipe = asyncio.subprocess.PIPE
            self.sessions[session] = await asyncio.create_subprocess_exec(
                *self.host.serve, env=self.host.env, stdin=pipe, stdout=pipe, limit=2**24
            )
        if session not in self.sessions or fault == "expire":
            self.expire(session)
            error = {"code": -32001, "message": "Session not found"}
            return await reply(404, {"jsonrpc": "2.0", "id": None, "error": error})
        if fault.startswith("throttle:"):
            return await reply(429, extra={"retry-after": fault.removeprefix("throttle:")})
        if fault == "busy":
            return await reply(503)

        self.sent.append(tool)
        process = self.sessions[session]
        assert process.stdin and process.stdout
        async with self.turn:
            process.stdin.write(json.dumps(request).encode() + b"\n")
            answer = json.loads(await process.stdout.readline()) if "id" in request else None
        if answer is None:
            return await reply(202)
        if fault == "bad_gateway":
            return await reply(502)
        if fault == "cut":  # the connection ends inside the answer
            start = [(b"content-type", b"application/json"), (b"content-length", b"100000")]
            await send({"type": "http.response.start", "status": 200, "headers": start})
            await send({"type": "http.response.body", "body": b"{", "more_body": True})
            raise ConnectionError("cut")
        if fault:
            answer = altered(request, answer, fault, answer)
        await reply(200, answer, {"mcp-session-id": session} if tool == "initialize" else None)

    def expire(self, session: str) -> None:
        process = self.sessions.pop(session, None)
        if process is not None and process.returncode is None:
            process.kill()
