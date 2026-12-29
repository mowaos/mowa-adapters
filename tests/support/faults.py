"""Faults put between the client and a real host. Each is used once, on the next call of its tool.

As a script this is a stdio host: `faults.py <control file> <real host command…>`.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

Message = dict[str, Any]


def tool_of(request: Message) -> str:
    if request.get("method") == "tools/call":
        return str(request["params"]["name"])
    return str(request.get("method"))


def refusal(request: Message, code: str, message: str) -> Message:
    body = {"ok": False, "code": code, "message": message}
    result = {"content": [{"type": "text", "text": code}], "structuredContent": body, "isError": True}
    return {"jsonrpc": "2.0", "id": request["id"], "result": result}


def altered(request: Message, answer: Message, fault: str, first: Message) -> Message:
    """The answer the client sees instead of the host's. The host has already handled the request."""
    if fault == "internal":
        return refusal(request, "INTERNAL", "Something failed. The step was not saved, please retry.")
    if fault == "recorded":  # what the local host says since 0.15.3 when it fails after a commit
        text = "Step 1 (PROPOSE_TOOL_CALL) was recorded, but the host failed while preparing its answer."
        return refusal(request, "HOST_ERROR", text)
    if fault == "rpc_error":
        return {"jsonrpc": "2.0", "id": request["id"], "error": {"code": -32603, "message": "Internal error"}}
    if fault == "wrong_shape":
        del answer["result"]["structuredContent"]["case"]["expect"]
    elif fault == "no_trace":
        for step in answer["result"]["structuredContent"]["steps"]:
            step.pop("traceparent", None)
    elif fault == "first_answer":  # as after a database restore
        return {**first, "id": request["id"]}
    elif fault == "strict_output":  # the host promises an output that it does not give
        for tool in answer["result"]["tools"]:
            tool["outputSchema"] = {"type": "object", "required": ["promised"]}
    elif fault.startswith("hide:"):
        tools = answer["result"]["tools"]
        answer["result"]["tools"] = [t for t in tools if t["name"] != fault.removeprefix("hide:")]
    return answer


async def serve(control: Path, command: list[str]) -> None:
    pipe = asyncio.subprocess.PIPE
    host = await asyncio.create_subprocess_exec(*command, stdin=pipe, stdout=pipe, limit=2**24)
    assert host.stdin and host.stdout
    loop = asyncio.get_running_loop()
    client = asyncio.StreamReader(limit=2**24)
    await loop.connect_read_pipe(lambda: asyncio.StreamReaderProtocol(client), sys.stdin)
    requests: dict[Any, tuple[Message, str]] = {}
    first: dict[str, Message] = {}
    tasks = set()

    def write(message: Message) -> None:
        sys.stdout.write(json.dumps(message) + "\n")
        sys.stdout.flush()

    def stop() -> None:
        host.kill()
        os._exit(1)

    async def later(message: Message, seconds: float) -> None:
        await asyncio.sleep(seconds)
        write(message)

    async def answers() -> None:
        assert host.stdout
        while line := await host.stdout.readline():
            answer = json.loads(line)
            request, fault = requests.pop(answer.get("id"), ({}, ""))
            first.setdefault(tool_of(request), answer)
            if fault == "swallow":
                continue
            if fault == "die":
                stop()
            if fault.startswith("hold:"):
                task = asyncio.create_task(later(answer, float(fault.removeprefix("hold:"))))
                tasks.add(task)
                continue
            write(altered(request, answer, fault, first[tool_of(request)]) if fault else answer)
            if fault == "answer_and_die":
                stop()

    async def questions() -> None:
        assert host.stdin
        while line := await client.readline():
            request = json.loads(line)
            faults = json.loads(control.read_text())
            fault = faults.pop(tool_of(request), "")
            if fault:
                control.write_text(json.dumps(faults))
            with (control.parent / "sent.log").open("a") as log:
                log.write(tool_of(request) + "\n")
            if fault == "ignore":
                continue
            if fault == "new_code":
                write(refusal(request, "SOMETHING_NEW", "See /srv/host/config."))
                continue
            if "id" in request:
                requests[request["id"]] = (request, fault)
            host.stdin.write(line)
        host.stdin.close()

    await asyncio.gather(answers(), questions())


if __name__ == "__main__":
    asyncio.run(serve(Path(sys.argv[1]), sys.argv[2:]))
