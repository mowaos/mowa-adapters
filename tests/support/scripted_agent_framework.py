"""A scripted model for Agent Framework, and one part of a run in a process of its own.

`scripted_agent_framework.py <folder> <case id> start|resume|crash` uses what is in that folder.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from agent_framework import (
    Agent,
    AgentSession,
    BaseChatClient,
    ChatMiddlewareLayer,
    ChatResponse,
    ChatResponseUpdate,
    Content,
    FunctionInvocationLayer,
    Message,
    ResponseStream,
)
from agent_framework.observability import ChatTelemetryLayer
from hosts import Host
from mowa_adapter_core import CaseView, Handoff, Ok, Result, reference_of
from mowa_agent_framework import Mowa

HANDOFF = Handoff(["proposed", "blocked"], ["call_tool"])
Step = str | Exception | Sequence[Content] | Callable[[list[Message]], Any]


def tool_call(name: str, arguments: Any, call_id: str = "c1") -> Content:
    """With the arguments as text, as OpenAI's clients give them, unless they are already parsed."""
    return Content.from_function_call(call_id, name, arguments=arguments)


class Scripted(  # the layers of the framework's own clients, in their order
    FunctionInvocationLayer[Any], ChatMiddlewareLayer[Any], ChatTelemetryLayer[Any], BaseChatClient[Any]
):
    """Answers with the next step, and keeps what it was given.

    With `stores=True` it keeps the conversation on its side by default, and refuses a request that leaves a
    tool call open. OpenAI's Responses client does that.
    """

    def __init__(self, *steps: Step, stores: bool = False, **config: Any) -> None:
        super().__init__(function_invocation_configuration=config or None)  # type: ignore[arg-type]
        self.steps = list(steps)
        self.calls: list[list[Message]] = []
        self.offered: list[set[str]] = []
        self.stored: list[bool] = []
        self.STORES_BY_DEFAULT = stores  # type: ignore[misc]

    def _inner_get_response(
        self, *, messages: Sequence[Message], stream: bool, options: Mapping[str, Any], **_: Any
    ) -> Any:
        async def answer() -> ChatResponse[Any]:
            self.calls.append(list(messages))
            self.offered.append({t.name for t in options.get("tools") or []})
            self.stored.append(options.get("store", self.STORES_BY_DEFAULT) is not False)
            step = self.steps.pop(0)
            if callable(step):
                step = step(list(messages))
            if isinstance(step, Exception):
                raise step
            contents = [Content.from_text(step)] if isinstance(step, str) else list(step)
            return ChatResponse(messages=[Message("assistant", contents)], response_id=f"r{len(self.calls)}")

        async def pieces() -> Any:  # `as_tool()` streams
            answered = await answer()
            yield ChatResponseUpdate(contents=answered.messages[0].contents, role="assistant")

        return ResponseStream(pieces(), finalizer=ChatResponse.from_updates) if stream else answer()


async def main(folder: str, case_id: str, part: str) -> None:
    def crash(tool: str, result: Result) -> None:
        if part == "crash" and tool == "mowa_propose":
            os._exit(9)  # the host has recorded the step; nothing has been saved yet

    saved = Path(folder) / "saved.json"
    async with Host(Path(folder)).client() as client:
        session = AgentSession()
        if saved.exists():
            kept = json.loads(saved.read_text())
            ref, session = kept["reference"], AgentSession.from_dict(kept["session"])
        else:
            result = await client.call("mowa_list_actions", {"caseId": case_id})
            assert isinstance(result, Ok) and isinstance(result.data, CaseView)
            ref = reference_of(result.data, HANDOFF)
            saved.write_text(json.dumps({"reference": ref, "session": session.to_dict()}))
        move = {"caseId": case_id, "event": "PROPOSE_TOOL_CALL", "expect": ref["expect"]}
        steps: list[Step] = ["done"] if part == "resume" else [[tool_call("mowa_propose", json.dumps(move))]]
        prompt = None if part == "resume" else "go"
        mowa = Mowa(client, HANDOFF, on_result=crash)
        outcome = await mowa.run(Agent(Scripted(*steps)), prompt, ref, session=session)
        saved.write_text(json.dumps({"reference": outcome.reference, "session": session.to_dict()}))
        print(json.dumps({"paused": outcome.paused, "last": outcome.result and outcome.result.text}))


if __name__ == "__main__":
    asyncio.run(main(*sys.argv[1:]))
