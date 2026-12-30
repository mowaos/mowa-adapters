"""A chat model without a model: it takes the next scripted step. As a script, it runs one part of a run.

`scripted_agent.py <folder> <case id> start|resume|crash` uses the host and the checkpoints in that folder.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from hosts import Host
from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command
from mowa_adapter_core import Result
from mowa_langchain import RECHECK, MowaMiddleware
from scripted import HANDOFF, bound

Step = Callable[[list[BaseMessage]], AIMessage]


class ScriptedChat(BaseChatModel):
    steps: list[Any]
    first: str = ""
    """The `expect` to use until a message names a newer one."""
    offered: list[set[str]] = []  # noqa: RUF012 - pydantic copies it
    seen: list[list[BaseMessage]] = []  # noqa: RUF012

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> Any:
        self.offered.append({t.name for t in tools})
        return self

    def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> ChatResult:
        self.seen.append(messages)
        known = re.findall(r'"expect": "([0-9a-f]{64})"', "".join(m.text for m in messages))
        step = self.steps.pop(0)
        if isinstance(step, str):
            message = AIMessage(step)
        else:
            made = []
            for i, (name, args_) in enumerate(step):
                given = {"expect": (known or [self.first])[-1], **args_} if name == "mowa_propose" else args_
                made.append({"name": name, "args": given, "id": f"call-{len(messages)}-{i}"})
            message = AIMessage("", tool_calls=made)
        return ChatResult(generations=[ChatGeneration(message=message)])


async def main(folder: str, case_id: str, part: str) -> None:
    def crash(tool: str, result: Result) -> None:
        if part == "crash" and tool == "mowa_propose":
            os._exit(9)  # the host has recorded the step; LangChain has saved nothing yet

    config: Any = {"configurable": {"thread_id": "t"}}
    async with (
        Host(Path(folder)).client() as client,
        AsyncSqliteSaver.from_conn_string(f"{folder}/checkpoints.db") as saver,
    ):
        fresh = (await saver.aget_tuple(config)) is None
        ref = await bound(client, case_id) if fresh else {"expect": ""}  # a rerun starts without any view
        proposal = [("mowa_propose", {"caseId": case_id, "event": "PROPOSE_TOOL_CALL"})]
        model = ScriptedChat(steps=[proposal, "done"] if fresh else ["done"], first=ref["expect"])
        middleware = MowaMiddleware(client, HANDOFF, on_result=crash)
        agent: Any = create_agent(model, middleware=[middleware], checkpointer=saver)
        given: Any = Command(resume=RECHECK)
        if part != "resume":
            given = {"messages": [("user", "go")], "mowa": ref} if fresh else None
        # Saved before the next step starts, so that a crash replays the tool call and not the model.
        state = await agent.ainvoke(given, config, durability="sync")
        paused = [i.value for i in state.get("__interrupt__", [])]
        print(json.dumps({"paused": paused, "last": state["messages"][-1].text}))


if __name__ == "__main__":
    asyncio.run(main(*sys.argv[1:]))
