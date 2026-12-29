"""An agent without a model: it takes the next scripted step. As a script, it runs one part of a run.

`scripted.py <folder> <case id> start|resume|crash` uses the host and the checkpoints in that folder.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from hosts import Host
from langchain_core.messages import AIMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import START, StateGraph
from langgraph.types import Command
from mowa_adapter_core import Handoff, MowaClient, Ok, Result
from mowa_langgraph import RECHECK, MowaGraph, MowaState

HANDOFF = Handoff(["proposed", "blocked"], ["call_tool"])
Step = Callable[[MowaState], AIMessage]


def calls(*wanted: tuple[str, dict[str, Any]]) -> Step:
    """One message with these tool calls. `caseId` and `expect` are filled in from the state."""

    def step(state: MowaState) -> AIMessage:
        ref = state.get("mowa")
        known = {"caseId": ref["caseId"], "expect": ref["expect"]} if ref else {}
        number = len(state["messages"])
        made = []
        for i, (name, given) in enumerate(wanted):
            fields = {"mowa_propose": ("caseId", "expect"), "mowa_get_case": ("caseId",)}.get(name, ())
            args = {k: known[k] for k in fields if k in known} | given
            made.append({"name": name, "args": args, "id": f"call-{number}-{i}", "type": "tool_call"})
        return AIMessage("", tool_calls=made)

    return step


def propose(event: str, **more: Any) -> Step:
    return calls(("mowa_propose", {"event": event, **more}))


def say(text: str) -> Step:
    return lambda state: AIMessage(text)


def build(mowa: MowaGraph, *steps: Step) -> StateGraph[Any, Any, Any, Any]:
    async def agent(state: MowaState) -> dict[str, Any]:
        taken = sum(isinstance(m, AIMessage) for m in state["messages"])
        return {"messages": [steps[taken](state)]}

    builder = StateGraph(MowaState)
    builder.add_node("agent", agent)
    mowa.add_to(builder)
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", mowa.route)
    return builder


async def bound(mowa: MowaClient, case_id: str) -> dict[str, Any]:
    from mowa_adapter_core import CaseView, reference_of

    result = await mowa.call("mowa_list_actions", {"caseId": case_id})
    assert isinstance(result, Ok) and isinstance(result.data, CaseView)
    return reference_of(result.data, HANDOFF)


async def main(folder: str, case_id: str, part: str) -> None:
    def crash(tool: str, result: Result) -> None:
        if part == "crash" and tool == "mowa_propose":
            os._exit(9)  # the host has recorded the step; LangGraph has saved nothing yet

    config: Any = {"configurable": {"thread_id": "t"}}
    async with (
        Host(Path(folder)).client() as client,
        AsyncSqliteSaver.from_conn_string(f"{folder}/checkpoints.db") as saver,
    ):
        steps = (propose("PROPOSE_TOOL_CALL", payloadJson='{"tool":"web_search"}'), say("done"))
        graph = build(MowaGraph(client, HANDOFF, on_result=crash), *steps).compile(checkpointer=saver)
        given: Any = Command(resume=RECHECK)
        if part != "resume":
            fresh = (await saver.aget_tuple(config)) is None
            given = {"messages": [("user", "go")], "mowa": await bound(client, case_id)} if fresh else None
        state = await graph.ainvoke(given, config)
        paused = [i.value for i in state.get("__interrupt__", [])]
        print(json.dumps({"paused": paused, "last": state["messages"][-1].text}))


if __name__ == "__main__":
    asyncio.run(main(*sys.argv[1:]))
