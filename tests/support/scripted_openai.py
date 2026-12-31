"""One part of an OpenAI Agents run, in a process of its own.

`scripted_openai.py <folder> <case id> start|resume|crash` uses what is in that folder.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

from agents import Agent, SQLiteSession, set_tracing_disabled
from agents.testing import ScriptedModel, assistant_message, function_call
from hosts import Host
from mowa_adapter_core import CaseView, Handoff, Ok, Result, reference_of
from mowa_openai_agents import Mowa

HANDOFF = Handoff(["proposed", "blocked"], ["call_tool"])


async def main(folder: str, case_id: str, part: str) -> None:
    def crash(tool: str, result: Result) -> None:
        if part == "crash" and tool == "mowa_propose":
            os._exit(9)  # the host has recorded the step; the SDK has not saved its answer yet

    set_tracing_disabled(True)
    saved = Path(folder) / "reference.json"
    session = SQLiteSession("t", f"{folder}/sessions.db")
    async with Host(Path(folder)).client() as client:
        if saved.exists():
            ref = json.loads(saved.read_text())
        else:
            result = await client.call("mowa_list_actions", {"caseId": case_id})
            assert isinstance(result, Ok) and isinstance(result.data, CaseView)
            ref = reference_of(result.data, HANDOFF)
            saved.write_text(json.dumps(ref))
        move = {"caseId": case_id, "event": "PROPOSE_TOOL_CALL", "expect": ref["expect"]}
        steps = [[assistant_message("done")]]
        if part != "resume":
            steps.insert(0, [function_call("mowa_propose", move, call_id="c1")])
        mowa = Mowa(client, HANDOFF, on_result=crash)
        agent = Agent(name="a", model=ScriptedModel(steps), tools=[*mowa.tools()])
        outcome = await mowa.run(agent, [] if part == "resume" else "go", ref, session=session)
        saved.write_text(json.dumps(outcome.reference))
        last = outcome.result.final_output if outcome.result else None
        print(json.dumps({"paused": outcome.paused, "last": last}))


if __name__ == "__main__":
    asyncio.run(main(*sys.argv[1:]))
