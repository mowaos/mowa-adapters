"""A scripted model for CrewAI, and one part of a run in a process of its own.

`scripted_crewai.py <folder> <case id> start|resume|crash` uses what is in that folder.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from crewai import Agent
from crewai.llms.base_llm import BaseLLM
from hosts import Host
from mowa_adapter_core import CaseView, Handoff, Ok, Result, reference_of
from mowa_crewai import Mowa
from pydantic import PrivateAttr

HANDOFF = Handoff(["proposed", "blocked"], ["call_tool"])
Message = dict[str, Any]
Step = str | Exception | Sequence[Message] | Callable[[list[Message]], Any]


class Scripted(BaseLLM):
    """Answers with the next step, and keeps what it was given."""

    _steps: list[Step] = PrivateAttr(default_factory=list)
    _calls: list[list[Message]] = PrivateAttr(default_factory=list)
    _offered: list[dict[str, Any]] = PrivateAttr(default_factory=list)
    _native: bool = PrivateAttr(default=True)

    @classmethod
    def of(cls, *steps: Step, native: bool = True) -> Scripted:
        model = cls(model="scripted", provider="scripted")
        model._steps, model._native = list(steps), native
        return model

    def call(self, messages: Any, tools: Any = None, *_: Any, **__: Any) -> Any:
        self._calls.append(json.loads(json.dumps(messages, default=str)))
        self._offered.append({t["function"]["name"]: t["function"] for t in tools or []})
        step = self._steps.pop(0)
        if callable(step):
            step = step(self._calls[-1])
        if isinstance(step, Exception):
            raise step
        return step if isinstance(step, str) else list(step)

    async def acall(self, *given: Any, **more: Any) -> Any:
        return self.call(*given, **more)

    def supports_function_calling(self) -> bool:
        return self._native


def use(name: str, call: str, arguments: Any) -> Message:
    text = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return {"id": call, "type": "function", "function": {"name": name, "arguments": text}}


def agent_of(*steps: Step, native: bool = True, **options: Any) -> tuple[Agent, Scripted]:
    model = Scripted.of(*steps, native=native)
    about = {"role": "clerk", "goal": "work on the case", "backstory": "You are careful."}
    return Agent(**{**about, **options}, llm=model), model


async def main(folder: str, case_id: str, part: str) -> None:
    def crash(tool: str, result: Result) -> None:
        if part == "crash" and tool == "mowa_propose":
            os._exit(9)  # the host has recorded the step; nothing has been saved yet

    saved = Path(folder) / "saved.json"
    async with Host(Path(folder)).client() as client:
        if saved.exists():
            kept = json.loads(saved.read_text())
        else:
            result = await client.call("mowa_list_actions", {"caseId": case_id})
            assert isinstance(result, Ok) and isinstance(result.data, CaseView)
            kept = {"reference": reference_of(result.data, HANDOFF), "history": []}
            saved.write_text(json.dumps(kept))
        move = {"caseId": case_id, "event": "PROPOSE_TOOL_CALL", "expect": kept["reference"]["expect"]}
        steps: list[Step] = ["done"] if part == "resume" else [[use("mowa_propose", "c1", move)]]
        agent, _ = agent_of(*steps)
        prompt = None if part == "resume" else "go"
        mowa = Mowa(client, HANDOFF, on_result=crash)
        outcome = await mowa.run(agent, prompt, kept["reference"], history=kept["history"])
        saved.write_text(json.dumps({"reference": outcome.reference, "history": outcome.history}))
        print(json.dumps({"paused": outcome.paused, "last": outcome.result and outcome.result.raw}))


if __name__ == "__main__":
    asyncio.run(main(*sys.argv[1:]))
