"""A scripted model for Pydantic AI, and one part of a run in a process of its own.

`scripted_pydantic.py <folder> <case id> start|resume|crash` uses what is in that folder.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from hosts import Host
from mowa_adapter_core import CaseView, Handoff, Ok, Result, reference_of
from mowa_pydantic_ai import Mowa
from pydantic_ai import Agent
from pydantic_ai.messages import (
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelResponse,
    TextPart,
    ToolCallPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

HANDOFF = Handoff(["proposed", "blocked"], ["call_tool"])
Step = str | Sequence[ToolCallPart] | Callable[[list[ModelMessage]], Any]


class Scripted:
    """Answers with the next step, and keeps what it was given."""

    def __init__(self, *steps: Step) -> None:
        self.steps = list(steps)
        self.calls: list[list[ModelMessage]] = []
        self.offered: list[set[str]] = []
        self.model = FunctionModel(self._answer)

    def _answer(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        self.calls.append(list(messages))
        self.offered.append({t.name for t in info.function_tools})
        step = self.steps.pop(0)
        if callable(step):
            step = step(messages)
        return ModelResponse(parts=[TextPart(step)] if isinstance(step, str) else list(step))


async def main(folder: str, case_id: str, part: str) -> None:
    def crash(tool: str, result: Result) -> None:
        if part == "crash" and tool == "mowa_propose":
            os._exit(9)  # the host has recorded the step; nothing has been saved yet

    saved = Path(folder) / "saved.json"
    async with Host(Path(folder)).client() as client:
        history: list[ModelMessage] = []
        if saved.exists():
            kept = json.loads(saved.read_text())
            ref, history = kept["reference"], ModelMessagesTypeAdapter.validate_python(kept["history"])
        else:
            result = await client.call("mowa_list_actions", {"caseId": case_id})
            assert isinstance(result, Ok) and isinstance(result.data, CaseView)
            ref = reference_of(result.data, HANDOFF)
            saved.write_text(json.dumps({"reference": ref, "history": []}))
        move = {"caseId": case_id, "event": "PROPOSE_TOOL_CALL", "expect": ref["expect"]}
        steps: list[Step] = ["done"] if part == "resume" else [[ToolCallPart("mowa_propose", move, "c1")]]
        agent = Agent(Scripted(*steps).model)
        prompt = None if part == "resume" else "go"
        outcome = await Mowa(client, HANDOFF, on_result=crash).run(
            agent, prompt, ref, message_history=history
        )
        kept = {
            "reference": outcome.reference,
            "history": ModelMessagesTypeAdapter.dump_python(outcome.history, mode="json"),
        }
        saved.write_text(json.dumps(kept))
        print(json.dumps({"paused": outcome.paused, "last": outcome.result and outcome.result.output}))


if __name__ == "__main__":
    asyncio.run(main(*sys.argv[1:]))
