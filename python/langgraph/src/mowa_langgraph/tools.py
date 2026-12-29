"""The MO·WA tools as LangChain tools."""

from __future__ import annotations

import inspect
import json
from collections.abc import Awaitable, Callable
from typing import Any

from langchain_core.tools import BaseTool, StructuredTool
from mowa_adapter_core import (
    TOOLS,
    CaseView,
    Committed,
    Handoff,
    History,
    MowaClient,
    Ok,
    Refused,
    Result,
    reference_of,
    summarize,
)

OnResult = Callable[[str, Result], Awaitable[None] | None]
START_TOOL = "mowa_start_case"


def mowa_tools(
    client: MowaClient,
    handoff: Handoff | None = None,
    *,
    include_start: bool = False,
    on_result: OnResult | None = None,
) -> list[BaseTool]:
    """The tools to bind to a model, and to use in LangChain agents without the graph nodes (LG-6, LG-10).

    On their own they do not pause a run: that a person must act is only reported.
    """
    handoff = handoff or Handoff()

    def make(name: str) -> BaseTool:
        async def run(**arguments: Any) -> tuple[str, dict[str, Any] | None]:
            result = await client.call(name, arguments)
            await tell(on_result, name, result)
            return content_of(result, handoff), artifact_of(result, handoff)

        tool = TOOLS[name]
        return StructuredTool(
            name=name,
            description=tool.description,
            args_schema=tool.input_schema,  # LangChain does not check a JSON Schema; the core does
            coroutine=run,
            response_format="content_and_artifact",
        )

    return [make(name) for name in TOOLS if include_start or name != START_TOOL]


async def tell(on_result: OnResult | None, tool: str, result: Result) -> None:
    if on_result is not None:
        waiting = on_result(tool, result)
        if inspect.isawaitable(waiting):
            await waiting


def content_of(result: Result, handoff: Handoff) -> str:
    return json.dumps(summarize(result, handoff), ensure_ascii=False)


def artifact_of(result: Result, handoff: Handoff) -> dict[str, Any] | None:
    """LangGraph saves artifacts in checkpoints, so this holds only the reference (AC-60)."""
    view = view_of(result)
    return reference_of(view, handoff) if view is not None else None


def view_of(result: Result) -> CaseView | None:
    if isinstance(result, Ok):
        data = result.data
        return data if isinstance(data, CaseView) else data.case if isinstance(data, History) else None
    return result.case if isinstance(result, Committed) else result.current


def refuse(code: str, why: str) -> Refused:
    return Refused(code, f"{why} Nothing was sent.", "ADAPTER")
