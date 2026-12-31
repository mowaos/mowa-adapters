"""Building blocks for profiles that run on LangGraph. `mowa-langchain` uses them too.

The ones that need no framework come from `mowa_adapter_core.profile`.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from langchain_core.messages import HumanMessage
from langchain_core.tools import BaseTool, StructuredTool
from mowa_adapter_core import TOOLS, Handoff, Ok, Result, reference_of
from mowa_adapter_core.profile import (
    START_TOOL,
    OnResult,
    content_of,
    needs_operator,
    news_text,
    refuse,
    tell,
    view_of,
)

__all__ = [
    "START_TOOL",
    "OnResult",
    "artifact_of",
    "content_of",
    "make_tool",
    "needs_operator",
    "news_of",
    "refuse",
    "tell",
    "view_of",
]

Call = Callable[[str, dict[str, Any]], Awaitable[Result]]


def make_tool(name: str, call: Call, handoff: Handoff) -> BaseTool:
    """The MO·WA tool `name` as a LangChain tool that answers with the result of `call`."""

    async def run(**arguments: Any) -> tuple[str, dict[str, Any] | None]:
        result = await call(name, arguments)
        return content_of(result, handoff), artifact_of(result, handoff)

    tool = TOOLS[name]
    return StructuredTool(
        name=name,
        description=tool.description,
        args_schema=tool.input_schema,  # LangChain does not check a JSON Schema; the core does
        coroutine=run,
        response_format="content_and_artifact",
    )


def artifact_of(result: Result, handoff: Handoff) -> dict[str, Any] | None:
    """LangGraph saves artifacts in checkpoints, so this holds only the reference (AC-60)."""
    view = view_of(result)
    return reference_of(view, handoff) if view is not None else None


def news_of(result: Ok, known: int, handoff: Handoff) -> HumanMessage:
    """Tells the model what changed after version `known` (LG-16)."""
    return HumanMessage(news_text(result, known, handoff))
