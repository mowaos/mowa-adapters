"""The MO·WA tools as LangChain tools."""

from __future__ import annotations

from typing import Any

from langchain_core.tools import BaseTool
from mowa_adapter_core import TOOLS, Handoff, MowaClient, Result

from .profile import START_TOOL, OnResult, make_tool, tell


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

    async def call(name: str, arguments: dict[str, Any]) -> Result:
        result = await client.call(name, arguments)
        await tell(on_result, name, result)
        return result

    names = [name for name in TOOLS if include_start or name != START_TOOL]
    return [make_tool(name, call, handoff or Handoff()) for name in names]
