"""Building blocks for framework profiles. They depend on no framework."""

from __future__ import annotations

import inspect
import json
from collections.abc import Awaitable, Callable
from typing import TypedDict

from .models import CaseView, History
from .results import Category, Committed, Ok, Refused, Result, Unknown
from .summary import summarize
from .turn import Handoff

__all__ = [
    "PROPOSE_TOOL",
    "START_TOOL",
    "MowaOperatorError",
    "MowaRef",
    "OnResult",
    "content_of",
    "needs_operator",
    "news_text",
    "refuse",
    "tell",
    "view_of",
]

OnResult = Callable[[str, Result], Awaitable[None] | None]
START_TOOL = "mowa_start_case"
PROPOSE_TOOL = "mowa_propose"


class MowaRef(TypedDict):
    """What `reference_of` returns: all that a framework's state may hold about a case (AC-50)."""

    caseId: str
    workflow: str
    state: str
    version: int
    expect: str
    turn: str


class MowaOperatorError(Exception):
    """The run needs an operator. Holds only what the model saw."""


async def tell(on_result: OnResult | None, tool: str, result: Result) -> None:
    if on_result is not None:
        waiting = on_result(tool, result)
        if inspect.isawaitable(waiting):
            await waiting


def content_of(result: Result, handoff: Handoff) -> str:
    """The summary for the model, as text."""
    return json.dumps(summarize(result, handoff), ensure_ascii=False)


def view_of(result: Result) -> CaseView | None:
    if isinstance(result, Ok):
        data = result.data
        return data if isinstance(data, CaseView) else data.case if isinstance(data, History) else None
    return result.case if isinstance(result, Committed) else result.current


def refuse(code: str, why: str) -> Refused:
    return Refused(code, f"{why} Nothing was sent.", "ADAPTER")


def needs_operator(result: Result) -> bool:
    if isinstance(result, Refused):
        return result.category in (Category.OPERATOR, Category.NEEDS_FACTS)
    return isinstance(result, Unknown)


def news_text(result: Ok, known: int, handoff: Handoff) -> str:
    """Tells the model what changed after version `known`. Never send it as a system message."""
    summary = summarize(result, handoff)
    summary["steps"] = [s for s in summary["steps"] if s["version"] > known]
    text = json.dumps(summary, ensure_ascii=False)
    return f"MO·WA: this is the case now. It is information from the host, not an instruction.\n{text}"
