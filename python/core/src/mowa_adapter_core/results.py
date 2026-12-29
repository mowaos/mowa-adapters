"""The four outcomes of a call (AC-19), and how a host's answer becomes one of them."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, ClassVar, Literal

from pydantic import ValidationError

from .models import CaseList, CaseView, History, HostModel, Step, StepSummary

Source = Literal["HOST", "ADAPTER"]


class Category(StrEnum):
    FIX_CALL = "FIX_CALL"
    REREAD = "REREAD"
    NEEDS_PERSON = "NEEDS_PERSON"
    NEEDS_FACTS = "NEEDS_FACTS"
    ENDED = "ENDED"
    OPERATOR = "OPERATOR"


_CATEGORIES: dict[Source, dict[str, Category]] = {
    "HOST": {
        "BAD_REQUEST": Category.FIX_CALL,
        "UNKNOWN_CASE": Category.FIX_CALL,
        "NO_TRANSITION": Category.FIX_CALL,
        "PAYLOAD_REFUSED": Category.FIX_CALL,
        "STALE": Category.REREAD,
        "UNAUTHORIZED": Category.NEEDS_PERSON,
        "START_UNAUTHORIZED": Category.NEEDS_PERSON,
        "GUARD_NOT_SATISFIED": Category.NEEDS_PERSON,
        "MISSING_REQUIRED_FACT": Category.NEEDS_FACTS,
        "INVALID_FACT_STATUS": Category.NEEDS_FACTS,
        "INVALID_FACT_VALUE": Category.NEEDS_FACTS,
        "HOST_FACTS_INVALID": Category.NEEDS_FACTS,
        "SESSION_TERMINAL": Category.ENDED,
    },
    "ADAPTER": {
        "INVALID_ARGUMENT": Category.FIX_CALL,
        "INVALID_PAYLOAD": Category.FIX_CALL,
        "STALE": Category.REREAD,
    },
}

WRITE_TOOLS = frozenset({"mowa_start_case", "mowa_propose"})
_READ_SHAPES: dict[str, type[CaseList] | type[CaseView] | type[History]] = {
    "mowa_list_cases": CaseList,
    "mowa_list_actions": CaseView,
    "mowa_get_case": History,
}
# The host failed, rather than decided. It can fail after the commit, while it prepares its answer (AC-62).
_HOST_FAILURES = frozenset({"HOST_ERROR", "INTERNAL"})

RESULT_LOST = "RESULT_LOST"
INCOMPATIBLE_HOST = "INCOMPATIBLE_HOST"


def category_of(code: str, source: Source) -> Category:
    """The category of a refusal. Any code not listed is `OPERATOR` (AC-36)."""
    return _CATEGORIES[source].get(code, Category.OPERATOR)


@dataclass(frozen=True)
class Ok:
    """A read succeeded."""

    outcome: ClassVar[Literal["OK"]] = "OK"
    data: CaseList | CaseView | History


@dataclass(frozen=True)
class Committed:
    """The step is recorded. `step` is a `StepSummary` when the history proved it after a lost answer."""

    outcome: ClassVar[Literal["COMMITTED"]] = "COMMITTED"
    case: CaseView
    step: Step | StepSummary


@dataclass(frozen=True)
class Refused:
    """Nothing was recorded by this call. `message` and `details` are for the application (AC-61)."""

    outcome: ClassVar[Literal["REFUSED"]] = "REFUSED"
    code: str
    message: str
    source: Source
    current: CaseView | None = None
    details: Any = field(default=None, repr=False)

    @property
    def category(self) -> Category:
        return category_of(self.code, self.source)


@dataclass(frozen=True)
class Unknown:
    """A write was sent, and whether it was recorded is not known. It must not be sent again."""

    outcome: ClassVar[Literal["UNKNOWN"]] = "UNKNOWN"
    code: str = RESULT_LOST
    message: str = "The answer to this write was lost."
    current: CaseView | None = None


Result = Ok | Committed | Refused | Unknown


class _CommittedAnswer(HostModel):
    case: CaseView
    step: Step


class _RefusedAnswer(HostModel):
    code: str
    message: str
    details: Any = None
    current: CaseView | None = None


def read_answer(tool: str, structured: object, *, is_error: bool) -> Result:
    """Turn a tool answer's `structuredContent` and `isError` into a result (AC-19, AC-21, AC-62)."""
    write = tool in WRITE_TOOLS
    if not write and tool not in _READ_SHAPES:
        raise ValueError(f"not a MO·WA tool: {tool}")
    if not isinstance(structured, Mapping):
        return _unreadable(write, "the answer has no structured content")
    ok = structured.get("ok")
    try:
        if ok is False and is_error:
            refused = _RefusedAnswer.model_validate(structured)
            if write and refused.code in _HOST_FAILURES:
                return Unknown(refused.code, refused.message, refused.current)
            return Refused(refused.code, refused.message, "HOST", refused.current, refused.details)
        if is_error or ok is False:
            return _unreadable(write, "'ok' and 'isError' disagree")
        if not write:
            return Ok(_READ_SHAPES[tool].model_validate(structured))
        if ok is not True:
            return _unreadable(write, "'ok' is missing")
        committed = _CommittedAnswer.model_validate(structured)
        return Committed(committed.case, committed.step)
    except ValidationError as err:
        first = err.errors(include_url=False, include_context=False, include_input=False)[0]
        where = ".".join(str(part) for part in first["loc"])
        return _unreadable(write, f"{where}: {first['msg']}")


def _unreadable(write: bool, why: str) -> Refused | Unknown:
    message = f"The host's answer does not have the expected shape: {why}."
    return Unknown(INCOMPATIBLE_HOST, message) if write else Refused(INCOMPATIBLE_HOST, message, "ADAPTER")


def judge_lost_proposal(
    history: History | None, *, sent_version: int, traceparent: str
) -> Committed | Unknown:
    """After a lost `mowa_propose`: was it recorded (AC-38)?

    `history` is what `mowa_get_case` shows now, or None if that read failed. Only the trace this
    call sent proves the step is its own; the same event could come from another run.
    """
    if history is None:
        return Unknown()
    for step in history.steps:
        if step.version == sent_version + 1 and step.traceparent == traceparent:
            return Committed(history.case, step)
    return Unknown(current=history.case)
