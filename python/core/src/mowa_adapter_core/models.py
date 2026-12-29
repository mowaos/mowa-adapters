"""What the host returns (section 6.2). Unknown fields are ignored; wrong or missing ones are errors (AC-21).

Fields that may hold business data are left out of `repr`, so that they don't reach a log by accident.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel


class HostModel(BaseModel):
    model_config = ConfigDict(
        strict=True, frozen=True, extra="ignore", alias_generator=to_camel, hide_input_in_errors=True
    )


class Action(HostModel):
    event: str
    to: str
    guarded: bool
    on_guard_fail: str | None = None


class Waiting(HostModel):
    event: str
    to: str
    allowed_actors: list[str]


class PendingEffect(HostModel):
    effect_id: str
    kind: str
    payload: Any = Field(default=None, repr=False)


class CaseView(HostModel):
    case_id: str
    workflow: str
    state: str
    terminal: bool
    version: int
    expect: str
    actions: list[Action]
    waiting_for: list[Waiting]
    awaiting_confirmation: list[PendingEffect]
    facts: dict[str, str | int | float] = Field(repr=False)


class RecordedEffect(HostModel):
    effect_id: str
    kind: str
    status: str


class StepBase(HostModel):
    version: int
    event: str
    from_state: str | None = Field(alias="from")
    to: str
    guard_failed: bool
    result_hash: str


class Step(StepBase):
    """The step a write recorded, from the host's answer to that write."""

    decision_hash: str
    effects: list[RecordedEffect]


class StepSummary(StepBase):
    """A step as the case's history shows it."""

    actor: str
    at: int
    traceparent: str | None = None


class EffectSummary(HostModel):
    effect_id: str
    kind: str
    status: str
    payload: Any = Field(default=None, repr=False)


class History(HostModel):
    case: CaseView
    steps: list[StepSummary]
    effects: list[EffectSummary]


class CaseEntry(HostModel):
    case_id: str
    workflow: str
    state: str
    version: int


class CaseList(HostModel):
    cases: list[CaseEntry]
