"""What the model sees (AC-22). Every field is picked by name, so new host fields never slip through."""

from __future__ import annotations

from typing import Any

from .models import CaseList, CaseView, History, StepBase
from .results import Category, Committed, Ok, Refused, Result
from .turn import NO_HANDOFF, Handoff, turn_of

# For these categories the host's text can describe the host itself, so the model gets this instead (AC-61).
_FIXED = {
    Category.NEEDS_FACTS: (
        "The host's facts are missing or wrong. Only the host's operator can fix this. Nothing was recorded."
    ),
    Category.OPERATOR: "This call could not be handled. An operator must look into it. Do not try it again.",
}
_UNKNOWN = (
    "It is not known whether this was recorded, and it may still be recorded later. "
    "Do not send it again. Always tell the user that the outcome was unknown, "
    "even if the case's history shows such a step later. Then stop."
)


def summarize(result: Result, handoff: Handoff = NO_HANDOFF) -> dict[str, Any]:
    """The short, JSON-ready summary of a result for the model."""
    summary: dict[str, Any] = {"outcome": result.outcome}
    if isinstance(result, Ok):
        return summary | _read(result.data, handoff)
    if isinstance(result, Committed):
        if result.step.guard_failed:
            summary["note"] = (
                "The conditions for this move were not met, so the workflow sent the case to "
                f"'{result.step.to}' instead. This is recorded. Do not retry it."
            )
        return summary | {"step": _step(result.step), "case": _case(result.case, handoff)}
    summary["code"] = result.code
    if isinstance(result, Refused):
        summary["category"] = result.category.value
        summary["message"] = _FIXED.get(result.category, result.message)
    else:
        summary["message"] = _UNKNOWN
    if result.current is not None:
        summary["case"] = _case(result.current, handoff)
    return summary


def _read(data: CaseList | CaseView | History, handoff: Handoff) -> dict[str, Any]:
    if isinstance(data, CaseList):
        return {
            "cases": [
                {"caseId": c.case_id, "workflow": c.workflow, "state": c.state, "version": c.version}
                for c in data.cases
            ]
        }
    if isinstance(data, CaseView):
        return {"case": _case(data, handoff)}
    return {
        "case": _case(data.case, handoff),
        "steps": [_step(s) | {"actor": s.actor} for s in data.steps],
        "effects": [{"kind": e.kind, "status": e.status} for e in data.effects],
    }


def _case(view: CaseView, handoff: Handoff) -> dict[str, Any]:
    return {
        "caseId": view.case_id,
        "state": view.state,
        "turn": turn_of(view, handoff).value,
        "expect": view.expect,
        "actions": [{"event": a.event, "to": a.to} for a in view.actions],
        "waitingFor": [{"event": w.event, "allowedActors": w.allowed_actors} for w in view.waiting_for],
        "effectsWaiting": [e.kind for e in view.awaiting_confirmation],
    }


def _step(step: StepBase) -> dict[str, Any]:
    return {
        "version": step.version,
        "event": step.event,
        "from": step.from_state,
        "to": step.to,
        "guardFailed": step.guard_failed,
    }
