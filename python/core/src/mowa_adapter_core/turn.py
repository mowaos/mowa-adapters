"""Whose turn it is (section 7). This guides an agent's loop; it is not a security control."""

from __future__ import annotations

from collections.abc import Collection
from enum import StrEnum
from typing import Any

from .models import CaseView


class Turn(StrEnum):
    READY = "READY"
    WAITING = "WAITING"
    ENDED = "ENDED"
    STUCK = "STUCK"


class Handoff:
    """The states and effect kinds at which the agent must wait for a person (AC-24)."""

    def __init__(self, states: Collection[str] = (), effects: Collection[str] = ()) -> None:
        if isinstance(states, str) or isinstance(effects, str):
            raise TypeError("give a list of names, not one string")
        self.states = frozenset(states)
        self.effects = frozenset(effects)


NO_HANDOFF = Handoff()


def turn_of(view: CaseView, handoff: Handoff = NO_HANDOFF) -> Turn:
    """The first matching row of the table in AC-25."""
    if view.terminal:
        return Turn.ENDED
    if view.state in handoff.states or any(e.kind in handoff.effects for e in view.awaiting_confirmation):
        return Turn.WAITING
    if view.actions:
        return Turn.READY
    if view.waiting_for or view.awaiting_confirmation:
        return Turn.WAITING
    return Turn.STUCK


def reference_of(view: CaseView, handoff: Handoff = NO_HANDOFF) -> dict[str, Any]:
    """All that a framework's state may hold about a case (AC-50)."""
    return {
        "caseId": view.case_id,
        "workflow": view.workflow,
        "state": view.state,
        "version": view.version,
        "expect": view.expect,
        "turn": turn_of(view, handoff).value,
    }


def handoff_request(view: CaseView) -> dict[str, Any]:
    """What a paused run gives the application and its approval screen. Never for the model (AC-28, AC-29)."""
    return {
        "type": "mowa.handoff/1",
        "caseId": view.case_id,
        "workflow": view.workflow,
        "state": view.state,
        "version": view.version,
        "expect": view.expect,
        "waitingFor": [{"event": w.event, "allowedActors": w.allowed_actors} for w in view.waiting_for],
        "effects": [{"effectId": e.effect_id, "kind": e.kind} for e in view.awaiting_confirmation],
    }
