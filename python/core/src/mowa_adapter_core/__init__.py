"""Shared core of the MO·WA agent-framework adapters.

Pre-release. `MowaClient` runs the five tools against a host; `summarize` makes what the model may see.
"""

from .client import MowaClient, MowaConnectError
from .models import CaseList, CaseView, History, Step, StepSummary
from .payload import PayloadError, PayloadProblem, parse_payload
from .results import (
    Category,
    Committed,
    Ok,
    Refused,
    Result,
    Unknown,
    category_of,
    judge_lost_proposal,
    read_answer,
)
from .summary import summarize
from .tools import TOOLS, Tool, prepare_arguments
from .turn import Handoff, Turn, handoff_request, reference_of, turn_of

__all__ = [
    "TOOLS",
    "CaseList",
    "CaseView",
    "Category",
    "Committed",
    "Handoff",
    "History",
    "MowaClient",
    "MowaConnectError",
    "Ok",
    "PayloadError",
    "PayloadProblem",
    "Refused",
    "Result",
    "Step",
    "StepSummary",
    "Tool",
    "Turn",
    "Unknown",
    "category_of",
    "handoff_request",
    "judge_lost_proposal",
    "parse_payload",
    "prepare_arguments",
    "read_answer",
    "reference_of",
    "summarize",
    "turn_of",
]
