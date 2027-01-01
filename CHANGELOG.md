# Changelog

Each package has its own version, and a tag such as `mowa-langgraph-v0.2.0`.

## Not released yet

Documentation only, for all adapters. Going back to a saved state from before a proposal can lead to a second proposal,
also of an action that has already run. The documents said, or could be read to say, that the host refuses this. It
refuses only the repeated call. The READMEs on PyPI change with each package's next version.

## mowa-agent-framework 0.1.0 (2027-01-01)

First version: `mowa.run` lets agents made with Microsoft Agent Framework work on MO·WA cases, also in a step of a
workflow.

## mowa-crewai 0.1.0 (2026-12-31)

First version: `mowa.run` lets one agent made with CrewAI work on MO·WA cases. Whole crews are refused, and it can't be
installed together with `mowa-openai-agents`.

## mowa-pydantic-ai 0.1.0 (2026-12-31)

First version: `mowa.run` lets agents made with Pydantic AI work on MO·WA cases.

## mowa-openai-agents 0.1.0 (2026-12-31)

First version: `mowa.run` lets agents made with the OpenAI Agents SDK work on MO·WA cases.

## mowa-langchain 0.1.1 (2026-12-31)

Uses `mowa-adapter-core` 0.2 and `mowa-langgraph` 0.2.1. Nothing else changes.

## mowa-langgraph 0.2.1 (2026-12-31)

Uses `mowa-adapter-core` 0.2. Nothing else changes.

## mowa-adapter-core 0.2.0 (2026-12-31)

- `mowa_adapter_core.profile` has the building blocks that every framework profile needs. They came from
  `mowa_langgraph.profile`, which still offers them.
- Nothing else changes. `mowa-langgraph` 0.2.0, `mowa-langchain` 0.1.0 and older versions stay on core 0.1, so upgrade
  them together with the core.

## mowa-adapter-core 0.1.1 (2026-12-30)

Clearer wording for the model, after a trial with live models. The tools' names and fields, and all outcomes and codes,
are unchanged.

- `mowa_propose` says which refusals the model can correct and which are final, and that proposing is not doing.
- `payloadJson` says that no format is fixed, and how to write decimals and several values.
- A refused payload or argument tells the model to correct the call and send it again.
- After a lost answer, the model is told to say that the outcome was unknown.

## mowa-langchain 0.1.0 (2026-12-30)

First version: one middleware that lets agents made with LangChain's `create_agent` work on MO·WA cases.

## mowa-langgraph 0.2.0 (2026-12-30)

- `mowa_langgraph.profile` makes the building blocks public that other profiles need. Nothing changes for existing
  users.
- The README recommends host 0.15.3.

## mowa-adapter-core 0.1.0 and mowa-langgraph 0.1.0 (2026-12-29)

First version of both, released with the tag `v0.1.0`.

- Client for MO·WA hosts over stdio and HTTP: strict payload checks, one write at a time per case, and lost writes that
  are reported and never repeated.
- LangGraph nodes that pause a run while a person must act, and read the case again on resume.
- Shared fixtures for adapters in other languages.
