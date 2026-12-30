# Changelog

Each package has its own version, and a tag such as `mowa-langgraph-v0.2.0`.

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
