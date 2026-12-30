# Changelog

## Unreleased

- `mowa-langchain` 0.1.0, new: one middleware for agents made with LangChain's `create_agent`.
- `mowa-langgraph` 0.2.0: `mowa_langgraph.profile` makes the building blocks public that other profiles need. Nothing
  changes for existing users.

## 0.1.0 (2026-12-29)

First version of `mowa-adapter-core` and `mowa-langgraph`.

- Client for MO·WA hosts over stdio and HTTP: strict payload checks, one write at a time per case, and lost writes that
  are reported and never repeated.
- LangGraph nodes that pause a run while a person must act, and read the case again on resume.
- Shared fixtures for adapters in other languages.
