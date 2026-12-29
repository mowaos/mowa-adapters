# Changelog

## 0.1.0 (not released)

First version of `mowa-adapter-core` and `mowa-langgraph`.

- Client for MO·WA hosts over stdio and HTTP: strict payload checks, one write at a time per case, and lost writes that
  are reported and never repeated.
- LangGraph nodes that pause a run while a person must act, and read the case again on resume.
- Shared fixtures for adapters in other languages.
