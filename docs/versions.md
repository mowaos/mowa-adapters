# Tested versions

A version is listed only if the whole test suite passed with it. The first two columns were tested with
`mowa-adapter-core` 0.1.0, the second also with 0.1.1, and the last with 0.2.0.

| | `mowa-langgraph` 0.1.0 | `mowa-langgraph` 0.2.0, `mowa-langchain` 0.1.0 | `mowa-langgraph` 0.2.1, `mowa-langchain` 0.1.1, `mowa-openai-agents` 0.1.0 |
| --- | --- | --- | --- |
| Host: `@mowaos/mcp` | 0.15.1, 0.15.2, 0.15.3 | 0.15.3 | 0.15.3 |
| Python | 3.11, 3.12, 3.13 | 3.11, 3.12, 3.13 | 3.11, 3.12, 3.13 |
| Node, for a local host | 22.13 or later (the host's own requirement) | the same | the same |
| `mcp` | 2.4.1 | 2.4.1 | 2.4.1 |
| `langgraph` | 1.3.6 | 1.3.6 | 1.3.6 |
| `langchain`, for `mowa-langchain` | | 1.7.1 | 1.7.1 |
| `langchain-core` | 1.9.7, 1.9.8 | 1.9.7 | 1.9.7 |
| `openai-agents`, for `mowa-openai-agents` | | | 0.30.0 |
| `pydantic` | 2.12.0, 2.14.4 | 2.12.0, 2.14.4 | 2.12.0, 2.12.2, 2.14.4 |
| `httpx2` | 2.10.0, 2.18.3, 2.18.4 | 2.10.0, 2.18.3 | 2.10.0, 2.12.0, 2.18.3 |
| `opentelemetry-api` | 1.28.0, 1.46.2 | 1.28.0, 1.46.2 | 1.28.0, 1.46.2 |

- **Host 0.15.0** passes the same tests except one: two proposals that reach a case at the same moment can both be
  recorded. The client prevents that within one process.
- **Use host 0.15.3.** Up to 0.15.2, a storage failure just after a step is recorded can stop the local host. The client
  then reports the write as `COMMITTED` or `UNKNOWN`, and never sends it again.
- **Another host version:** the client refuses a host whose tools don't fit (`INCOMPATIBLE_HOST`). A new minor version
  of the host is supported once the suite passes on it.
- **`mcp` stays below 2.5,** because the client uses a part of the SDK that may change in a minor release.
- **`langchain` stays below 1.8,** because its middleware interface is still changing.
- **`openai-agents` stays below 0.31,** because the SDK changes quickly. It needs `pydantic` 2.12.2 and `httpx2` 2.12.0, so
  the older versions were tested without `mowa-openai-agents`.
- **`mowa-pydantic-ai` 0.1.0,** not released yet, was tested with `pydantic-ai-slim` 2.85.0 and otherwise the versions in
  the last column. It accepts every later 2.x, because Pydantic AI promises no intentional breaking changes in minor
  versions. Its tests also run each week against the newest one. It has not been tried with a live model.
- **Tried with live models:** Gemini 4 Neon and Gemini 3.8 Flash, on made-up tasks against a local host, in December 2026.
  After the wording changes in `mowa-adapter-core` 0.1.1, both passed all 35 runs of the six cases that were repeated.
  With 0.1.0, Flash had problems in 9 of the same 35. Those runs used LangChain and LangGraph. With `mowa-openai-agents`
  0.1.0, both models passed all 24 runs of six cases. Three to six runs per case find common problems, not rare ones: the
  host enforces the rules, not the model.
- **Not tested:** live models from other makers, OpenAI's own models included, exporting traces to LangSmith or OpenAI, and
  remote hosts over TLS.
