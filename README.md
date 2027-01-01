# MO·WA Adapters

Adapters that let agents built in common frameworks work on
[MO·WA OS](https://github.com/mowaos/mowa-kernel) cases. The agent proposes, the kernel
decides, and a person approves.

**Status: alpha.** It supports LangChain, LangGraph, the OpenAI Agents SDK, Pydantic AI, CrewAI and Microsoft
Agent Framework. Before 1.0, a minor version may change the API.

```bash
pip install mowa-langchain         # for agents made with LangChain's create_agent
pip install mowa-langgraph         # for LangGraph graphs you build yourself
pip install mowa-openai-agents     # for agents made with the OpenAI Agents SDK
pip install mowa-pydantic-ai       # for agents made with Pydantic AI
pip install mowa-crewai            # for one agent made with CrewAI, not a whole crew
pip install mowa-agent-framework   # for agents made with Microsoft Agent Framework
```

`mowa-crewai` and `mowa-openai-agents` can't be installed in the same environment, because they need different versions
of `openai`.

Then follow the quickstart for [LangChain](python/langchain/README.md#quickstart),
[LangGraph](python/langgraph/README.md#quickstart), the
[OpenAI Agents SDK](python/openai-agents/README.md#quickstart),
[Pydantic AI](python/pydantic-ai/README.md#quickstart), [CrewAI](python/crewai/README.md#quickstart) or
[Microsoft Agent Framework](python/agent-framework/README.md#quickstart). All need a MO·WA host, which you can run
locally.

| Path | Contents |
| --- | --- |
| `fixtures/` | Language-neutral test cases, and responses captured from a real host |
| `python/core/` | `mowa-adapter-core`: the client, tool definitions, payload checks, results and summaries |
| `python/langgraph/` | `mowa-langgraph`: the LangGraph profile. Its README has a quickstart |
| `python/langchain/` | `mowa-langchain`: a middleware for LangChain agents. Its README has a quickstart |
| `python/openai-agents/` | `mowa-openai-agents`: runs agents of the OpenAI Agents SDK. Its README has a quickstart |
| `python/pydantic-ai/` | `mowa-pydantic-ai`: runs Pydantic AI agents. Its README has a quickstart |
| `python/agent-framework/` | `mowa-agent-framework`: runs agents of Microsoft Agent Framework. Its README has a quickstart |
| `python/crewai/` | `mowa-crewai`: runs one CrewAI agent. Its README has a quickstart. It has its own environment, see below |
| `docs/` | The [specs](docs/spec/), [threat notes](docs/threats.md) and [tested versions](docs/versions.md) |
| `tests/host/` | The pinned host, and the script that captures its responses |

## Checks

Needs [uv](https://docs.astral.sh/uv/), and Node 22.13 or later for the host.

```bash
npm ci --prefix tests/host --ignore-scripts
uv sync --all-packages
uv run ruff check . && uv run ruff format --check .
uv run mypy
uv run pytest
node tests/host/capture.mjs --check   # the real host still answers as captured
bash scripts/check-public.sh
```

CrewAI needs another version of `openai` than the OpenAI Agents SDK, so `mowa-crewai` is not in the shared environment.
Its checks run in its own folder:

```bash
cd python/crewai && uv sync && uv run mypy && uv run pytest
```

Rule numbers such as `AC-38` or `LG-6` in the code refer to the [adapter contract](docs/spec/SPEC-ADAPTER-CORE-01.md) (`AC`), the
[LangGraph profile](docs/spec/SPEC-ADAPTER-LANGGRAPH-01.md) (`LG`), the
[LangChain profile](docs/spec/SPEC-ADAPTER-LANGCHAIN-01.md) (`LC`), the
[OpenAI Agents profile](docs/spec/SPEC-ADAPTER-OPENAI-AGENTS-01.md) (`OA`), the
[Pydantic AI profile](docs/spec/SPEC-ADAPTER-PYDANTIC-AI-01.md) (`PA`), the
[CrewAI profile](docs/spec/SPEC-ADAPTER-CREWAI-01.md) (`CW`) and the
[Agent Framework profile](docs/spec/SPEC-ADAPTER-AGENT-FRAMEWORK-01.md) (`MA`).

To report a vulnerability, see [SECURITY.md](SECURITY.md). Licensed under Apache-2.0.
