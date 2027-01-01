# mowa-adapter-core

Shared core of the MO·WA agent-framework adapters. Alpha: before 1.0, a minor version may change the API.

To use a framework, install its adapter, which includes this package:
[mowa-langchain](https://pypi.org/project/mowa-langchain/), [mowa-langgraph](https://pypi.org/project/mowa-langgraph/),
[mowa-openai-agents](https://pypi.org/project/mowa-openai-agents/),
[mowa-pydantic-ai](https://pypi.org/project/mowa-pydantic-ai/),
[mowa-crewai](https://pypi.org/project/mowa-crewai/) or
[mowa-agent-framework](https://pypi.org/project/mowa-agent-framework/). Use the core directly to build an adapter for another
framework; `mowa_adapter_core.profile` has building blocks for that:

```bash
pip install mowa-adapter-core
npm install -g @mowaos/mcp@0.15.3   # a local host, as the command mowa-mcp. Needs Node 22.13 or later
```

```python
from mowa_adapter_core import Handoff, MowaClient, summarize

handoff = Handoff(states=["proposed", "blocked"], effects=["call_tool"])

async with MowaClient.stdio(
    "mowa-mcp",
    ["serve", "--flow", "flow.json", "--facts", "facts.json", "--db", "case.db"],
    client_name="my-agent",
) as mowa:
    result = await mowa.call("mowa_start_case", {"payloadJson": '{"tool": "web_search"}'})
    print(summarize(result, handoff))  # the only part the model may see
```

For a remote host, use `MowaClient.http(url, headers={"Authorization": f"Bearer {token}"})`.

- **Outcomes are values:** `Ok`, `Committed`, `Refused` or `Unknown`. Only opening the client raises (`MowaConnectError`).
- **`Unknown` means a write may or may not be recorded.** The client never sends it again. Let a person or an operator
  look at the case.
- **Before the application acts on an approved effect,** call `effect_released(case_id, effect_id)`, and make the action
  idempotent, keyed on `effect_id`.
- **Payloads are recorded permanently.** Keep secrets and unnecessary personal data out of them.
- **One write at a time per case:** the client ensures this within one process, and the host across processes. That needs
  `@mowaos/mcp` 0.15.1 or later: on 0.15.0, two processes can record two steps for the same `expect`.
- **Logs:** this package writes none. The MCP SDK it uses logs whole messages at `DEBUG` level, and can quote part of a
  malformed answer at `ERROR`. Keep the `mcp` logger above `DEBUG` in production.
- A call can take a few minutes if the host hangs: each request waits up to `call_timeout`, and reads are tried 3 times.
