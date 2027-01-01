# mowa-agent-framework

Let an agent made with [Microsoft Agent Framework](https://learn.microsoft.com/agent-framework/) for Python work on
MO·WA cases. The agent proposes, the kernel decides, and the run pauses while a person must act. Alpha: before 1.0, a
minor version may change the API.

## Install

You need Python 3.11 or later, and Node 22.13 or later for a local host.

```bash
pip install mowa-agent-framework
npm install -g @mowaos/mcp@0.15.3   # the host, as the command mowa-mcp
```

This installs `agent-framework-core`, which brings no model provider. Add the one you use, for example
`pip install agent-framework-openai`.

## Quickstart

It uses the host's bundled example flow, in which a person must approve a tool call before it runs. `chat_client` is any
of the framework's chat clients whose model can call tools.

```python
from agent_framework import Agent
from mowa_adapter_core import Handoff, MowaClient, reference_of
from mowa_agent_framework import Mowa

# When must the agent stop and wait? Only you know this about your flow, so always set it.
HANDOFF = Handoff(states=["proposed", "blocked"], effects=["call_tool"])


async def main(chat_client, run_the_tool):
    serve = ["serve", "--example", "--db", "case.db"]
    async with MowaClient.stdio("mowa-mcp", serve, client_name="quickstart") as client:
        mowa = Mowa(client, HANDOFF)
        agent = Agent(chat_client)  # mowa.run adds the MO·WA tools
        session = agent.create_session()

        # The application starts the case, so that a crash cannot start a second one.
        case = (await client.call("mowa_start_case", {})).case
        task = f"Search the web for MO·WA. Your case is {case.case_id}."
        # mowa.run takes the place of agent.run
        outcome = await mowa.run(agent, task, reference_of(case, HANDOFF), session=session)

        done = set()  # keep this in your database: the action must run once per effect
        while request := outcome.paused:
            # Store outcome.reference and session.to_dict() here if the person may take a while.
            print("A person must act:", request["state"], request["waitingFor"], request["effects"])
            input("Press Enter when they have. ")
            for effect in request["effects"]:
                released = await client.effect_released(request["caseId"], effect["effectId"])
                if released and effect["effectId"] not in done:
                    done.add(effect["effectId"])
                    run_the_tool()
            # Resume: no new prompt, but the reference from last time and the same session.
            outcome = await mowa.run(agent, None, outcome.reference, session=session)
        return outcome.result.text
```

The person acts on the host, in a terminal of their own, in the same folder. Each command asks them to type the case
id:

```bash
mowa-mcp act <caseId> APPROVE_CALL --as HUMAN --db case.db
mowa-mcp confirm <effectId> --db case.db
```

## In a workflow

Call `mowa.run` in an executor of your own, and wait for the person with `request_info`. Keep the reference and the
session in the executor's checkpoint:

```python
from agent_framework import AgentSession, Executor, WorkflowContext, handler, response_handler
from typing_extensions import Never


class CaseStep(Executor):
    def __init__(self, mowa, agent, reference):
        super().__init__(id="case")
        self.mowa, self.agent, self.reference = mowa, agent, reference
        self.session = agent.create_session()

    async def work(self, prompt, ctx):
        outcome = await self.mowa.run(self.agent, prompt, self.reference, session=self.session)
        self.reference = outcome.reference
        if outcome.paused:
            await ctx.request_info(outcome.paused, dict)
        else:
            await ctx.yield_output(outcome.result.text)

    @handler
    async def begin(self, prompt: str, ctx: WorkflowContext[Never, str]) -> None:
        await self.work(prompt, ctx)

    @response_handler
    async def look_again(self, request: dict, response: dict, ctx: WorkflowContext[Never, str]) -> None:
        # The response only wakes the workflow. Whatever it says, the case is read again.
        await self.work(None, ctx)

    async def on_checkpoint_save(self):
        return {"reference": self.reference, "session": self.session.to_dict()}

    async def on_checkpoint_restore(self, state):
        self.reference, self.session = state["reference"], AgentSession.from_dict(state["session"])
```

**Always resume from the latest checkpoint.** If you go back to one from before a proposal, the model is told what has
happened since, but it is also asked your question again. It can then make the same proposal a second time, even if a
person rejected the first. The host accepts that as a new proposal, which needs its own decision. The same can happen
after a crash that lost the latest checkpoint.

**Never go back to before a proposal whose action has already run.** If a person approves the second proposal, the action
runs again. Its `effectId` is new, so a check that an action runs once per effect doesn't stop it. If you can't rule this
out, also check for something that identifies the action itself, such as the number of the invoice to pay.

**Don't propose from a tool or a `@step` function that you wrote yourself.** Workflows run these again after a failure.
If yours reads the case for a fresh `expect` first, the step is recorded twice. An agent used directly as a workflow
step doesn't get the MO·WA tools.

## Good to know

- **Always start the agent with `mowa.run`.** It takes the options of `agent.run`, and the MO·WA tools exist only there.
  An agent that you call from a tool, or with `as_tool()`, doesn't get them.
- **Resuming approves nothing.** Whatever prompt you pass, the case is read again first. While a person still has to act,
  the model is not called and your prompt is not saved, so pass it again later.
- **Store `outcome.reference` and the session together, also after an error.** The reference says what the model was
  last told. The next run uses it to tell the model what has happened since.
- **The conversation stays in your session.** OpenAI's Responses client, for example, normally keeps it at OpenAI. A
  pause would then break it, because OpenAI still waits for a tool's answer. So `mowa.run` sets `store=False`, and
  refuses `store=True`, `conversation_id`, `continuation_token` and a session with a `service_session_id`.
- **Check `outcome.paused` before you use `outcome.result`.** A model can write text in the same message as a proposal.
  That text was written before the host had replied.
- **The model gets a short summary.** The full result goes only to `on_result`:
  `Mowa(client, HANDOFF, on_result=lambda tool, result: ...)`. Don't put it into `session.state` or a tool result's
  `additional_properties`: both are saved with the session, and the second also goes to the model's client. If
  `on_result` raises, the run stops with `MowaOperatorError`.
- **Tracing:** the framework traces no prompts or payloads unless you turn that on. If you do, `mowa.run` raises a
  `ValueError` before it calls the model. Remove `ENABLE_SENSITIVE_DATA=true`, `enable_sensitive_telemetry()` or
  `enable_sensitive_data=True`. To allow it instead, use `Mowa(..., trace_content=True)`. A pause doesn't show up as an
  error in the trace.
- **Debug logs:** with `ENABLE_INSTRUMENTATION=false`, the framework writes the arguments of your own tools to its debug
  log. Those of the MO·WA tools are not written.
- **The framework's approval is not a MO·WA approval.** With `mowa.run(..., needs_approval=True)` you can check a proposal
  before it is sent: answer `outcome.result.user_input_requests` in the next run's prompt. Afterwards the case still
  waits for a person at the host. `ToolApprovalMiddleware` can approve with nobody involved, so don't count it as a
  person's check.
- **Never ask for the framework's approval after a write,** for example with `UserInputRequiredException` in a tool of
  your own. Approving runs the tool again.
- **One proposal per message.** The framework runs the tool calls of one message at the same time, so only the first
  proposal is sent. The model is told to read the case and decide again.
- **Your own tools run beside a proposal,** possibly before it. Put an action that needs approval behind
  `effect_released`, as above, and never give the agent an ungoverned tool that does the same thing.
- **If a run fails, is cancelled or times out,** `Outcome.from_error(error)` gives the reference to go on with. A proposal
  that was under way is waited for, never sent again, and the next run tells the model about it.
- **Problems that need an operator** (a lost write, broken facts, an unknown refusal, a case that is stuck) raise
  `MowaOperatorError`. Its `outcome` has the reference to go on with. Running again counts as the operator's decision to
  continue, and never repeats a write.
- **When the case has ended,** the model still gives a final answer, without the tools that write.
- **Some model clients hand over arguments already parsed,** among them those for Anthropic and Gemini. If the model
  then writes a name twice, the adapter can't see it, and the last value counts.
- **The session holds the whole conversation,** including `payloadJson`. Never put the client in it, or in
  `function_invocation_kwargs`.
- **Don't connect the framework's own MCP tools to the MO·WA host.** They would skip the pause and the checks.
- **Not supported yet:** `stream=True`, conversations kept by the model provider, and agents other than
  `agent_framework.Agent`.
- **Before production,** read the [threat notes](https://github.com/mowaos/mowa-adapters/blob/main/docs/threats.md).
