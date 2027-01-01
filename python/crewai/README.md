# mowa-crewai

Let an agent made with [CrewAI](https://docs.crewai.com/) work on MO·WA cases. The agent proposes, the kernel decides,
and the run pauses while a person must act. Alpha: before 1.0, a minor version may change the API.

**Two limits to know first:**

- **It runs one agent, not a crew.** Crews can work before and after that agent. See
  [One agent, not a crew](#one-agent-not-a-crew).
- **It can't be installed together with `mowa-openai-agents`.** CrewAI needs `openai` 2, and the OpenAI Agents SDK needs
  `openai` 3. Give each its own environment.

## Install

You need Python 3.11 to 3.13, and Node 22.13 or later for a local host.

```bash
pip install mowa-crewai
npm install -g @mowaos/mcp@0.15.3      # the host, as the command mowa-mcp
export CREWAI_TRACING_ENABLED=false    # else CrewAI may collect traces, payloads included
export CREWAI_DISABLE_TELEMETRY=true   # optional: no anonymous usage data to CrewAI
```

## Quickstart

A `Flow` with two steps: one agent drafts, and another works on the case. It uses the host's bundled example flow, in
which a person must approve a tool call before it runs. `llm` is any model CrewAI accepts that has native tool calling.

```python
from crewai import Agent
from crewai.flow.flow import Flow, listen, start
from mowa_adapter_core import Handoff, MowaClient, reference_of
from mowa_crewai import Mowa

# When must the agent stop and wait? Only you know this about your flow, so always set it.
HANDOFF = Handoff(states=["proposed", "blocked"], effects=["call_tool"])


async def main(llm, run_the_tool):
    serve = ["serve", "--example", "--db", "case.db"]
    async with MowaClient.stdio("mowa-mcp", serve, client_name="quickstart") as client:
        mowa = Mowa(client, HANDOFF)
        writer = Agent(role="Writer", goal="Write short questions", backstory="You are brief.", llm=llm)
        clerk = Agent(role="Clerk", goal="Work on the case", backstory="You are careful.", llm=llm)

        class Research(Flow):
            @start()
            async def draft(self):
                # Without MO·WA, so this could also be a whole crew.
                return (await writer.kickoff_async("Write one question to search the web for.")).raw

            @listen(draft)
            async def propose(self, question):
                # The application starts the case, so that a crash cannot start a second one.
                case = (await client.call("mowa_start_case", {})).case
                task = f"Search the web for: {question} Your case is {case.case_id}."
                # mowa.run takes the place of clerk.kickoff_async, and adds the MO·WA tools
                return await mowa.run(clerk, task, reference_of(case, HANDOFF))

        outcome = await Research().kickoff_async()

        done = set()  # keep this in your database: the action must run once per effect
        while request := outcome.paused:
            # Store outcome.reference and outcome.history here if the person may take a while.
            print("A person must act:", request["state"], request["waitingFor"], request["effects"])
            input("Press Enter when they have. ")
            for effect in request["effects"]:
                released = await client.effect_released(request["caseId"], effect["effectId"])
                if released and effect["effectId"] not in done:
                    done.add(effect["effectId"])
                    run_the_tool()
            # Resume: no new prompt, but the reference and the history from last time.
            outcome = await mowa.run(clerk, None, outcome.reference, history=outcome.history)
        return outcome.result.raw
```

The person acts on the host, in a terminal of their own, in the same folder. Each command asks them to type the case
id:

```bash
mowa-mcp act <caseId> APPROVE_CALL --as HUMAN --db case.db
mowa-mcp confirm <effectId> --db case.db
```

## One agent, not a crew

`mowa.run` takes one `Agent`, and refuses a `Crew`, a `Task` or a `Flow`. A crew cannot pause and resume safely:

- Started again, it doesn't know what it proposed before, and can record a step twice.
- After a time limit or a cancellation, it goes on in the background and can record more steps.
- Its delegation tool catches the pause and tells the manager that the coworker failed, so the manager carries on.

**What you can do instead:**

| You want | Do this |
| --- | --- |
| A crew that prepares the work | Run it first, and put its result in the prompt of `mowa.run` |
| A crew that works with the result | Run it when `outcome.paused` is empty |
| All of it in one program | Use the steps of a `Flow`, as in the quickstart. Await `kickoff_async` on the event loop on which you opened the client |
| MO·WA work inside an existing crew | Move it into an agent of its own, before or after the crew |

If a flow step can pause, let it return the outcome, and resume with `mowa.run`, not by starting the flow again.

## Good to know

- **Resuming approves nothing.** Whatever prompt you pass, the case is read again first. While a person still has to act,
  the model is not called and your prompt is not saved, so pass it again later.
- **Store `outcome.reference` and `outcome.history` together,** as JSON. The reference says what the model was last told.
  The next run uses it to tell the model what has happened since.
- **Always resume from the latest reference and history.** If you go back to before a proposal, the model is told what
  has happened since, but it can still make the same proposal again, even if a person rejected the first. The host
  accepts that as a new proposal, which needs its own decision. The same can happen after a crash that lost the latest
  state.
- **Never go back to before a proposal whose action has already run.** If a person approves the second proposal, the
  action runs again. Its `effectId` is new, so a check that an action runs once per effect doesn't stop it. If you
  can't rule this out, also check for something that identifies the action itself, such as the number of the invoice
  to pay.
- **Check `outcome.paused` before you use `outcome.result`.** At `max_iter`, CrewAI forces a final answer, and a tool with
  `result_as_answer` ends the run. Both can happen just after a proposal. Both fields are then set, and the answer was
  written without checking the case.
- **`human_input=True` is not a MO·WA approval.** CrewAI asks after the step was recorded, and passes whatever is typed to
  the model. The case still waits for a person at the host. The same goes for `tools_requiring_approval`.
- **Refused before the model is called:** `planning`, `checkpoint`, conversational agents, and models without native tool
  calling. Each could skip a check or repeat a step.
- **The model gets a short summary.** The full result goes only to `on_result`:
  `Mowa(client, HANDOFF, on_result=lambda tool, result: ...)`. If `on_result` raises, the run stops with
  `MowaOperatorError`.
- **Tracing:** CrewAI's traces hold payloads. If its tracing is on, `mowa.run` raises a `ValueError` before it calls the
  model. Set `CREWAI_TRACING_ENABLED=false`, and don't use `tracing=True` on the flow around it. To allow it instead, use
  `Mowa(..., trace_content=True)`. Tracing that you connect yourself, for example with OpenTelemetry, is not checked.
- **Console:** CrewAI prints tool calls, payloads included, even with `verbose=False`. `mowa.run` switches that off for
  its run. To see it, use `Mowa(..., console=True)`.
- **Telemetry:** by default, CrewAI sends anonymous usage data to its makers. This package doesn't change that. Set
  `CREWAI_DISABLE_TELEMETRY=true` to turn it off.
- **One proposal per message.** CrewAI runs the tool calls of one message at the same time, so only one proposal is sent.
  The model is told to read the case and decide again.
- **Your own tools run beside a proposal,** possibly before it. Put an action that needs approval behind
  `effect_released`, as above, and never give the agent an ungoverned tool that does the same thing.
- **If a run fails, is cancelled or reaches `max_execution_time`,** `Outcome.from_error(error)` gives the reference and
  history to go on with. They include the host's answer to a proposal that was under way. A tool of your own that is
  still running can't be stopped, but nothing follows it.
- **Problems that need an operator** (a lost write, broken facts, an unknown refusal, a case that is stuck) raise
  `MowaOperatorError`. Its `outcome` has the reference and history to go on with. Running again counts as the operator's
  decision to continue, and never repeats a write.
- **Gemini without a gateway:** give the model's version, for example `gemini/gemini-3.8-flash`. CrewAI reads from the
  number whether a model has tools, so `gemini-flash-latest` is refused. It also needs
  `pip install "crewai[google-genai]"`.
- **With `response_format`,** CrewAI calls the model once more if the final answer is not in that form. If that fails too,
  it tries again on the event loop, and nothing else in your program runs until it is done.
- **When the case has ended,** the model still gives a final answer, without the tools that write.
- **The history holds the whole conversation,** including `payloadJson`. If the agent has `memory`, CrewAI can also store
  its answers there.
- **Don't connect CrewAI's own MCP support to the MO·WA host.** It would skip the pause and the checks.
- **Not supported yet:** streaming, the synchronous `kickoff`, input files, and `from_checkpoint`.
- **CrewAI versions:** only 1.15.56 and later 1.15 releases are allowed, because stopping a run safely relies on details
  that CrewAI can change at any time. A weekly test tries the newest one.
- **Before production,** read the [threat notes](https://github.com/mowaos/mowa-adapters/blob/main/docs/threats.md).
