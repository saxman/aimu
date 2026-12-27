# Spawn sub-agents

`make_subagent_tool` gives an agent a `spawn_subagent` tool: at runtime the LLM decides to delegate an independent subtask to a **fresh sub-agent with its own isolated context**, and can spawn several to run **in parallel**. This is AIMU's answer to the dynamic sub-agent pattern (as in Claude Code's `Task` tool).

It is the *dynamic complement* to [`OrchestratorAgent`](build-orchestrator.md): an orchestrator dispatches to a **fixed roster** of workers you wire up in Python; `spawn_subagent` hands the LLM one tool and lets it decide **how many** sub-agents to spawn and with what tasks. Both reduce to `subagent.run(task)` under the hood; the difference is who decides the roster.

## Generic sub-agents

Pass a model (enum, `"provider:model_id"` string, or a client to clone from). Each spawn builds a fresh `ModelClient` with its own message history, so concurrent spawns share no state.

```python
import aimu
from aimu.agents import Agent
from aimu.tools.builtin import make_subagent_tool, web

spawn = make_subagent_tool("anthropic:claude-sonnet-4-6", tools=web)

agent = Agent(
    aimu.client("anthropic:claude-sonnet-4-6"),
    "Break the request into independent subtasks and spawn a sub-agent for each, then synthesize.",
    tools=[spawn],
    concurrent_tool_calls=True,   # see "Run them in parallel" below
)
print(agent.run("Compare GDP growth of France, Japan, and Brazil since 2019."))
```

The tool the model sees is `spawn_subagent(task: str) -> str`. Give each sub-agent a complete, self-contained task. It has no view of the parent conversation.

## Typed sub-agents (a registry of specialists)

Pass `agent_types` to switch the tool to `spawn_subagent(agent_type, task)`, mirroring Claude Code's `subagent_type` + `prompt`. Each entry is a dict with `system_message` and optional `tools` / `model` / `thinking` (see [Control thinking effort](control-thinking.md)) / `generate_kwargs` / `max_iterations`: those six keys and no others.

**A spec describes the worker; a hook into the worker's loop goes through `build_agent`.** `system_message` is required and the other five keys are read with `.get()`; `tools` holds callables, which is the reason a spec exists. Compaction, an inbox, an approval gate, and tool groups are live objects that hook into the worker's loop, so they are not spec keys. A roster-wide one stays on the factory (`compaction=`, `inbox=`, `tool_approval=`), and a per-type one is set by [building the agent yourself](#build-each-worker-yourself). Compaction itself is unchanged: `Agent(compaction=)`, `Agent.run(compaction=)`, the factory's `compaction=`, and `aimu.context.compaction` all remain. A spec that names one of the four removed keys raises as an unknown key, with a pointer to `build_agent`. Without a builder a spawned worker gets no [tool groups](defer-tools.md), since there is no factory-level `tool_groups`.

`generate_kwargs` is a dict assigned to the spawned client's `default_generate_kwargs`, so one specialist can run at a cold temperature while another runs at a long context window; like `thinking` and unlike `model`, an omitted `generate_kwargs` inherits nothing, since there is no factory-level generation tier to fall back to. `max_iterations` is that specialist's tool-loop cap, and it goes the other way: like `model` and unlike the two keys above, an omitted `max_iterations` falls back to the one this factory was built with, so a roster can share a default and let a single search-heavy specialist run longer. The factory's `inbox=` is an [`Inbox`](../reference/api/agents.md) source of mid-run messages, `aimu.agents.inbox.Inbox`; a nested spawn (`max_depth > 1`) carries the same source to a grandchild it spawns in turn, and each spawned agent opens its own reader over it, under its own run name (`subagent-<agent_type>`), which is the argument `reader(agent)` receives: one mailbox can serve a whole roster and still be routed to one worker. The factory's `tool_approval=` is the [approval gate](gate-tool-calls.md) every spawned worker inherits, and a nested spawn tool keeps it. The available type names are listed in the tool description, so the model knows the menu.

```python
spawn = make_subagent_tool(
    "anthropic:claude-sonnet-4-6",
    agent_types={
        "researcher": {"system_message": "Research the topic and cite sources.", "tools": web},
        "writer":     {"system_message": "Write clear, concise prose.", "tools": []},
    },
)
agent = Agent(client, "Delegate to researcher then writer.", tools=[spawn], concurrent_tool_calls=True)
```

An unknown `agent_type` is returned to the model as a tool result, so it can self-correct. Programmer errors (`max_depth < 1`, an empty `agent_types`, a type missing `system_message`, a spec carrying a key outside the six above, a `max_iterations` that is not an int >= 1, a factory `compaction` that is not callable, an `inbox=` that is not an `Inbox`, a `timeout` that is not a positive number, or a `build_agent` that is not callable or comes with arguments it would ignore) raise `ValueError` at `make_subagent_tool(...)` call time.

The spec key set is closed because an ignored key looks the same as an applied one: a misspelled `thinkng` or a hopeful `temperature` would leave the spawned agent at its default with nothing raised anywhere. Note the split in who is expected to recover: a bad *spec key* is the programmer's mistake and raises, while a bad *`agent_type`* is the model's and comes back as a tool result it can retry from.

## Build each worker yourself

When a worker needs something a spec has no key for (a different gate or inbox per type, tool groups, an `Agent` subclass such as `SkillAgent`), pass `build_agent`, a `(agent_type, client) -> Agent` called once per spawn. AIMU still builds the client, from the spec's `model` and `generate_kwargs`, and still runs the returned agent the same way it runs its own worker (run ids, round-cap note, overflow handling). The full contract, including which other arguments must stay at their defaults, is in the [`make_subagent_tool` docstring](../reference/api/tools.md). These parts of it fail silently:

- **Return a new agent on every call.** A builder that caches one `Agent` per type hands two concurrent spawns of that type the same client and the same history, which is the sharing a spawn exists to avoid.
- **The agent's `name` is the run's identity.** It becomes the run id (`new_run_id(agent.name)`), the observer's `spawn_id`, and the label the inbox reader opens under. AIMU names its own workers `subagent-<agent_type>`, and the examples here do the same so a host sees the same ids either way.
- **Which sink the run reports to.** The factory's `events=` wins when set; otherwise the run reports to a sink you set on the built agent (`Agent(events=...)`).

A builder builds every type, so a roster cannot mix built and plain types. Build the plain ones from their own spec data inside the builder, or use two spawn tools with different `tool_name`s.

```python
ROSTER = {
    "researcher": {"system_message": "Research the topic and cite sources."},
    "writer": {"system_message": "Write clear, concise prose."},
}


def build_agent(agent_type, client):
    spec = ROSTER[agent_type]
    return Agent(
        client,
        spec["system_message"],
        name=f"subagent-{agent_type}",
        tools=web if agent_type == "researcher" else [],
        tool_approval=gate if agent_type == "researcher" else None,
        inbox=None if agent_type == "writer" else inbox,
    )


spawn = make_subagent_tool("anthropic:claude-sonnet-4-6", agent_types=ROSTER, build_agent=build_agent)
```

With a builder a spec may carry only `system_message`, `model`, and `generate_kwargs`, and the `system_message` only labels the tool's menu: the builder applies the persona and the tools itself, as above.

## Run them in parallel

Parallelism is free and rides the existing `concurrent_tool_calls` machinery: give the **parent** `Agent` `concurrent_tool_calls=True`, and when the model emits several `spawn_subagent` calls in one turn they run concurrently (`ThreadPoolExecutor` on the sync surface, `asyncio.TaskGroup` on `aio`).

Caveats:

- Concurrent spawns overlap only for **cloud** models (each sub-agent makes independent network requests). A single **local** model serializes on the GIL/CUDA, and concurrent in-process client construction touches the shared weight cache; warm it once or spawn serially for HuggingFace/LlamaCpp.
- Provider rate limits are the practical ceiling (same as `Parallel` / `ResearchReportAgent`).
- A `deps` object shared across concurrent spawns must be thread-safe/async-safe.

## When a sub-agent runs out of context

A sub-agent starts from the task string alone, so what fills its window is the output of the tools *it* called.

**Give a long-running worker a compaction** and every request a spawned agent sends is compacted, the same way [`Agent(compaction=...)`](manage-context.md) does: the worker's own history stays whole, and only what each of its requests carries is compacted. The parent's requests are never touched; this reaches the child's only.

```python
from aimu.context import compaction
from aimu.tools.builtin import make_subagent_tool, web

spawn = make_subagent_tool(
    "anthropic:claude-sonnet-4-6",
    tools=web,
    compaction=compaction.chain(compaction.mask(100_000), compaction.trim(100_000)),
)
```

The mask replaces the worker's oldest page fetches with notes first, keeping the calls; the trim drops whole messages only if that is not enough. Each spawned worker is an `Agent` with that compaction, so it carries `get_message` and can read a masked page back from its own history, which exists nowhere else. The worker's task is the first message after its system prompt, so both strategies' default `keep_first=1` keeps it however much is compacted. Before that default, the task was the first message dropped, and a worker carried on without knowing what it had been asked.

That bounds growth **spread over many rounds**, which is the common shape. It cannot save a worker from a *single* tool result too large for the window: `trim_messages` will not drop the most recent group without orphaning the call it answers, so a tool that can return megabytes has to cap itself. The built-in `get_web_content` and `read_file` both cap what one call returns for this reason. Their `offset` is a separate thing and does not help here: it lets a model read past the cap deliberately, so a tool's own advice about paging is what has to stay accurate about cost.

**A child that overflows anyway comes back as a tool result, not an exception**, and the result names the sub-agent's own window as the one that filled. Every provider composes `ContextOverflowError` for whoever built the client, so the message ends "shorten the conversation, advertise fewer tools, or compact history first". Uncaught, the tool loop hands that to the **parent** model verbatim as ``Tool 'spawn_subagent' raised an error: ...``, where "the conversation" reads as the parent's own. A delegating assistant that read it that way told its user the conversation had grown too long to spawn another worker and stopped delegating, while the real cause was one oversized tool result inside one child. The provider's sentence is still included as evidence, and explicitly disclaimed.

Only `ContextOverflowError` is converted. Any other failure inside a spawn still propagates to the caller. With an `observer` attached (async, see below), the observer's `finished` callback still receives the exception, so a front end's spawn card is still marked failed: display keeps the error, and only the model gets the explanation.

**A child that runs out of rounds says so, and so does the tool.** When a worker reaches its `max_iterations` still wanting tools, its loop makes one tools-disabled wrap-up call, and the default wrap-up prompt asks it to name the parts of the task it did not finish, keeping "checked and found nothing" apart from "never reached". The answer that comes back still reads like any other, and the parent model sees only that text, so the spawn tool puts a note in front of it naming the cap:

```text
[The sub-agent 'researcher' reached its tool-use limit of 25 rounds before it finished, and wrote the
answer below without further tool calls. Treat it as possibly incomplete, and check it for parts of the
task it says it did not reach.]
```

The tool learns how the worker ended from the worker's own `RunFinished` (`ended_by == "wrap_up"`), the same record a host's event sink sees. A worker that answered on its own comes back unchanged. As with an overflow, the note is for the model only: an `observer`'s `finished` callback receives the worker's own text.

**An answer cut off at the output limit is marked the same way.** A worker that runs into `max_tokens` partway through its answer has no chance to say so, and the loop counts the partial text as an answer, so the tool puts `[The sub-agent 'researcher' ran out of output tokens while writing the answer below, so its end is missing. ...]` in front of it.

## Bound recursion with `max_depth`

`max_depth` (default `1`) counts the caller's agent as level 1, so by default spawned sub-agents get **no** spawn tool of their own, a safe anti-fan-out default. Raise it to let sub-agents spawn their own:

```python
spawn = make_subagent_tool(model, max_depth=2)   # sub-agents may spawn one more level, no deeper
```

`max_depth` cannot be combined with `build_agent`, since AIMU does not construct the agent that would carry the nested tool. To nest with a builder, give the agent you build its own spawn tool. A tool you build yourself inherits neither `observer=` nor `events=`, so pass them explicitly.

The nested tool is rebuilt with a decremented depth, so recursion always terminates.

## Bound a stalled request with `timeout`

A spawn builds its own client, so a timeout set on the parent's client does not reach the worker. Pass the factory's `timeout` (seconds) and every client a spawn builds gets it as the provider's `timeout`:

```python
spawn = make_subagent_tool(model, timeout=600)
```

`None`, the default, leaves each provider's own: 600 seconds for the OpenAI and Anthropic SDKs (and the OpenAI-compatible servers and Gemini, which use the OpenAI SDK), and **no timeout at all for Ollama**, where a stalled server holds the spawn, and the parent's turn with it, indefinitely. The timeout is applied to each read, so on a streamed run it bounds a silence, not the whole answer; size it for a local model's cold start and a long prompt's prefill. It applies with `build_agent` too (the client the builder receives carries it), a nested spawn tool keeps it, and an in-process client (HuggingFace, LlamaCpp) is never given one, since it makes no request to time out.

## Gate a sub-agent's tools

`tool_approval` forwards an approval gate to every spawned sub-agent (and, with `max_depth > 1`, to the sub-agents they spawn). It is the same hook `Agent` accepts: a callable `(name, arguments) -> bool | Denied` (may be a coroutine) run before each tool call; returning `False` skips the call and feeds the model a refusal, and returning `Denied(reason)` does the same while telling the model why (useful here, since a sub-agent refused without a reason will often just try again). Use it so a delegated sub-agent does not run a sensitive tool unattended:

```python
from aimu.tools.builtin import make_subagent_tool, web, compute

def approve(name, arguments):
    return name not in ("execute_python", "run_command")   # let sub-agents look things up, not run code or a shell unattended

spawn = make_subagent_tool("anthropic:claude-sonnet-4-6", tools=[*web, *compute], tool_approval=approve)
```

Without `tool_approval` a sub-agent runs its tools unattended (the default `approve_all`). See [Gate tool calls](gate-tool-calls.md) for the gate contract.

## Async

`aimu.aio.tools.builtin.make_async_subagent_tool` has the identical surface and produces an `async def` tool that builds an `aio.Agent` per spawn:

```python
from aimu import aio
from aimu.aio.tools.builtin import make_async_subagent_tool

spawn = make_async_subagent_tool("anthropic:claude-sonnet-4-6")
agent = aio.Agent(aio.client("anthropic:claude-sonnet-4-6"), tools=[spawn], concurrent_tool_calls=True)
print(await agent.run("Fan out three independent lookups and combine them."))
```

In-process providers (HuggingFace, LlamaCpp) can't be constructed from an enum on the async surface, so each spawn wraps a **fresh** sync client (fresh preserves isolation; the process weight cache prevents reloading weights).

## Watching a sub-agent work

`make_async_subagent_tool` accepts an `observer` that gets a live report of what each spawn is doing, without turning `spawn_subagent` itself into a streaming tool (so `concurrent_tool_calls` still lets several spawns overlap). Implement the three methods of `SubagentObserver`:

```python
from aimu.aio.tools.builtin import make_async_subagent_tool


class PrintingObserver:  # structurally satisfies SubagentObserver; no inheritance required
    async def spawned(self, spawn_id, agent_type, task):
        print(f"[{spawn_id}] started ({agent_type}): {task}")

    async def chunk(self, spawn_id, chunk):
        print(f"[{spawn_id}] {chunk.phase}: {chunk.content}")

    async def finished(self, spawn_id, result, error):
        print(f"[{spawn_id}] done: {error or result}")


spawn = make_async_subagent_tool("anthropic:claude-sonnet-4-6", observer=PrintingObserver())
```

`spawn_id` is stable across all three callbacks for one spawn and unique per spawn, so a front end can key a display panel per sub-agent even when several run concurrently. `finished` always fires, including on cancellation, with whatever text had accumulated and the exception (if any) that ended the run. An observer is display-only: if a callback raises, the failure is logged and swallowed, and that holds for a callback whose signature no longer matches as much as for one that raises in its body. Nested spawns (`max_depth > 1`) inherit the same observer automatically.

Attaching an observer is not purely additive, though: an observed spawn runs the child through the provider's **streaming** request path, where an unobserved spawn uses the non-streaming one. The returned answer is the same either way (the accumulator resets on each loop iteration, so it holds only the final answer), but any provider behavior that differs between its two request paths applies to observed spawns.

## Tracing a spawn

Every event of a child run carries its own `run_id` and a `parent_run_id` naming the run that spawned it, so a host reading an event sink can rebuild the delegation tree even when several children of one type run at once. A spawn tool learns its caller's run from `ToolContext.run_id`; a spawn called directly, with no context, has no parent. On the async surface the observer's `spawn_id` is that same `run_id` (`subagent-<type>-<8 hex>` on the typed shape, `subagent-<8 hex>` on the generic one, when the agent is named `subagent-<type>` or `subagent` as AIMU names its own workers; a builder that names its agent otherwise gets that name in the id, since the run id is built from `agent.name`), so a host keyed on `spawn_id` reads the same value off every event of the child's run.

## When to use this vs `OrchestratorAgent`

- **`OrchestratorAgent`**: you know the specialist roster up front and want named, hand-wired workers (possibly workflows or remote agents). See [Build an orchestrator](build-orchestrator.md).
- **`make_subagent_tool`**: the model should decide the fan-out at runtime: how many sub-agents, what each one does. Typed mode still lets you constrain *which kinds* of specialist it may spawn.

Streaming a spawned sub-agent's tokens through the parent stream is intentionally **not** supported: it would disable the concurrent-dispatch path and interleave concurrent sub-agents' output. `spawn_subagent` returns the sub-agent's final answer; use `observer=` (async only, see above) to watch a spawn's progress without that interleaving.

## See also

- [Build an orchestrator](build-orchestrator.md): the static-roster counterpart
- [Give a running agent an inbox](use-an-inbox.md): the `inbox=` argument and `build_agent` for a per-type one, including
  the `subagent-<agent_type>` name each spawned run opens its reader under
- The `--method spawn` variant in [`examples/news-summarizer`](https://github.com/saxman/aimu/blob/main/examples/news-summarizer/news_summarizer.py)
- [`aimu.tools.builtin.make_subagent_tool`](../reference/api/tools.md)
