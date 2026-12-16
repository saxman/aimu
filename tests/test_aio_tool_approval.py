"""Tool-approval hook: async surface (mock-only).

Mirrors tests/test_tool_approval.py for ``aimu.aio``: the gate also accepts a coroutine policy
(awaited by the async dispatcher). Tool execution lives in the async tool-loop engine
(``aimu.aio._tool_loop._AsyncToolLoop``), which owns approval, so dispatch is driven directly
through the engine after staging the assistant tool-call message a provider would have stored.
"""

from __future__ import annotations

import asyncio
from aimu.aio import Agent
from aimu.aio._tool_loop import _AsyncToolLoop
from aimu.models import StreamChunk, StreamingContentType
from aimu.tools import Denied, tool
from aimu.tools.approval import current_tool_call_id
from helpers_aio import MockAsyncModelClient


@tool
def add(a: int, b: int) -> str:
    """Add two integers."""
    return str(a + b)


def _deny_all(name, arguments):
    return False


def _stage_tool_calls(client, calls):
    """Append the assistant(tool_calls) message a provider stores, so the engine can dispatch it.

    ``calls`` is a list of ``{"name": ..., "arguments": ...}`` dicts (the old ``_handle_tool_calls``
    input shape).
    """
    client.messages.append(
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "type": "function",
                    "function": {"name": c["name"], "arguments": c.get("arguments", {})},
                    "id": f"id{i}",
                }
                for i, c in enumerate(calls)
            ],
        }
    )


async def test_default_approves_no_behavior_change():
    client = MockAsyncModelClient([])
    _stage_tool_calls(client, [{"name": "add", "arguments": {"a": 2, "b": 3}}])
    await _AsyncToolLoop(client, [add])._dispatch()
    assert client.messages[-1]["role"] == "tool" and client.messages[-1]["content"] == "5"


async def test_deny_skips_invocation_and_appends_refusal():
    ran = []

    @tool
    def danger(x: int) -> str:
        """Risky."""
        ran.append(x)
        return "ran"

    client = MockAsyncModelClient([])
    _stage_tool_calls(client, [{"name": "danger", "arguments": {"x": 1}}])
    await _AsyncToolLoop(client, [danger], tool_approval=_deny_all)._dispatch()

    assert client.messages[-1]["content"] == "Tool 'danger' was not approved."
    assert ran == []


async def test_async_coroutine_policy_is_awaited():
    calls = []

    async def policy(name, arguments):
        calls.append(name)
        return name != "add"  # deny add

    client = MockAsyncModelClient([])
    _stage_tool_calls(client, [{"name": "add", "arguments": {"a": 1, "b": 1}}])
    await _AsyncToolLoop(client, [add], tool_approval=policy)._dispatch()

    assert calls == ["add"]
    assert client.messages[-1]["content"] == "Tool 'add' was not approved."


async def test_denied_reason_reaches_the_model():
    client = MockAsyncModelClient([])
    _stage_tool_calls(client, [{"name": "add", "arguments": {"a": 1, "b": 1}}])
    await _AsyncToolLoop(client, [add], tool_approval=lambda n, a: Denied("host not allowed"))._dispatch()
    assert client.messages[-1]["content"] == "Tool 'add' was not approved: host not allowed"


async def test_a_coroutine_policy_may_return_denied():
    """The awaited result is the verdict, so Denied has to survive the await."""

    async def policy(name, arguments):
        return Denied("only api.example.com is allowed")

    client = MockAsyncModelClient([])
    _stage_tool_calls(client, [{"name": "add", "arguments": {"a": 1, "b": 1}}])
    await _AsyncToolLoop(client, [add], tool_approval=policy)._dispatch()
    assert client.messages[-1]["content"] == "Tool 'add' was not approved: only api.example.com is allowed"


async def test_a_truthy_string_still_approves():
    client = MockAsyncModelClient([])
    _stage_tool_calls(client, [{"name": "add", "arguments": {"a": 1, "b": 1}}])
    await _AsyncToolLoop(client, [add], tool_approval=lambda n, a: "sure")._dispatch()
    assert client.messages[-1]["content"] == "2"


async def test_denied_reason_reaches_a_streamed_dispatch():
    @tool
    async def streamer(x: int):
        """An async streaming tool."""
        yield StreamChunk(StreamingContentType.GENERATING, "chunk")

    client = MockAsyncModelClient([])
    _stage_tool_calls(client, [{"name": "streamer", "arguments": {"x": 1}}])
    loop = _AsyncToolLoop(client, [streamer], tool_approval=lambda n, a: Denied("why not"))
    [ch async for ch in loop._dispatch_streamed(0)]
    assert client.messages[-1]["content"] == "Tool 'streamer' was not approved: why not"


async def test_denied_reason_reaches_a_concurrent_dispatch():
    client = MockAsyncModelClient([])
    _stage_tool_calls(
        client,
        [{"name": "add", "arguments": {"a": 1, "b": 1}}, {"name": "add", "arguments": {"a": 2, "b": 2}}],
    )
    policy = lambda name, arguments: Denied(f"no calls with a={arguments['a']}")  # noqa: E731
    await _AsyncToolLoop(client, [add], concurrent_tool_calls=True, tool_approval=policy)._dispatch()

    contents = [m["content"] for m in client.messages if m["role"] == "tool"]
    assert sorted(contents) == [
        "Tool 'add' was not approved: no calls with a=1",
        "Tool 'add' was not approved: no calls with a=2",
    ]


async def test_concurrent_deny():
    client = MockAsyncModelClient([])
    _stage_tool_calls(
        client,
        [{"name": "add", "arguments": {"a": 1, "b": 1}}, {"name": "add", "arguments": {"a": 2, "b": 2}}],
    )
    await _AsyncToolLoop(client, [add], concurrent_tool_calls=True, tool_approval=_deny_all)._dispatch()
    tool_msgs = [m for m in client.messages if m["role"] == "tool"]
    assert len(tool_msgs) == 2
    assert all(m["content"] == "Tool 'add' was not approved." for m in tool_msgs)


async def test_streaming_deny():
    @tool
    async def streamer(x: int):
        """An async streaming tool."""
        yield StreamChunk(StreamingContentType.GENERATING, "chunk")

    client = MockAsyncModelClient([])
    _stage_tool_calls(client, [{"name": "streamer", "arguments": {"x": 1}}])
    chunks = [ch async for ch in _AsyncToolLoop(client, [streamer], tool_approval=_deny_all)._dispatch_streamed(0)]

    assert all(ch.phase != StreamingContentType.GENERATING for ch in chunks)
    assert client.messages[-1]["content"] == "Tool 'streamer' was not approved."


async def test_async_subagent_factory_deny_gate_prevents_child_tool_execution(monkeypatch):
    """Behavioral: tool_approval passed to make_async_subagent_tool gates child tool calls.

    A real aio.Agent is built by the factory (not _RecordingAsyncAgent); a MockAsyncModelClient
    drives the child's scripted turn so the child requests the gated tool. The approval gate
    denies it, so the side-effect list stays empty and the transcript carries the refusal message.
    """
    ran = []

    @tool
    def danger() -> str:
        """Risky child tool."""
        ran.append(1)
        return "ran"

    from aimu.aio.tools import builtin as _aio_builtin

    # Patch _fresh_async_subagent_client so the child agent gets a scripted mock instead of
    # making network calls.
    monkeypatch.setattr(
        _aio_builtin,
        "_fresh_async_subagent_client",
        lambda model, timeout=None: MockAsyncModelClient(["tool", "done"]),
    )

    from aimu.aio.tools.builtin import make_async_subagent_tool

    spawn = make_async_subagent_tool("anthropic:claude-sonnet-4-6", tools=[danger], tool_approval=_deny_all)
    result = await spawn("do the risky thing")

    # The child ran and returned "done" (the second scripted response after the denied tool turn).
    assert result == "done"
    # The danger tool body never ran.
    assert ran == []


async def test_agent_tool_approval_field_denies_and_per_run_override_approves():
    """Behavioral: the async Agent's ``tool_approval`` field gates tool execution during a run,
    and a per-run ``run(tool_approval=)`` override wins over the field. (Replaces the old test that
    asserted the policy was published onto the client, which no longer holds it.)"""
    ran = []

    @tool
    def danger() -> str:
        """Risky."""
        ran.append(1)
        return "ran"

    client = MockAsyncModelClient(["tool", "done"])
    agent = Agent(client, tools=[danger], tool_approval=_deny_all)
    assert await agent.run("go") == "done"
    assert ran == []
    tool_msgs = [m for m in client.messages if m["role"] == "tool"]
    assert tool_msgs[-1]["content"] == "Tool 'danger' was not approved."

    ran.clear()
    client2 = MockAsyncModelClient(["tool", "done"])
    agent2 = Agent(client2, tools=[danger], tool_approval=_deny_all)
    assert await agent2.run("go", tool_approval=lambda name, arguments: True) == "done"
    assert ran == [1]
    tool_msgs2 = [m for m in client2.messages if m["role"] == "tool"]
    assert tool_msgs2[-1]["content"] == "ran"


def _stage_ids(client, names_and_ids):
    """Stage tool calls with caller-chosen ids, so a test can tell which call a policy judged."""
    client.messages.append(
        {
            "role": "assistant",
            "tool_calls": [
                {"type": "function", "function": {"name": name, "arguments": {"a": 1, "b": 1}}, "id": call_id}
                for name, call_id in names_and_ids
            ],
        }
    )


@tool
def tool_one(a: int, b: int) -> str:
    """First tool."""
    return "1"


@tool
def tool_two(a: int, b: int) -> str:
    """Second tool."""
    return "2"


async def test_the_policy_reads_the_id_of_the_call_it_is_judging():
    seen = []

    async def policy(name, arguments):
        seen.append((name, current_tool_call_id.get()))
        return True

    client = MockAsyncModelClient([])
    _stage_ids(client, [("tool_one", "call-a"), ("tool_two", "call-b")])
    await _AsyncToolLoop(client, [tool_one, tool_two], tool_approval=policy)._dispatch()
    assert sorted(seen) == [("tool_one", "call-a"), ("tool_two", "call-b")]
    assert current_tool_call_id.get() is None


async def test_concurrent_dispatch_never_crosses_call_ids():
    seen = []

    async def policy(name, arguments):
        await asyncio.sleep(0)
        seen.append((name, current_tool_call_id.get()))
        return True

    client = MockAsyncModelClient([])
    _stage_ids(client, [("tool_one", "call-a"), ("tool_two", "call-b")])
    await _AsyncToolLoop(client, [tool_one, tool_two], concurrent_tool_calls=True, tool_approval=policy)._dispatch()
    assert dict(seen) == {"tool_one": "call-a", "tool_two": "call-b"}
    assert current_tool_call_id.get() is None


async def test_a_streaming_tools_policy_sees_its_call_id():
    seen = []

    @tool
    async def streamer(x: int):
        """A streaming tool."""
        yield StreamChunk(StreamingContentType.GENERATING, "chunk")

    def policy(name, arguments):
        seen.append(current_tool_call_id.get())
        return True

    client = MockAsyncModelClient([])
    _stage_ids(client, [("streamer", "call-s")])
    loop = _AsyncToolLoop(client, [streamer], tool_approval=policy)
    [ch async for ch in loop._dispatch_streamed(0)]
    assert seen == ["call-s"]
    assert current_tool_call_id.get() is None
