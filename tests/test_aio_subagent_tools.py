"""Mock-only unit tests for make_async_subagent_tool (async).

No provider/backend/weights: the async ``Agent`` and the fresh-client builder are patched with
recording fakes. Mirrors tests/test_subagent_tools.py.
"""

from __future__ import annotations

import asyncio
import logging
import time

import pytest

from aimu.aio.agent import Agent as _RealAsyncAgent
from aimu.aio.tools import builtin as _aio_builtin
from aimu.aio.tools.builtin import make_async_subagent_tool
from aimu.models import ContextOverflowError, ModelNotInstalledError, OllamaModel, StreamChunk, StreamingContentType
from aimu.tools import ToolGroup
from aimu.tools.context import ToolContext

# Capture the real fresh-client builder and Agent before the autouse fixture patches the module
# attributes, so a test can restore either one and exercise the genuine, unfaked behavior.
_REAL_FRESH_CLIENT = _aio_builtin._fresh_async_subagent_client


class _FakeAsyncClient:
    instances: list = []

    def __init__(self, model):
        self.model = model
        self.messages: list = []
        # Mirrors a real client, whose default_generate_kwargs starts empty, so a test can assert that
        # a spec omitting the key leaves it untouched rather than that the attribute is missing.
        self.default_generate_kwargs: dict = {}
        _FakeAsyncClient.instances.append(self)


class _RecordingAsyncAgent:
    instances: list = []

    def __init__(
        self,
        model_client,
        system_message=None,
        name=None,
        tools=None,
        max_iterations=10,
        concurrent_tool_calls=False,
        deps=None,
        tool_approval=None,
        thinking=None,
        events=None,
        compaction=None,
        inbox=None,
        tool_groups=None,
    ):
        self.model_client = model_client
        self.system_message = system_message
        self.name = name
        self.tools = list(tools or [])
        self.max_iterations = max_iterations
        self.concurrent_tool_calls = concurrent_tool_calls
        self.deps = deps
        self.tool_approval = tool_approval
        self.thinking = thinking
        self.events = events
        self.compaction = compaction
        self.inbox = inbox
        self.tool_groups = list(tool_groups or [])
        self.enter = None
        self.exit = None
        _RecordingAsyncAgent.instances.append(self)

    # Chunks a streamed run yields, set per test. Empty means "yield nothing".
    chunks: list = []

    async def run(self, task, *args, **kwargs):
        self.run_kwargs = kwargs
        self.enter = time.perf_counter()
        if kwargs.get("stream"):
            return self._streamed(task)
        await asyncio.sleep(0.2)
        self.exit = time.perf_counter()
        return f"[{self.name}] answered: {task}"

    async def _streamed(self, task):
        for chunk in type(self).chunks:
            yield chunk
        self.exit = time.perf_counter()


def _fake_fresh_client(model):
    return _FakeAsyncClient(model)


@pytest.fixture(autouse=True)
def patch_async_agent_and_client(monkeypatch):
    _FakeAsyncClient.instances = []
    _RecordingAsyncAgent.instances = []
    _RecordingAsyncAgent.chunks = []
    monkeypatch.setattr("aimu.aio.agent.Agent", _RecordingAsyncAgent)
    monkeypatch.setattr("aimu.aio.tools.builtin._fresh_async_subagent_client", _fake_fresh_client)
    yield


MODEL = "anthropic:claude-sonnet-4-6"
TYPES = {
    "researcher": {"system_message": "Research the topic thoroughly and cite sources."},
    "writer": {"system_message": "Write clear, concise prose."},
}


def _tool_names(tools):
    return {getattr(t, "__tool_spec__", {}).get("function", {}).get("name") for t in tools}


# ---------------------------------------------------------------------------
# Spec shape
# ---------------------------------------------------------------------------


def test_async_spec_shape():
    spawn = make_async_subagent_tool(MODEL)
    fn = spawn.__tool_spec__["function"]
    assert fn["name"] == "spawn_subagent"
    assert set(fn["parameters"]["properties"]) == {"task"}
    assert spawn.__tool_is_async__ is True
    assert spawn.__tool_is_streaming__ is False


def test_async_typed_spec_menu():
    spawn = make_async_subagent_tool(MODEL, agent_types=TYPES)
    fn = spawn.__tool_spec__["function"]
    assert set(fn["parameters"]["properties"]) == {"agent_type", "task"}
    assert "researcher" in fn["description"] and "writer" in fn["description"]


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------


async def test_generic_dispatch_awaits_isolated_agent():
    spawn = make_async_subagent_tool(MODEL, system_message="Do the thing.")
    result = await spawn("summarize X")
    assert result == "[subagent] answered: summarize X"
    agent = _RecordingAsyncAgent.instances[-1]
    assert agent.system_message == "Do the thing."
    assert agent.model_client.model == MODEL


async def test_typed_dispatch_uses_type_system_message():
    spawn = make_async_subagent_tool(MODEL, agent_types=TYPES)
    await spawn("writer", "draft an intro")
    agent = _RecordingAsyncAgent.instances[-1]
    assert agent.system_message == "Write clear, concise prose."
    assert agent.name == "subagent-writer"


async def test_unknown_agent_type_returns_message_not_raise():
    spawn = make_async_subagent_tool(MODEL, agent_types=TYPES)
    result = await spawn("nope", "task")
    assert "Unknown agent_type" in result
    assert not _RecordingAsyncAgent.instances


async def test_each_call_creates_an_independent_client():
    spawn = make_async_subagent_tool(MODEL)
    await spawn("t1")
    await spawn("t2")
    assert len(_FakeAsyncClient.instances) == 2
    assert _FakeAsyncClient.instances[0] is not _FakeAsyncClient.instances[1]


# ---------------------------------------------------------------------------
# Depth guard
# ---------------------------------------------------------------------------


async def test_depth_1_child_gets_no_spawn_tool():
    spawn = make_async_subagent_tool(MODEL, max_depth=1)
    await spawn("task")
    agent = _RecordingAsyncAgent.instances[0]
    assert "spawn_subagent" not in _tool_names(agent.tools)


async def test_depth_2_child_gets_a_terminating_spawn_tool():
    spawn = make_async_subagent_tool(MODEL, max_depth=2)
    await spawn("task")
    child = _RecordingAsyncAgent.instances[0]
    child_spawn = next(t for t in child.tools if t.__tool_spec__["function"]["name"] == "spawn_subagent")
    assert child_spawn.__tool_is_async__ is True
    await child_spawn("nested")
    grandchild = _RecordingAsyncAgent.instances[-1]
    assert "spawn_subagent" not in _tool_names(grandchild.tools)


# ---------------------------------------------------------------------------
# Factory-time validation
# ---------------------------------------------------------------------------


def test_max_depth_below_one_raises():
    with pytest.raises(ValueError, match="max_depth"):
        make_async_subagent_tool(MODEL, max_depth=0)


def test_agent_type_missing_system_message_raises():
    with pytest.raises(ValueError, match="system_message"):
        make_async_subagent_tool(MODEL, agent_types={"bad": {}})


def test_agent_type_with_an_unknown_key_raises():
    """Both twins share one validator, so this pins that the async factory calls it too."""
    with pytest.raises(ValueError, match="thinkng"):
        make_async_subagent_tool(MODEL, agent_types={"bad": {"system_message": "S.", "thinkng": "high"}})


# ---------------------------------------------------------------------------
# Parallel overlap under asyncio.TaskGroup
# ---------------------------------------------------------------------------


async def test_concurrent_dispatch_overlaps_spawns():
    from aimu.aio._tool_loop import _AsyncToolLoop

    spawn = make_async_subagent_tool(MODEL)

    class _Client:
        def __init__(self):
            self.messages = [
                {"role": "user", "content": "go"},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "type": "function",
                            "function": {"name": "spawn_subagent", "arguments": {"task": "A"}},
                            "id": "c1",
                        },
                        {
                            "type": "function",
                            "function": {"name": "spawn_subagent", "arguments": {"task": "B"}},
                            "id": "c2",
                        },
                    ],
                },
            ]

        def _append_message(self, message):
            from aimu.models._internal.chat_state import _ChatStateMixin

            _ChatStateMixin._append_message(self, message)

    client = _Client()
    loop = _AsyncToolLoop(client, [spawn], concurrent_tool_calls=True)
    await loop._dispatch()

    assert len(_RecordingAsyncAgent.instances) == 2
    a, b = _RecordingAsyncAgent.instances
    assert max(a.enter, b.enter) < min(a.exit, b.exit)
    assert len([m for m in client.messages if m.get("role") == "tool"]) == 2


# ---------------------------------------------------------------------------
# _fresh_async_subagent_client: cloud vs in-process wrapping branch
# ---------------------------------------------------------------------------


def test_fresh_client_cloud_constructs_directly(monkeypatch):
    calls = {}
    monkeypatch.setattr(_aio_builtin, "_is_in_process_model", lambda m: False)
    monkeypatch.setattr("aimu.aio._model_client.AsyncModelClient", lambda m: calls.setdefault("arg", m))

    sentinel = object()
    _REAL_FRESH_CLIENT(sentinel)
    assert calls["arg"] is sentinel  # constructed directly from the model


def test_fresh_client_in_process_wraps_sync(monkeypatch):
    import aimu

    sync_sentinel = object()
    seen = {}
    monkeypatch.setattr(_aio_builtin, "_is_in_process_model", lambda m: True)
    monkeypatch.setattr(aimu, "client", lambda m: sync_sentinel)
    monkeypatch.setattr("aimu.aio._model_client.AsyncModelClient", lambda c: seen.setdefault("wrapped", c))

    _REAL_FRESH_CLIENT(object())
    assert seen["wrapped"] is sync_sentinel  # wrapped a fresh sync client


# ---------------------------------------------------------------------------
# tool_approval forwarding
# ---------------------------------------------------------------------------


async def test_tool_approval_forwarded_to_child_agent():
    gate = lambda name, args: False  # noqa: E731

    spawn = make_async_subagent_tool(MODEL, tool_approval=gate)
    await spawn("some task")

    agent = _RecordingAsyncAgent.instances[0]
    assert agent.tool_approval is gate


async def test_tool_approval_forwarded_through_recursive_depth():
    gate = lambda name, args: False  # noqa: E731

    spawn = make_async_subagent_tool(MODEL, max_depth=2, tool_approval=gate)
    await spawn("task")

    child = _RecordingAsyncAgent.instances[0]
    assert child.tool_approval is gate

    child_spawn = next(t for t in child.tools if t.__tool_spec__["function"]["name"] == "spawn_subagent")
    await child_spawn("nested task")
    grandchild = _RecordingAsyncAgent.instances[-1]
    assert grandchild.tool_approval is gate


async def test_no_tool_approval_defaults_to_none():
    spawn = make_async_subagent_tool(MODEL)
    await spawn("task")

    agent = _RecordingAsyncAgent.instances[0]
    assert agent.tool_approval is None


# ---------------------------------------------------------------------------
# Observer
# ---------------------------------------------------------------------------


class _RecordingObserver:
    """Records the callback sequence so a test can assert order and payloads."""

    def __init__(self, fail_on: str = ""):
        self.events: list[tuple] = []
        self._fail_on = fail_on

    async def spawned(self, spawn_id, agent_type, task):
        self.events.append(("spawned", spawn_id, agent_type, task))
        if self._fail_on == "spawned":
            raise RuntimeError("observer is broken")

    async def chunk(self, spawn_id, chunk):
        self.events.append(("chunk", spawn_id, chunk.phase, chunk.content))

    async def finished(self, spawn_id, result, error):
        self.events.append(("finished", spawn_id, result, error))


def _text(content, iteration=0):
    return StreamChunk(StreamingContentType.GENERATING, content, iteration=iteration)


async def test_observer_sees_spawn_chunks_and_completion():
    _RecordingAsyncAgent.chunks = [
        StreamChunk(StreamingContentType.THINKING, "let me think"),
        _text("the "),
        _text("answer"),
    ]
    observer = _RecordingObserver()
    spawn = make_async_subagent_tool(MODEL, agent_types=TYPES, observer=observer)
    result = await spawn("researcher", "find X")
    assert result == "the answer"
    kinds = [event[0] for event in observer.events]
    assert kinds == ["spawned", "chunk", "chunk", "chunk", "finished"]
    spawn_id = observer.events[0][1]
    assert spawn_id.startswith("subagent-researcher-")
    assert observer.events[0][2:] == ("researcher", "find X")
    assert all(event[1] == spawn_id for event in observer.events)
    assert observer.events[-1][2:] == ("the answer", None)


async def test_generated_text_resets_on_each_loop_iteration():
    """The tool's return value is the FINAL answer, not every intermediate tools-only response."""
    _RecordingAsyncAgent.chunks = [_text("first pass", 0), _text("final answer", 1)]
    observer = _RecordingObserver()
    spawn = make_async_subagent_tool(MODEL, agent_types=TYPES, observer=observer)
    assert await spawn("researcher", "find X") == "final answer"
    assert observer.events[-1][2] == "final answer"


async def test_spawn_ids_are_unique_per_call():
    observer = _RecordingObserver()
    spawn = make_async_subagent_tool(MODEL, agent_types=TYPES, observer=observer)
    await spawn("researcher", "a")
    await spawn("researcher", "b")
    ids = {event[1] for event in observer.events}
    assert len(ids) == 2


async def test_observer_is_told_when_the_child_fails_and_the_error_propagates(monkeypatch):
    class _FailingAgent(_RecordingAsyncAgent):
        async def run(self, task, *args, **kwargs):
            raise ValueError("child exploded")

    monkeypatch.setattr("aimu.aio.agent.Agent", _FailingAgent)
    observer = _RecordingObserver()
    spawn = make_async_subagent_tool(MODEL, agent_types=TYPES, observer=observer)
    with pytest.raises(ValueError, match="child exploded"):
        await spawn("researcher", "find X")
    kind, _spawn_id, result, error = observer.events[-1]
    assert kind == "finished"
    assert result == ""
    assert isinstance(error, ValueError)


async def test_observer_is_told_when_the_spawn_is_cancelled(monkeypatch):
    class _HangingAgent(_RecordingAsyncAgent):
        async def run(self, task, *args, **kwargs):
            async def _gen():
                yield _text("partial")
                await asyncio.sleep(60)

            return _gen()

    monkeypatch.setattr("aimu.aio.agent.Agent", _HangingAgent)
    observer = _RecordingObserver()
    spawn = make_async_subagent_tool(MODEL, agent_types=TYPES, observer=observer)
    task = asyncio.create_task(spawn("researcher", "find X"))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    kind, _spawn_id, result, error = observer.events[-1]
    assert kind == "finished"
    assert result == "partial"  # whatever accumulated before the cancellation
    assert isinstance(error, asyncio.CancelledError)


async def test_a_broken_observer_does_not_break_the_spawn():
    _RecordingAsyncAgent.chunks = [_text("answer")]
    observer = _RecordingObserver(fail_on="spawned")
    spawn = make_async_subagent_tool(MODEL, agent_types=TYPES, observer=observer)
    assert await spawn("researcher", "find X") == "answer"


async def test_an_observer_with_a_wrong_signature_does_not_break_the_spawn():
    """Seam drift: an observer written against a different parameter list raises while the call is
    being *built*, not while it is awaited, so the guard has to cover the call itself."""

    class _StaleObserver(_RecordingObserver):
        async def spawned(self, spawn_id):  # the real seam passes agent_type and task too
            raise AssertionError("unreachable: the call itself raises TypeError")  # pragma: no cover

    _RecordingAsyncAgent.chunks = [_text("answer")]
    observer = _StaleObserver()
    spawn = make_async_subagent_tool(MODEL, agent_types=TYPES, observer=observer)

    assert await spawn("researcher", "find X") == "answer"
    # The remaining callbacks still fire: one broken hook must not silence the rest of the report.
    assert [event[0] for event in observer.events] == ["chunk", "finished"]


async def test_a_partial_observer_missing_callbacks_does_not_break_the_spawn():
    """Structural (duck-typed) satisfaction of SubagentObserver means implementing only one callback
    is realistic input, not misuse -- the missing ones must not raise AttributeError."""

    class _ChunkOnlyObserver:
        def __init__(self):
            self.events: list[tuple] = []

        async def chunk(self, spawn_id, chunk):
            self.events.append(("chunk", spawn_id, chunk.content))

    _RecordingAsyncAgent.chunks = [_text("answer")]
    observer = _ChunkOnlyObserver()
    spawn = make_async_subagent_tool(MODEL, agent_types=TYPES, observer=observer)

    assert await spawn("researcher", "find X") == "answer"
    assert [event[0] for event in observer.events] == ["chunk"]


async def test_no_observer_keeps_the_non_streaming_path():
    _RecordingAsyncAgent.chunks = [_text("streamed")]
    spawn = make_async_subagent_tool(MODEL, agent_types=TYPES)
    assert await spawn("researcher", "find X") == "[subagent-researcher] answered: find X"


async def test_nested_spawns_inherit_the_observer():
    observer = _RecordingObserver()
    spawn = make_async_subagent_tool(MODEL, agent_types=TYPES, observer=observer, max_depth=2)
    await spawn("researcher", "find X")
    child = _RecordingAsyncAgent.instances[-1]
    nested = [t for t in child.tools if getattr(t, "__name__", "") == "spawn_subagent"]
    assert nested, "a depth-2 spawn tool must be handed to the child"


async def test_typed_dispatch_honors_per_type_thinking():
    types = {"careful": {"system_message": "Be thorough.", "thinking": "high"}}
    spawn = make_async_subagent_tool(MODEL, agent_types=types)
    await spawn("careful", "hard task")
    assert _RecordingAsyncAgent.instances[-1].thinking == "high"


async def test_typed_dispatch_carries_thinking_false():
    """``False`` is a real request (reasoning off), so the spec read cannot be a truthiness test."""
    types = {"quick": {"system_message": "Be quick.", "thinking": False}}
    spawn = make_async_subagent_tool(MODEL, agent_types=types)
    await spawn("quick", "trivial task")
    assert _RecordingAsyncAgent.instances[-1].thinking is False


async def test_typed_dispatch_leaves_thinking_unset_when_the_spec_omits_it():
    spawn = make_async_subagent_tool(MODEL, agent_types={"plain": {"system_message": "Plain."}})
    await spawn("plain", "task")
    assert _RecordingAsyncAgent.instances[-1].thinking is None


async def test_typed_dispatch_applies_per_type_generate_kwargs():
    types = {"cold": {"system_message": "Be literal.", "generate_kwargs": {"temperature": 0.1}}}
    spawn = make_async_subagent_tool(MODEL, agent_types=types)
    await spawn("cold", "extract the dates")
    assert _FakeAsyncClient.instances[-1].default_generate_kwargs == {"temperature": 0.1}


async def test_typed_dispatch_leaves_generate_kwargs_empty_when_the_spec_omits_them():
    """Absent must stay absent: this tier sits above the model card, so a filled-in default shadows it."""
    spawn = make_async_subagent_tool(MODEL, agent_types={"plain": {"system_message": "Plain."}})
    await spawn("plain", "task")
    assert _FakeAsyncClient.instances[-1].default_generate_kwargs == {}


async def test_a_specs_generate_kwargs_dict_is_not_shared_with_the_spawned_client():
    """Two spawns of one agent_type must not accumulate each other's mutations."""
    spec_kwargs = {"temperature": 0.1}
    types = {"cold": {"system_message": "S.", "generate_kwargs": spec_kwargs}}
    spawn = make_async_subagent_tool(MODEL, agent_types=types)
    await spawn("cold", "one")
    _FakeAsyncClient.instances[-1].default_generate_kwargs["top_p"] = 0.5
    await spawn("cold", "two")
    assert spec_kwargs == {"temperature": 0.1}
    assert _FakeAsyncClient.instances[-1].default_generate_kwargs == {"temperature": 0.1}


async def test_typed_dispatch_applies_per_type_max_iterations():
    types = {"deep": {"system_message": "Dig until you are sure.", "max_iterations": 25}}
    spawn = make_async_subagent_tool(MODEL, agent_types=types)
    await spawn("deep", "research the topic")
    assert _RecordingAsyncAgent.instances[-1].max_iterations == 25


async def test_typed_dispatch_falls_back_to_the_factory_cap_when_the_spec_omits_it():
    """Unlike "thinking" and "generate_kwargs", a missing cap has a tier to fall back to: this factory's
    own. Mirrors tests/test_subagent_tools.py."""
    spawn = make_async_subagent_tool(MODEL, agent_types={"plain": {"system_message": "Plain."}}, max_iterations=4)
    await spawn("plain", "task")
    assert _RecordingAsyncAgent.instances[-1].max_iterations == 4


async def test_a_spec_cap_overrides_the_factory_cap_rather_than_being_capped_by_it():
    types = {"deep": {"system_message": "Dig.", "max_iterations": 30}}
    spawn = make_async_subagent_tool(MODEL, agent_types=types, max_iterations=4)
    await spawn("deep", "task")
    assert _RecordingAsyncAgent.instances[-1].max_iterations == 30


def test_a_spec_cap_that_is_not_a_positive_int_raises_at_factory_call_time():
    """Not async: the rejection happens in the factory, before any spawn. Validation is shared with the
    sync surface (both call _validate_subagent_config), so this asserts the async factory reaches it."""
    with pytest.raises(ValueError, match="max_iterations"):
        make_async_subagent_tool(MODEL, agent_types={"bad": {"system_message": "S.", "max_iterations": 0}})


def test_fresh_client_keeps_an_extended_model_string_intact(monkeypatch):
    """An ``@base_url`` model string has to reach the sub-agent's client unresolved.

    A spawn's model arrives as a plain string (a spec's ``"model"`` key, or the default the spawn
    tool was built with), so the extended grammar has to survive the trip. Resolving to an enum
    here would reject the string outright, and a resolved enum could not carry the endpoint even
    if it parsed: the sub-agent would talk to the provider default while its parent talked to the
    override. AsyncModelClient already parses the full grammar, so the string is what it gets.
    """
    seen = {}
    monkeypatch.setattr(_aio_builtin, "_is_in_process_model", lambda m: False)
    monkeypatch.setattr("aimu.aio._model_client.AsyncModelClient", lambda m: seen.setdefault("arg", m))

    model_str = "ollama:qwen3.5:9b@http://example.local:11434"
    _REAL_FRESH_CLIENT(model_str)
    assert seen["arg"] == model_str


def test_fresh_client_builds_a_real_client_for_an_endpoint_string():
    """End to end, with no patching: the endpoint reaches the client the sub-agent runs on.

    The unit test above pins the pass-through; this pins the outcome that motivated it, so a
    future refactor cannot satisfy the contract while still sending the sub-agent to localhost.
    """
    client = _REAL_FRESH_CLIENT("ollama:qwen3.5:9b@http://example.local:11434")
    assert client.model is OllamaModel.QWEN_3_5_9B
    # AsyncModelClient -> AsyncOllamaClient -> ollama.AsyncClient -> httpx.AsyncClient, which is the
    # only place the resolved host is readable back; the SDK exposes no accessor for it.
    httpx_client = client._client._client._client
    assert str(httpx_client.base_url).rstrip("/") == "http://example.local:11434"


# ---------------------------------------------------------------------------
# events forwarding
# ---------------------------------------------------------------------------


async def test_spawn_forwards_events_to_the_child_agents_sink(monkeypatch):
    """A spawned sub-agent's model turns reach the caller's sink.

    The spawn tool builds its own client, which is deliberately outside the family a scoped
    per-run override reaches, so without an explicit events= a delegated run reports nothing
    and a caller measuring a turn's cost silently under-counts every delegation. The fakes this
    module patches in above don't emit turn events at all, so this test swaps in the real Agent
    and a real (mocked) model client to exercise the genuine reporting path.
    """
    from aimu.events import ModelTurnFinished
    from tests.helpers_aio import MockAsyncModelClient

    # _RealAsyncAgent was imported at module load, before the autouse fixture above replaced the
    # attribute with the fake; importing it fresh here would just re-fetch the fake.
    monkeypatch.setattr("aimu.aio.agent.Agent", _RealAsyncAgent)
    monkeypatch.setattr(
        "aimu.aio.tools.builtin._fresh_async_subagent_client",
        lambda model: MockAsyncModelClient(["done"]),
    )

    seen = []
    spawn = make_async_subagent_tool(
        MODEL,
        agent_types={"worker": {"system_message": "you are a worker", "tools": []}},
        events=seen.append,
    )
    await spawn("worker", "do the thing")

    finished = [e for e in seen if isinstance(e, ModelTurnFinished)]
    assert finished, "the child's model turn should have reported to the caller's sink"


async def test_spawn_without_events_reports_nowhere():
    """The parameter is opt-in: omitting it leaves the child reporting to its own client only."""
    spawn = make_async_subagent_tool(
        MODEL,
        agent_types={"worker": {"system_message": "you are a worker", "tools": []}},
    )
    await spawn("worker", "do the thing")  # must not raise


# ---------------------------------------------------------------------------
# A child that runs out of context
# ---------------------------------------------------------------------------

# The sync twin's tests carry the same constant and the same reasoning: this is a real provider
# message, and its "Shorten the conversation" clause is the half that misreads at this seam.
OVERFLOW_MESSAGE = (
    "The request no longer fits the model's context window: Anthropic rejected the prompt as too "
    "long. Shorten the conversation, advertise fewer tools, or compact history first "
    "(see aimu.context.compaction)."
)


class _OverflowingAgent(_RecordingAsyncAgent):
    async def run(self, task, *args, **kwargs):
        raise ContextOverflowError(OVERFLOW_MESSAGE)


async def test_a_full_child_becomes_a_tool_result_rather_than_an_exception(monkeypatch):
    monkeypatch.setattr("aimu.aio.agent.Agent", _OverflowingAgent)
    result = await make_async_subagent_tool(MODEL)("summarize X")
    assert "sub-agent" in result
    assert "Your conversation is not the cause" in result
    assert OVERFLOW_MESSAGE in result


async def test_the_overflow_result_names_which_specialist_filled_up(monkeypatch):
    monkeypatch.setattr("aimu.aio.agent.Agent", _OverflowingAgent)
    spawn = make_async_subagent_tool(MODEL, agent_types=TYPES)
    assert "'researcher'" in await spawn("researcher", "dig into X")


async def test_an_observed_spawn_still_reports_the_overflow_as_a_failure(monkeypatch):
    """Display keeps the exception; only the parent model gets the explanation.

    The catch sits outside ``_run_observed`` precisely so a front end's spawn card is still marked
    failed. Catching inside would leave the card looking like a normal completion whose answer happens
    to be an apology.
    """
    monkeypatch.setattr("aimu.aio.agent.Agent", _OverflowingAgent)
    observer = _RecordingObserver()
    spawn = make_async_subagent_tool(MODEL, agent_types=TYPES, observer=observer)
    result = await spawn("researcher", "find X")
    assert "Your conversation is not the cause" in result
    kind, _spawn_id, _partial, error = observer.events[-1]
    assert kind == "finished"
    assert isinstance(error, ContextOverflowError)


class _UninstalledModelAgent(_RecordingAsyncAgent):
    async def run(self, task, *args, **kwargs):
        raise ModelNotInstalledError(
            "Model 'qwen3:8b' is not installed ... construct the client with pull=True.",
            model="qwen3:8b",
            endpoint="http://gpu-box:11434",
        )


@pytest.mark.parametrize("typed", [False, True])
async def test_spawn_with_uninstalled_model_returns_tool_result(monkeypatch, caplog, typed):
    monkeypatch.setattr("aimu.aio.agent.Agent", _UninstalledModelAgent)
    with caplog.at_level(logging.WARNING, logger="aimu.tools.builtin"):
        if typed:
            result = await make_async_subagent_tool(MODEL, agent_types=TYPES)("researcher", "dig into X")
        else:
            result = await make_async_subagent_tool(MODEL)("summarize X")
    assert "qwen3:8b" in result
    assert "not installed" in result
    assert "retrying will not help" in result
    assert "pull=True" not in result
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "aimu.pull(" in warnings[0]


async def test_async_observer_still_hears_failure_for_uninstalled_model(monkeypatch):
    monkeypatch.setattr("aimu.aio.agent.Agent", _UninstalledModelAgent)
    observer = _RecordingObserver()
    spawn = make_async_subagent_tool(MODEL, agent_types=TYPES, observer=observer)
    result = await spawn("researcher", "find X")
    assert "not installed" in result
    kind, _spawn_id, _partial, error = observer.events[-1]
    assert kind == "finished"
    assert isinstance(error, ModelNotInstalledError)


async def test_other_child_failures_still_propagate(monkeypatch):
    class _BrokenAgent(_RecordingAsyncAgent):
        async def run(self, task, *args, **kwargs):
            raise RuntimeError("the child broke")

    monkeypatch.setattr("aimu.aio.agent.Agent", _BrokenAgent)
    with pytest.raises(RuntimeError, match="the child broke"):
        await make_async_subagent_tool(MODEL)("summarize X")


# ---------------------------------------------------------------------------
# compaction
# ---------------------------------------------------------------------------


def _noop_compaction(messages):
    return messages


def _other_compaction(messages):
    return messages


async def test_the_factory_compaction_reaches_every_spawned_agent():
    await make_async_subagent_tool(MODEL, compaction=_noop_compaction)("task")
    assert _RecordingAsyncAgent.instances[-1].compaction is _noop_compaction


async def test_a_spec_compaction_overrides_the_factory_one():
    types = {"heavy": {"system_message": "Read a lot.", "compaction": _other_compaction}}
    await make_async_subagent_tool(MODEL, agent_types=types, compaction=_noop_compaction)("heavy", "task")
    assert _RecordingAsyncAgent.instances[-1].compaction is _other_compaction


async def test_a_spec_omitting_compaction_inherits_the_factory_one():
    await make_async_subagent_tool(MODEL, agent_types=TYPES, compaction=_noop_compaction)("writer", "task")
    assert _RecordingAsyncAgent.instances[-1].compaction is _noop_compaction


async def test_a_spec_can_turn_the_factory_compaction_off():
    types = {"short": {"system_message": "Answer briefly.", "compaction": None}}
    await make_async_subagent_tool(MODEL, agent_types=types, compaction=_noop_compaction)("short", "task")
    assert _RecordingAsyncAgent.instances[-1].compaction is None


async def test_no_compaction_by_default():
    await make_async_subagent_tool(MODEL)("task")
    assert _RecordingAsyncAgent.instances[-1].compaction is None


async def test_a_nested_spawn_tool_carries_the_factory_compaction():
    spawn = make_async_subagent_tool(MODEL, max_depth=2, compaction=_noop_compaction)
    await spawn("task")
    nested = [t for t in _RecordingAsyncAgent.instances[-1].tools if getattr(t, "__name__", "") == "spawn_subagent"]
    assert nested, "depth 2 should have injected a nested spawn tool"
    await nested[0]("deeper task")
    assert _RecordingAsyncAgent.instances[-1].compaction is _noop_compaction


def test_a_non_callable_compaction_raises_at_factory_call_time():
    with pytest.raises(ValueError, match="compaction must be a callable"):
        make_async_subagent_tool(MODEL, compaction="trim")


# ---------------------------------------------------------------------------
# inbox
# ---------------------------------------------------------------------------


class _NoopAsyncInbox:
    def reader(self, agent=None):
        return lambda: []


_noop_async_inbox = _NoopAsyncInbox()
_other_async_inbox = _NoopAsyncInbox()


async def test_the_factory_inbox_reaches_every_spawned_agent():
    await make_async_subagent_tool(MODEL, inbox=_noop_async_inbox)("task")
    assert _RecordingAsyncAgent.instances[-1].inbox is _noop_async_inbox


async def test_a_spec_inbox_overrides_the_factory_one():
    types = {"heavy": {"system_message": "Read a lot.", "inbox": _other_async_inbox}}
    await make_async_subagent_tool(MODEL, agent_types=types, inbox=_noop_async_inbox)("heavy", "task")
    assert _RecordingAsyncAgent.instances[-1].inbox is _other_async_inbox


async def test_a_spec_omitting_inbox_inherits_the_factory_one():
    await make_async_subagent_tool(MODEL, agent_types=TYPES, inbox=_noop_async_inbox)("writer", "task")
    assert _RecordingAsyncAgent.instances[-1].inbox is _noop_async_inbox


async def test_a_spec_can_turn_the_factory_inbox_off():
    types = {"short": {"system_message": "Answer briefly.", "inbox": None}}
    await make_async_subagent_tool(MODEL, agent_types=types, inbox=_noop_async_inbox)("short", "task")
    assert _RecordingAsyncAgent.instances[-1].inbox is None


async def test_no_inbox_by_default():
    await make_async_subagent_tool(MODEL)("task")
    assert _RecordingAsyncAgent.instances[-1].inbox is None


async def test_a_nested_spawn_tool_carries_the_factory_inbox():
    spawn = make_async_subagent_tool(MODEL, max_depth=2, inbox=_noop_async_inbox)
    await spawn("task")
    nested = [t for t in _RecordingAsyncAgent.instances[-1].tools if getattr(t, "__name__", "") == "spawn_subagent"]
    assert nested, "depth 2 should have injected a nested spawn tool"
    await nested[0]("deeper task")
    assert _RecordingAsyncAgent.instances[-1].inbox is _noop_async_inbox


class RecordingInbox:
    """An inbox that records which agent opened each reader. Mirrors tests/test_aio_inbox.py."""

    def __init__(self):
        self.asked: list[str | None] = []

    def reader(self, agent=None):
        self.asked.append(agent)
        return lambda: []


async def test_a_spawned_worker_opens_its_reader_under_its_own_label(monkeypatch):
    """Review focus 2. A grandchild sharing its parent's label would be indistinguishable to a host.

    The recording fakes this module patches in above (``_RecordingAsyncAgent``) never run a real
    tool loop -- ``run()`` is a scripted stand-in -- so reaching ``_open_inbox`` needs the real
    ``Agent`` and a real mock model client, the same swap
    ``test_spawn_forwards_events_to_the_child_agents_sink`` makes above for events. The label a typed
    spawn builds is ``subagent-{agent_type}`` (see ``agent.name == "subagent-writer"`` earlier in
    this file), not the bare agent_type, so that is what a correctly-behaving ``_open_inbox`` reports
    here.
    """
    from tests.helpers_aio import MockAsyncModelClient

    monkeypatch.setattr("aimu.aio.agent.Agent", _RealAsyncAgent)
    monkeypatch.setattr(
        "aimu.aio.tools.builtin._fresh_async_subagent_client",
        lambda model: MockAsyncModelClient(["done"]),
    )

    inbox = RecordingInbox()
    types = {"researcher": {"system_message": "Look things up."}}
    spawn = make_async_subagent_tool(MODEL, agent_types=types, inbox=inbox)

    await spawn("researcher", "find something")

    assert inbox.asked == ["subagent-researcher"]


async def test_a_nested_spawn_opens_under_the_grandchilds_label_not_its_parents(monkeypatch):
    """A grandchild run inheriting its parent's label would be indistinguishable to a host.

    This drives a *real* nested spawn, which is the only arrangement that can catch that: the lead
    and the grandchild need different scripts (the lead must call a tool, the grandchild must not),
    so the fresh-client builder is replaced with a call-counting factory rather than a lambda
    returning one fixed script. With one shared script the lead answers "done" without ever
    reaching the nested ``spawn_subagent`` that ``max_depth=2`` gave it, and the test traverses the
    same single-spawn path as its sibling above while reading as though it covered two levels.

    The labels asserted are ``subagent-{agent_type}`` at both levels, not the bare type names.
    """
    from tests.helpers_aio import MockAsyncModelClient

    monkeypatch.setattr("aimu.aio.agent.Agent", _RealAsyncAgent)
    scripts = [
        [{"tool": "spawn_subagent", "arguments": {"agent_type": "researcher", "task": "find something"}}, "done"],
        ["done"],
    ]
    spawned = 0

    def client_factory(model):
        nonlocal spawned
        script = scripts[spawned] if spawned < len(scripts) else ["done"]
        spawned += 1
        return MockAsyncModelClient(script)

    monkeypatch.setattr("aimu.aio.tools.builtin._fresh_async_subagent_client", client_factory)

    inbox = RecordingInbox()
    types = {
        "lead": {"system_message": "Delegate."},
        "researcher": {"system_message": "Look things up."},
    }
    spawn = make_async_subagent_tool(MODEL, agent_types=types, inbox=inbox, max_depth=2)

    await spawn("lead", "delegate this")

    assert spawned == 2, "the lead has to actually reach its nested spawn tool"
    assert inbox.asked == ["subagent-lead", "subagent-researcher"]


def test_inbox_is_an_accepted_spec_key():
    from aimu.tools.builtin import SUBAGENT_SPEC_KEYS

    assert "inbox" in SUBAGENT_SPEC_KEYS


def test_a_spec_carrying_an_inbox_is_accepted_by_the_validator():
    from aimu.tools.builtin import _validate_subagent_config

    class NoopInbox:
        def reader(self, agent=None):
            return lambda: []

    # Raises ValueError naming the key if "inbox" is not in SUBAGENT_SPEC_KEYS.
    _validate_subagent_config(1, {"worker": {"system_message": "work", "inbox": NoopInbox()}})


def test_a_spec_level_source_reaches_the_agent_the_spawn_builds(monkeypatch):
    from aimu.tools import builtin

    class NoopInbox:
        def reader(self, agent=None):
            return lambda: []

    source = NoopInbox()
    built = {}

    class RecordingAgent:
        def __init__(self, client, **kwargs):
            built.update(kwargs)
            self.name = kwargs.get("name")

        def run(self, task, **kwargs):
            return "done"

    monkeypatch.setattr("aimu.agents.agent.Agent", RecordingAgent)
    # This file's autouse fixture patches only the async agent/client; the sync ModelClient this
    # factory builds would otherwise resolve "ollama:test" against the real Ollama model enum and
    # raise. Faked as identity, since nothing here reads the client beyond passing it to Agent.
    monkeypatch.setattr("aimu.models.model_client.ModelClient", lambda m: m)
    spawn = builtin.make_subagent_tool(
        "ollama:test",
        agent_types={"worker": {"system_message": "work", "inbox": source}},
    )
    spawn("worker", "do the thing")

    assert built["inbox"] is source


def test_a_non_inbox_factory_argument_raises_at_factory_call_time():
    with pytest.raises(ValueError, match="inbox must implement"):
        make_async_subagent_tool(MODEL, inbox="yes")


def test_a_non_inbox_spec_value_raises_at_factory_call_time():
    types = {"bad": {"system_message": "x", "inbox": 5}}
    with pytest.raises(ValueError, match=r"agent_types\['bad'\]\['inbox'\]"):
        make_async_subagent_tool(MODEL, agent_types=types)


async def test_a_spawn_names_the_childs_run_and_parents_it_to_the_caller():
    spawn = make_async_subagent_tool(MODEL, agent_types=TYPES)
    await spawn("researcher", "find X", ctx=ToolContext(run_id="lead-1"))

    kwargs = _RecordingAsyncAgent.instances[-1].run_kwargs
    assert kwargs["parent_run_id"] == "lead-1"
    assert kwargs["run_id"].startswith("subagent-researcher-")


async def test_concurrent_spawns_of_one_type_get_distinct_ids_and_the_same_parent():
    spawn = make_async_subagent_tool(MODEL, agent_types=TYPES)
    ctx = ToolContext(run_id="lead-1")
    await asyncio.gather(spawn("researcher", "a", ctx=ctx), spawn("researcher", "b", ctx=ctx))

    children = [agent.run_kwargs for agent in _RecordingAsyncAgent.instances]
    assert {kwargs["parent_run_id"] for kwargs in children} == {"lead-1"}
    assert len({kwargs["run_id"] for kwargs in children}) == 2


async def test_an_observers_spawn_id_is_the_childs_run_id():
    observer = _RecordingObserver()
    spawn = make_async_subagent_tool(MODEL, agent_types=TYPES, observer=observer)
    await spawn("researcher", "find X", ctx=ToolContext(run_id="lead-1"))

    spawn_id = observer.events[0][1]
    assert spawn_id == _RecordingAsyncAgent.instances[-1].run_kwargs["run_id"]


async def test_a_spawn_called_without_a_context_is_unparented_not_broken():
    """Direct callers (tests, a host invoking the tool itself) pass no ctx; that must still work."""
    spawn = make_async_subagent_tool(MODEL, system_message="Do the thing.")
    await spawn("summarize X")

    assert _RecordingAsyncAgent.instances[-1].run_kwargs["parent_run_id"] is None


def test_the_spawn_tool_schema_does_not_expose_the_context():
    spec = make_async_subagent_tool(MODEL, agent_types=TYPES).__tool_spec__
    assert "ctx" not in spec["function"]["parameters"]["properties"]


_WEB_GROUP = ToolGroup("web", "Search the web.", build=list)


def _gate(name, arguments):
    return True


def _other_gate(name, arguments):
    return False


async def test_a_spec_tool_groups_reach_the_spawned_agent():
    types = {"researcher": {"system_message": "Research.", "tool_groups": [_WEB_GROUP]}}
    await make_async_subagent_tool(MODEL, agent_types=types)("researcher", "task")
    assert _RecordingAsyncAgent.instances[-1].tool_groups == [_WEB_GROUP]


async def test_a_spec_without_tool_groups_spawns_none():
    await make_async_subagent_tool(MODEL, agent_types=TYPES)("writer", "task")
    assert _RecordingAsyncAgent.instances[-1].tool_groups == []


async def test_a_spec_tool_approval_overrides_the_factory_one():
    types = {"coder": {"system_message": "Code.", "tool_approval": _other_gate}}
    await make_async_subagent_tool(MODEL, agent_types=types, tool_approval=_gate)("coder", "task")
    assert _RecordingAsyncAgent.instances[-1].tool_approval is _other_gate


async def test_a_spec_omitting_tool_approval_inherits_the_factory_one():
    await make_async_subagent_tool(MODEL, agent_types=TYPES, tool_approval=_gate)("writer", "task")
    assert _RecordingAsyncAgent.instances[-1].tool_approval is _gate


async def test_a_spec_can_turn_the_factory_tool_approval_off():
    types = {"trusted": {"system_message": "Read.", "tool_approval": None}}
    await make_async_subagent_tool(MODEL, agent_types=types, tool_approval=_gate)("trusted", "task")
    assert _RecordingAsyncAgent.instances[-1].tool_approval is None


async def test_a_nested_spawn_tool_carries_the_factory_tool_approval():
    types = {"coder": {"system_message": "Code.", "tool_approval": _other_gate}}
    spawn = make_async_subagent_tool(MODEL, agent_types=types, max_depth=2, tool_approval=_gate)
    await spawn("coder", "task")
    nested = [t for t in _RecordingAsyncAgent.instances[-1].tools if getattr(t, "__name__", "") == "spawn_subagent"]
    assert nested
    await nested[0]("coder", "deeper task")
    # The grandchild is built from the coder spec again, so it gets that spec's gate; the factory gate is
    # what the nested tool itself was built with.
    assert _RecordingAsyncAgent.instances[-1].tool_approval is _other_gate


async def test_a_spec_with_malformed_tool_groups_is_refused_at_factory_time():
    types = {"bad": {"system_message": "x", "tool_groups": ["web"]}}
    with pytest.raises(ValueError, match=r"agent_types\['bad'\]\['tool_groups'\] must contain only ToolGroup"):
        make_async_subagent_tool(MODEL, agent_types=types)


async def test_a_spec_with_a_non_callable_tool_approval_is_refused_at_factory_time():
    types = {"bad": {"system_message": "x", "tool_approval": "yes"}}
    with pytest.raises(ValueError, match=r"agent_types\['bad'\]\['tool_approval'\] must be a callable"):
        make_async_subagent_tool(MODEL, agent_types=types)


def test_spec_keys_include_the_two_new_members():
    from aimu.tools.builtin import SUBAGENT_SPEC_KEYS

    assert {"tool_groups", "tool_approval"} <= SUBAGENT_SPEC_KEYS


async def test_a_nested_spawn_tool_gives_an_ungated_specialist_the_factory_gate():
    # The grandchild's type names no gate, so only the nested tool's own gate can reach it: the factory's,
    # never the gate of the spec that happened to build its parent.
    types = {
        "coder": {"system_message": "Code.", "tool_approval": _other_gate},
        "writer": {"system_message": "Write."},
    }
    spawn = make_async_subagent_tool(MODEL, agent_types=types, max_depth=2, tool_approval=_gate)
    await spawn("coder", "task")
    nested = [t for t in _RecordingAsyncAgent.instances[-1].tools if getattr(t, "__name__", "") == "spawn_subagent"]
    assert nested
    await nested[0]("writer", "deeper task")
    assert _RecordingAsyncAgent.instances[-1].tool_approval is _gate


# ---------------------------------------------------------------------------
# A child that ran out of rounds
# ---------------------------------------------------------------------------


def _real_async_child(monkeypatch, responses):
    """Swap in the real async Agent and a scripted client, so the child's loop really reaches its cap."""
    from tests.helpers_aio import MockAsyncModelClient

    monkeypatch.setattr("aimu.aio.agent.Agent", _RealAsyncAgent)
    monkeypatch.setattr(
        "aimu.aio.tools.builtin._fresh_async_subagent_client", lambda m: MockAsyncModelClient(responses)
    )


async def test_a_child_cut_off_at_its_cap_is_reported_as_such(monkeypatch):
    _real_async_child(monkeypatch, ["tool", "tool", "partial answer"])
    spawn = make_async_subagent_tool(MODEL, agent_types={"worker": {"system_message": "w", "max_iterations": 2}})
    result = await spawn("worker", "do the thing")
    assert result.startswith("[The sub-agent 'worker' reached its tool-use limit of 2 rounds")
    assert result.endswith("partial answer")


async def test_a_child_that_answered_is_returned_untouched(monkeypatch):
    _real_async_child(monkeypatch, ["tool", "full answer"])
    spawn = make_async_subagent_tool(MODEL, agent_types={"worker": {"system_message": "w", "max_iterations": 5}})
    assert await spawn("worker", "do the thing") == "full answer"


async def test_an_observed_child_cut_off_at_its_cap_is_reported_to_the_model_only(monkeypatch):
    """The streamed path learns how the child ended the same way, and the note goes to the delegating
    model alone: the observer is handed the worker's own text, as with an overflow."""
    _real_async_child(monkeypatch, ["tool", "tool", "partial answer"])
    observer = _RecordingObserver()
    spawn = make_async_subagent_tool(
        MODEL, agent_types={"worker": {"system_message": "w", "max_iterations": 2}}, observer=observer
    )
    result = await spawn("worker", "do the thing")
    assert result.startswith("[The sub-agent 'worker' reached its tool-use limit")
    assert observer.events[-1][2] == "partial answer"


async def test_watching_for_the_cap_still_forwards_every_event(monkeypatch):
    from aimu.events import RunFinished

    _real_async_child(monkeypatch, ["tool", "tool", "partial answer"])
    seen = []
    spawn = make_async_subagent_tool(
        MODEL, agent_types={"worker": {"system_message": "w", "max_iterations": 2}}, events=seen.append
    )
    await spawn("worker", "do the thing")
    assert [e.ended_by for e in seen if isinstance(e, RunFinished)] == ["wrap_up"]


async def test_a_capped_grandchild_is_reported_to_its_parent_not_past_it(monkeypatch):
    """Each spawn watches only its own child's run: a grandchild's RunFinished reaches the same sink,
    and it must mark the grandchild's result inside the child, not the child's answer to the caller."""
    from tests.helpers_aio import MockAsyncModelClient

    child = MockAsyncModelClient(
        [{"tool": "spawn_subagent", "arguments": {"agent_type": "worker", "task": "deeper"}}, "child answer"]
    )
    grandchild = MockAsyncModelClient(["tool", "tool", "partial answer"])
    clients = iter([child, grandchild])
    monkeypatch.setattr("aimu.aio.agent.Agent", _RealAsyncAgent)
    monkeypatch.setattr("aimu.aio.tools.builtin._fresh_async_subagent_client", lambda m: next(clients))

    spawn = make_async_subagent_tool(
        MODEL, agent_types={"worker": {"system_message": "w", "max_iterations": 2}}, max_depth=2
    )
    assert await spawn("worker", "do the thing") == "child answer"
    tool_results = [m["content"] for m in child.messages if m.get("role") == "tool"]
    assert any(
        str(content).startswith("[The sub-agent 'worker' reached its tool-use limit") for content in tool_results
    )


# ---------------------------------------------------------------------------
# build_agent: the host constructs each worker
# ---------------------------------------------------------------------------


class _BuiltAgent(_RecordingAsyncAgent):
    """A host-built worker that reports how the loop ended, as a real one would at its cap."""

    async def run(self, task, *args, **kwargs):
        from aimu.events import RunFinished

        self.run_kwargs = kwargs
        if kwargs.get("stream"):
            return self._streamed(task)
        kwargs["events"](RunFinished(run_id=kwargs["run_id"], ended_by="wrap_up", max_iterations=3))
        return "built answer"


def _builder(calls, agent_class=None):
    def build(agent_type, client):
        calls.append((agent_type, client))
        return (agent_class or _RecordingAsyncAgent)(client, name=f"subagent-{agent_type}")

    return build


async def test_build_agent_builds_each_spawn_from_the_type_and_a_fresh_client():
    calls = []
    spawn = make_async_subagent_tool(
        MODEL, agent_types={"worker": {"system_message": "Work."}}, build_agent=_builder(calls)
    )
    await spawn("worker", "a")
    await spawn("worker", "b")
    assert [agent_type for agent_type, _ in calls] == ["worker", "worker"]
    assert calls[0][1] is not calls[1][1]


async def test_build_agent_in_generic_mode_receives_none():
    calls = []
    await make_async_subagent_tool(MODEL, build_agent=_builder(calls))("a task")
    assert [agent_type for agent_type, _ in calls] == [None]


async def test_build_agent_client_carries_the_spec_model_and_generate_kwargs():
    calls = []
    other = "anthropic:claude-haiku-4-5"
    spec = {"system_message": "x", "model": other, "generate_kwargs": {"temperature": 0.1}}
    await make_async_subagent_tool(MODEL, agent_types={"worker": spec}, build_agent=_builder(calls))("worker", "a")
    client = calls[0][1]
    assert client.model == other
    assert client.default_generate_kwargs == {"temperature": 0.1}
    assert client.default_generate_kwargs is not spec["generate_kwargs"]


async def test_build_agent_run_keeps_run_identity_and_the_round_cap_note():
    spawn = make_async_subagent_tool(
        MODEL, agent_types={"worker": {"system_message": "w"}}, build_agent=_builder([], _BuiltAgent)
    )
    result = await spawn("worker", "a", ctx=ToolContext(run_id="lead-1"))
    assert result.startswith("[The sub-agent 'worker' reached its tool-use limit")
    assert result.endswith("built answer")
    agent = _RecordingAsyncAgent.instances[-1]
    assert agent.run_kwargs["parent_run_id"] == "lead-1"
    assert agent.run_kwargs["run_id"].startswith("subagent-worker-")


async def test_build_agent_overflow_becomes_the_sub_agent_result():
    spawn = make_async_subagent_tool(MODEL, agent_types=TYPES, build_agent=_builder([], _OverflowingAgent))
    assert "filled its own context window" in await spawn("researcher", "a")


async def test_build_agent_returning_a_non_agent_raises_type_error_naming_it():
    spawn = make_async_subagent_tool(
        MODEL, agent_types={"worker": {"system_message": "w"}}, build_agent=lambda agent_type, client: "nope"
    )
    with pytest.raises(TypeError, match=r"build_agent returned str, expected .*Agent"):
        await spawn("worker", "a")


async def test_build_agent_refuses_a_sync_agent():
    from aimu.agents.agent import Agent as SyncAgent

    spawn = make_async_subagent_tool(
        MODEL,
        agent_types={"worker": {"system_message": "w"}},
        build_agent=lambda agent_type, client: SyncAgent.__new__(SyncAgent),
    )
    with pytest.raises(TypeError, match=r"build_agent returned Agent, expected .*Agent"):
        await spawn("worker", "a")


@pytest.mark.parametrize(("key", "value"), [("tools", []), ("thinking", "high"), ("max_iterations", 3)])
def test_build_agent_spec_may_carry_only_what_aimu_applies(key, value):
    with pytest.raises(ValueError, match=rf"{key}.*build_agent"):
        make_async_subagent_tool(
            MODEL, agent_types={"w": {"system_message": "x", key: value}}, build_agent=_builder([])
        )


def test_build_agent_refuses_construction_arguments_it_would_ignore():
    with pytest.raises(ValueError, match=r"build_agent.*compaction, max_depth, tool_approval"):
        make_async_subagent_tool(
            MODEL, build_agent=_builder([]), tool_approval=lambda n, a: True, compaction=lambda m: m, max_depth=2
        )


def test_a_non_callable_build_agent_raises_at_factory_call_time():
    with pytest.raises(ValueError, match="build_agent must be a callable"):
        make_async_subagent_tool(MODEL, build_agent="yes")


async def test_build_agent_spawn_is_reported_to_the_observer():
    _RecordingAsyncAgent.chunks = [_text("the answer")]
    observer = _RecordingObserver()
    spawn = make_async_subagent_tool(MODEL, agent_types=TYPES, observer=observer, build_agent=_builder([], _BuiltAgent))
    assert await spawn("researcher", "find X") == "the answer"
    assert observer.events[0][0] == "spawned"
    assert observer.events[-1][0] == "finished"
