"""Mock-only tests for opt-in Anthropic prompt caching (P1-A).

Covers the `cache_prompt` flag injecting `cache_control` ephemeral markers on the system
prompt and tools (via the two format adapters), the off-by-default behavior, an
end-to-end request-payload assertion, and cache-token surfacing in usage_from_anthropic.
"""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest

pytest.importorskip("anthropic")

from aimu.models import AnthropicModel  # noqa: E402
from aimu.models._internal.usage import usage_from_anthropic  # noqa: E402

_MODEL = AnthropicModel.CLAUDE_SONNET_4_6
_EPHEMERAL = {"type": "ephemeral"}


def _bare_anthropic(*, cache_prompt=False, tools=None):
    """Build an AnthropicClient without running __init__ (no SDK/key needed)."""
    from aimu.models.providers.anthropic import AnthropicClient

    client = object.__new__(AnthropicClient)
    client.model = _MODEL
    client.model_kwargs = None
    client._system_message = None
    client.default_generate_kwargs = {}
    client.messages = []
    client.tools = tools or []
    client.last_thinking = ""
    client.last_usage = None
    client.concurrent_tool_calls = False
    client.tool_context_deps = None
    client.cache_prompt = cache_prompt
    return client


def _openai_tool(name="lookup"):
    return {"type": "function", "function": {"name": name, "description": "d", "parameters": {"type": "object"}}}


# ---------------------------------------------------------------------------
# System-prompt marker (via _openai_messages_to_anthropic)
# ---------------------------------------------------------------------------


def test_system_prompt_marked_when_cache_prompt_on():
    client = _bare_anthropic(cache_prompt=True)
    system, _ = client._openai_messages_to_anthropic([{"role": "system", "content": "You are helpful."}])
    assert system == [{"type": "text", "text": "You are helpful.", "cache_control": _EPHEMERAL}]


def test_system_prompt_plain_string_when_cache_prompt_off():
    client = _bare_anthropic(cache_prompt=False)
    system, _ = client._openai_messages_to_anthropic([{"role": "system", "content": "You are helpful."}])
    assert system == "You are helpful."


def test_no_system_block_when_no_system_message_even_with_cache():
    client = _bare_anthropic(cache_prompt=True)
    system, _ = client._openai_messages_to_anthropic([{"role": "user", "content": "hi"}])
    assert system == ""  # empty -> request site sends anthropic.NOT_GIVEN


# ---------------------------------------------------------------------------
# Tools marker (via _openai_tools_to_anthropic)
# ---------------------------------------------------------------------------


def test_only_last_tool_marked_when_cache_prompt_on():
    client = _bare_anthropic(cache_prompt=True)
    out = client._openai_tools_to_anthropic([_openai_tool("a"), _openai_tool("b")])
    assert "cache_control" not in out[0]
    assert out[-1]["cache_control"] == _EPHEMERAL


def test_tools_unmarked_when_cache_prompt_off():
    client = _bare_anthropic(cache_prompt=False)
    out = client._openai_tools_to_anthropic([_openai_tool("a")])
    assert "cache_control" not in out[0]


def test_empty_tools_no_error_with_cache():
    client = _bare_anthropic(cache_prompt=True)
    assert client._openai_tools_to_anthropic([]) == []


# ---------------------------------------------------------------------------
# End-to-end: markers reach the messages.create request payload
# ---------------------------------------------------------------------------


def test_chat_request_carries_cache_control(monkeypatch):
    import aimu

    @aimu.tool
    def lookup(query: str) -> str:
        """Look something up."""
        return query

    client = _bare_anthropic(cache_prompt=True, tools=[lookup])
    client._system_message = "You are helpful."

    captured = {}

    def fake_create(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text="hello")],
            usage=SimpleNamespace(input_tokens=1, output_tokens=1),
            stop_reason="end_turn",
        )

    client._client = SimpleNamespace(messages=SimpleNamespace(create=fake_create))
    client._chat("hi", generate_kwargs={"max_tokens": 16})

    assert captured["system"][0]["cache_control"] == _EPHEMERAL
    assert captured["tools"][-1]["cache_control"] == _EPHEMERAL


# ---------------------------------------------------------------------------
# usage_from_anthropic: surface cache tokens
# ---------------------------------------------------------------------------


def test_usage_surfaces_cache_tokens_when_present():
    response = SimpleNamespace(
        usage=SimpleNamespace(
            input_tokens=10,
            output_tokens=5,
            cache_creation_input_tokens=100,
            cache_read_input_tokens=200,
        )
    )
    usage = usage_from_anthropic(response)
    assert usage["cache_creation_input_tokens"] == 100
    assert usage["cache_read_input_tokens"] == 200


def test_usage_counts_cached_tokens_as_input():
    # Anthropic's input_tokens is only what followed the last cache breakpoint; OpenAI's prompt_tokens is the
    # whole prompt. Unnormalized, turning caching on made a 315-token call read as 15.
    response = SimpleNamespace(
        usage=SimpleNamespace(
            input_tokens=10,
            output_tokens=5,
            cache_creation_input_tokens=100,
            cache_read_input_tokens=200,
        )
    )
    usage = usage_from_anthropic(response)
    assert usage["input_tokens"] == 310
    assert usage["total_tokens"] == 315


def test_usage_counts_one_reported_cache_field():
    response = SimpleNamespace(
        usage=SimpleNamespace(
            input_tokens=10, output_tokens=5, cache_creation_input_tokens=None, cache_read_input_tokens=200
        )
    )
    assert usage_from_anthropic(response) == {
        "input_tokens": 210,
        "output_tokens": 5,
        "total_tokens": 215,
        "cache_read_input_tokens": 200,
    }


def test_usage_unchanged_when_cache_fields_absent():
    response = SimpleNamespace(usage=SimpleNamespace(input_tokens=10, output_tokens=5))
    usage = usage_from_anthropic(response)
    assert usage == {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}


# ---------------------------------------------------------------------------
# Async client inherits the cache-marking adapters
# ---------------------------------------------------------------------------


def test_async_client_inherits_cache_marking():
    from aimu.aio.providers.anthropic import AsyncAnthropicClient

    client = object.__new__(AsyncAnthropicClient)
    client.cache_prompt = True
    system, _ = client._openai_messages_to_anthropic([{"role": "system", "content": "Sys"}])
    assert system == [{"type": "text", "text": "Sys", "cache_control": _EPHEMERAL}]


# ---------------------------------------------------------------------------
# Conversation marker (the last message's final block)
# ---------------------------------------------------------------------------

_PNG_DATA_URL = "data:image/png;base64,iVBORw0KGgo="


def _markers(payload) -> int:
    """Count cache_control keys anywhere in a request payload."""
    if isinstance(payload, dict):
        return ("cache_control" in payload) + sum(_markers(value) for value in payload.values())
    if isinstance(payload, list):
        return sum(_markers(item) for item in payload)
    return 0


def _capturing_client(captured: list, **kwargs):
    client = _bare_anthropic(cache_prompt=True, **kwargs)

    def fake_create(**request):
        captured.append(copy.deepcopy(request))
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text="ok")],
            usage=SimpleNamespace(input_tokens=1, output_tokens=1),
            stop_reason="end_turn",
        )

    client._client = SimpleNamespace(messages=SimpleNamespace(create=fake_create))
    return client


def test_last_message_block_marked_when_cache_prompt_on():
    client = _bare_anthropic(cache_prompt=True)
    _, msgs = client._openai_messages_to_anthropic(
        [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"}, {"role": "user", "content": "q2"}]
    )
    assert msgs[-1]["content"][-1]["cache_control"] == _EPHEMERAL
    assert _markers(msgs[:-1]) == 0
    assert _markers(msgs[-1]["content"][:-1]) == 0


def test_messages_unmarked_when_cache_prompt_off():
    client = _bare_anthropic(cache_prompt=False)
    _, msgs = client._openai_messages_to_anthropic([{"role": "user", "content": "q"}])
    assert _markers(msgs) == 0


def test_tool_results_last_block_is_marked():
    client = _bare_anthropic(cache_prompt=True)
    calls = [
        {"id": call_id, "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
        for call_id in ("c1", "c2")
    ]
    _, msgs = client._openai_messages_to_anthropic(
        [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "", "tool_calls": calls},
            {"role": "tool", "tool_call_id": "c1", "content": "r1"},
            {"role": "tool", "tool_call_id": "c2", "content": "r2"},
        ]
    )
    assert msgs[-1]["content"][-1]["type"] == "tool_result"
    assert msgs[-1]["content"][-1]["tool_use_id"] == "c2"
    assert msgs[-1]["content"][-1]["cache_control"] == _EPHEMERAL
    assert "cache_control" not in msgs[-1]["content"][0]


def test_image_last_block_is_marked():
    client = _bare_anthropic(cache_prompt=True)
    content = [{"type": "text", "text": "What is this?"}, {"type": "image_url", "image_url": {"url": _PNG_DATA_URL}}]
    _, msgs = client._openai_messages_to_anthropic([{"role": "user", "content": content}])
    assert msgs[-1]["content"][-1]["type"] == "image"
    assert msgs[-1]["content"][-1]["cache_control"] == _EPHEMERAL


def test_thinking_last_block_left_unmarked():
    from aimu.models.providers.anthropic import _mark_last_message_for_cache

    msgs = [{"role": "assistant", "content": [{"type": "thinking", "thinking": "x", "signature": "s"}]}]
    _mark_last_message_for_cache(msgs)
    assert _markers(msgs) == 0


def test_caller_marker_on_last_block_is_kept():
    from aimu.models.providers.anthropic import _mark_last_message_for_cache

    own = {"type": "ephemeral", "ttl": "1h"}
    msgs = [{"role": "user", "content": [{"type": "text", "text": "q", "cache_control": own}]}]
    _mark_last_message_for_cache(msgs)
    assert msgs[0]["content"][-1]["cache_control"] == own


def test_history_not_mutated_by_marker():
    client = _bare_anthropic(cache_prompt=True)
    history = [{"role": "user", "content": [{"type": "text", "text": "q"}]}]
    snapshot = copy.deepcopy(history)
    client._openai_messages_to_anthropic(history)
    assert history == snapshot


def test_consecutive_requests_carry_one_message_marker():
    captured: list = []
    client = _capturing_client(captured)
    client._chat("q1", generate_kwargs={"max_tokens": 16})
    client._chat("q2", generate_kwargs={"max_tokens": 16})
    second = captured[1]["messages"]
    assert _markers(second) == 1
    assert second[-1]["content"][-1]["cache_control"] == _EPHEMERAL
    assert _markers(client.messages) == 0


def test_chat_request_stays_within_breakpoint_limit():
    import aimu

    @aimu.tool
    def lookup(query: str) -> str:
        """Look something up."""
        return query

    captured: list = []
    client = _capturing_client(captured, tools=[lookup])
    client._system_message = "You are helpful."
    client.messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1"},
    ]
    client._chat("q2", generate_kwargs={"max_tokens": 16})
    request = captured[0]
    assert _markers(request["system"]) == 1
    assert _markers(request["tools"]) == 1
    assert _markers(request["messages"]) == 1
    assert _markers(request) <= 4


def test_structured_request_marks_last_message():
    import anthropic

    client = _bare_anthropic(cache_prompt=True)
    _, msgs = client._openai_messages_to_anthropic([{"role": "user", "content": "q"}])
    schema = {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}
    payload = client._structured_payload(anthropic.NOT_GIVEN, msgs, {"max_tokens": 16}, schema)
    assert _markers(payload["messages"]) == 1
    assert _markers(payload.get("tools", [])) == 0


def test_async_client_marks_last_message():
    from aimu.aio.providers.anthropic import AsyncAnthropicClient

    client = object.__new__(AsyncAnthropicClient)
    client.cache_prompt = True
    _, msgs = client._openai_messages_to_anthropic([{"role": "user", "content": "q"}])
    assert msgs[-1]["content"][-1]["cache_control"] == _EPHEMERAL
