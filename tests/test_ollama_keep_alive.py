"""`model_keep_alive_seconds=` on the native Ollama clients.

Ollama restarts a model's unload timer from whatever `keep_alive` a request carries, and only a request carrying none
gets the server's own `OLLAMA_KEEP_ALIVE`. So an unset value has to be absent on the wire, which these check by reading
the HTTP body the `ollama` SDK sends.
"""

from __future__ import annotations

import json

import httpx
import pytest

pytest.importorskip("ollama")

import aimu  # noqa: E402
from aimu import aio  # noqa: E402

MODEL = "ollama:llama3.2:3b"
KEEP_ALIVE_CASES = [({}, None), ({"model_keep_alive_seconds": -1}, -1), ({"model_keep_alive_seconds": 0}, 0)]


@pytest.fixture
def bodies(monkeypatch):
    """The JSON body of every request either `ollama` SDK client sends, answered without a server."""
    sent: list[dict] = []

    def answer(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        reply = {"model": "llama3.2:3b", "done": True, "done_reason": "stop"}
        reply |= {"response": "hi"} if request.url.path == "/api/generate" else {}
        reply |= {"message": {"role": "assistant", "content": "hi"}} if request.url.path == "/api/chat" else {}
        return httpx.Response(200, json=reply)

    async def answer_async(self, request, **kwargs):
        response = answer(request)
        response.request = request
        return response

    def answer_sync(self, request, **kwargs):
        response = answer(request)
        response.request = request
        return response

    monkeypatch.setattr(httpx.Client, "send", answer_sync)
    monkeypatch.setattr(httpx.AsyncClient, "send", answer_async)
    return sent


@pytest.mark.parametrize(("options", "expected"), KEEP_ALIVE_CASES)
@pytest.mark.parametrize("method", ["chat", "generate"])
@pytest.mark.parametrize("stream", [False, True])
def test_sync_request_carries_only_a_declared_keep_alive(bodies, options, expected, method, stream):
    result = getattr(aimu.client(MODEL, **options), method)("hello", stream=stream)
    if stream:
        list(result)
    assert [body.get("keep_alive") for body in bodies] == [expected]


@pytest.mark.parametrize(("options", "expected"), KEEP_ALIVE_CASES)
@pytest.mark.parametrize("method", ["chat", "generate"])
@pytest.mark.parametrize("stream", [False, True])
async def test_async_request_carries_only_a_declared_keep_alive(bodies, options, expected, method, stream):
    result = await getattr(aio.client(MODEL, **options), method)("hello", stream=stream)
    if stream:
        async for _ in result:
            pass
    assert [body.get("keep_alive") for body in bodies] == [expected]


@pytest.mark.parametrize("factory", [aimu.client, aio.client], ids=["sync", "async"])
def test_keep_alive_is_settable_on_a_built_client(factory):
    """A host handed a client it did not construct (`build_agent=`) has no constructor call to pass it to."""
    client = factory(MODEL)
    assert client.model_keep_alive_seconds is None
    client.model_keep_alive_seconds = -1
    assert client._client.model_keep_alive_seconds == -1


@pytest.mark.parametrize("factory", [aimu.client, aio.client], ids=["sync", "async"])
def test_a_provider_without_keep_alive_refuses_it(factory):
    """Setting it where nothing reads it would look like it worked."""
    client = factory("ollama-openai:llama3.2:3b")
    assert not hasattr(client, "model_keep_alive_seconds")
    with pytest.raises(AttributeError, match="model_keep_alive_seconds"):
        client.model_keep_alive_seconds = -1
