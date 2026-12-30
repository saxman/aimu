"""An injected prompt keeps its provenance tag when the model call it opened does not finish.

The client appends the loop's prompt to ``messages`` before it asks the model anything, so a call that
fails, is cancelled, or is still streaming leaves the prompt in the history. Untagged there, it cannot be
told from a message the user sent.
"""

import asyncio

import pytest

from aimu import PROVENANCE_CONTINUATION, PROVENANCE_FINAL_ANSWER, PROVENANCE_KEY
from aimu.agents import Agent as SyncAgent
from aimu.aio import Agent as AsyncAgent
from aimu.models import StreamChunk, StreamingContentType
from tests.helpers import MockModelClient
from tests.helpers_aio import MockAsyncModelClient

NUDGE = "Keep going."
WRAP_UP = "Stop and answer."

# (responses before the injected call, the prompt it sends, the tag that prompt must carry)
INJECTIONS = [
    pytest.param([""], NUDGE, PROVENANCE_CONTINUATION, id="nudge"),
    pytest.param(["tool", "tool"], WRAP_UP, PROVENANCE_FINAL_ANSWER, id="wrap-up"),
]
OPTIONS = {"max_iterations": 2, "continuation_prompt": NUDGE, "final_answer_prompt": WRAP_UP}


class _FailingClient(MockModelClient):
    """Commits an injected prompt as a real client does, streams one chunk of the reply, then fails."""

    def _chat(self, user_message=None, *args, stream=False, **kwargs):
        if user_message not in (NUDGE, WRAP_UP):
            return super()._chat(user_message, *args, stream=stream, **kwargs)
        self.messages.append({"role": "user", "content": user_message})
        if not stream:
            raise RuntimeError("provider failed")
        return self._partial_reply()

    def _partial_reply(self):
        yield StreamChunk(StreamingContentType.GENERATING, "partial")
        raise RuntimeError("provider failed")


class _InterruptedAsyncClient(MockAsyncModelClient):
    """Async twin of :class:`_FailingClient`, which hangs instead of failing when ``hang`` is set."""

    hang = False

    async def _chat(self, user_message=None, *args, stream=False, **kwargs):
        if user_message not in (NUDGE, WRAP_UP):
            return await super()._chat(user_message, *args, stream=stream, **kwargs)
        self.messages.append({"role": "user", "content": user_message})
        if stream:
            return self._partial_reply()
        await self._interrupt()

    async def _partial_reply(self):
        yield StreamChunk(StreamingContentType.GENERATING, "partial")
        await self._interrupt()

    async def _interrupt(self):
        if self.hang:
            await asyncio.Event().wait()
        raise RuntimeError("provider failed")


def _tag_of(client, prompt):
    [message] = [m for m in client.messages if m["role"] == "user" and m["content"] == prompt]
    return message.get(PROVENANCE_KEY)


async def _consume(agent, streamed):
    if not streamed:
        await agent.run("go")
        return
    async for _ in await agent.run("go", stream=True):
        pass


@pytest.mark.parametrize("streamed", [False, True])
@pytest.mark.parametrize("responses, prompt, tag", INJECTIONS)
def test_sync_failed_call_leaves_the_prompt_tagged(responses, prompt, tag, streamed):
    client = _FailingClient(responses)
    agent = SyncAgent(client, **OPTIONS)

    with pytest.raises(RuntimeError, match="provider failed"):
        list(agent.run("go", stream=True)) if streamed else agent.run("go")

    assert _tag_of(client, prompt) == tag
    assert _tag_of(client, "go") is None


@pytest.mark.parametrize("streamed", [False, True])
@pytest.mark.parametrize("responses, prompt, tag", INJECTIONS)
async def test_async_failed_call_leaves_the_prompt_tagged(responses, prompt, tag, streamed):
    client = _InterruptedAsyncClient(responses)

    with pytest.raises(RuntimeError, match="provider failed"):
        await _consume(AsyncAgent(client, **OPTIONS), streamed)

    assert _tag_of(client, prompt) == tag
    assert _tag_of(client, "go") is None


@pytest.mark.parametrize("streamed", [False, True])
@pytest.mark.parametrize("responses, prompt, tag", INJECTIONS)
async def test_async_cancelled_call_leaves_the_prompt_tagged(responses, prompt, tag, streamed):
    client = _InterruptedAsyncClient(responses)
    client.hang = True
    run = asyncio.create_task(_consume(AsyncAgent(client, **OPTIONS), streamed))
    async with asyncio.timeout(5):
        while not any(m.get("content") == prompt for m in client.messages):
            await asyncio.sleep(0)
        await asyncio.sleep(0)

    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run

    assert _tag_of(client, prompt) == tag


@pytest.mark.parametrize("responses, prompt, tag", INJECTIONS)
def test_sync_prompt_is_tagged_while_its_reply_is_streaming(responses, prompt, tag):
    client = _FailingClient(responses)
    stream = SyncAgent(client, **OPTIONS).run("go", stream=True)

    next(chunk for chunk in stream if chunk.content == "partial")

    assert _tag_of(client, prompt) == tag


@pytest.mark.parametrize("responses, prompt, tag", INJECTIONS)
async def test_async_prompt_is_tagged_while_its_reply_is_streaming(responses, prompt, tag):
    """A consumer cancelled between chunks leaves the generator suspended, so no cleanup has run yet when
    it reads ``messages``."""
    client = _InterruptedAsyncClient(responses)
    stream = await AsyncAgent(client, **OPTIONS).run("go", stream=True)

    async for chunk in stream:
        if chunk.content == "partial":
            break

    assert _tag_of(client, prompt) == tag
    await stream.aclose()
