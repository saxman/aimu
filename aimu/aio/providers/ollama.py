"""Async Ollama client using ``ollama.AsyncClient``."""

from __future__ import annotations

from aimu.models._internal.chat_state import outgoing_messages
import asyncio
import logging
from typing import AsyncIterator, Optional, Union

import ollama

from aimu.models._internal.image_input import _adapt_messages_for_ollama
from aimu.models._internal.thinking import pop_thinking
from aimu.models._internal.usage import stop_reason_from_ollama, usage_from_ollama
from aimu.models.base import Model, StreamChunk, StreamingContentType, classproperty
from aimu.models.providers.ollama import (
    OLLAMA_GENERATE_KWARGS,
    OllamaClient,
    OllamaModel,
    _PullProgress,
    _ollama_client_kwargs,
    _ollama_endpoint,
    _raise_if_context_overflowed,
    _raise_if_model_missing,
)

from .._base import AsyncBaseModelClient

logger = logging.getLogger(__name__)


async def apull_ollama_model(sdk_client: ollama.AsyncClient, model_id: str) -> None:
    """Async twin of :func:`aimu.models.providers.ollama.pull_ollama_model`; logs identically."""
    progress = _PullProgress(model_id, _ollama_endpoint(sdk_client))
    async for event in await sdk_client.pull(model_id, stream=True):
        progress.observe(event)
    progress.finish()


class AsyncOllamaClient(AsyncBaseModelClient):
    """Async Ollama client. Mirrors :class:`OllamaClient` using ``ollama.AsyncClient``.

    With ``pull=True`` the model is pulled before the first request rather than in the constructor,
    which cannot await and where a download would block the event loop. Concurrent first requests
    share one pull, and a pull that fails is retried by the next request.
    """

    MODELS = OllamaModel

    GENERATE_KWARG_SUPPORT = OLLAMA_GENERATE_KWARGS

    # DEFAULT_GENERATE_KWARGS is deliberately left at the base's empty dict: whatever neither the
    # card nor the caller sets falls through to Ollama's own server-side defaults.

    def __init__(
        self,
        model: OllamaModel,
        system_message: Optional[str] = None,
        model_keep_alive_seconds: Optional[int] = None,
        timeout: Optional[float] = None,
        max_retries: Optional[int] = None,
        *,
        host: Optional[str] = None,
        pull: bool = False,
    ):
        super().__init__(model, None, system_message)

        if max_retries is not None:
            raise ValueError(
                "Ollama's native client has no request-retry support. Omit max_retries, "
                "or use the 'ollama-openai' provider, which routes through the OpenAI SDK and supports it."
            )

        self.model_keep_alive_seconds = model_keep_alive_seconds
        self._client = ollama.AsyncClient(**_ollama_client_kwargs(host, timeout))
        self._pull_pending = pull
        self._pull_lock: Optional[asyncio.Lock] = None

    async def _ensure_pulled(self) -> None:
        if not self._pull_pending:
            return
        if self._pull_lock is None:
            self._pull_lock = asyncio.Lock()
        async with self._pull_lock:
            if self._pull_pending:
                await apull_ollama_model(self._client, self.model.value)
                self._pull_pending = False

    def _request_endpoint(self) -> Optional[str]:
        return _ollama_endpoint(self._client)

    @classproperty
    def THINKING_MODELS(cls) -> list[Model]:  # noqa: N805
        return [m for m in cls.MODELS if m.supports_thinking]

    @classproperty
    def TOOL_MODELS(cls) -> list[Model]:  # noqa: N805
        return [m for m in cls.MODELS if m.supports_tools]

    @classproperty
    def VISION_MODELS(cls) -> list[Model]:  # noqa: N805
        return [m for m in cls.MODELS if m.supports_vision]

    @classproperty
    def AUDIO_MODELS(cls) -> list[Model]:  # noqa: N805
        return [m for m in cls.MODELS if m.supports_audio]

    @classproperty
    def STRUCTURED_MODELS(cls) -> list[Model]:  # noqa: N805
        return [m for m in cls.MODELS if m.supports_structured_output]

    def _pop_think(self, generate_kwargs: dict) -> Union[bool, str]:
        """Remove the resolved thinking request and return Ollama's ``think`` value.

        Ollama's SDK accepts a bool or one of "low"/"medium"/"high", which is exactly the
        portable vocabulary, so no mapping is needed.
        """
        resolved = pop_thinking(generate_kwargs)
        if resolved is None:
            return self.is_thinking_model
        return resolved.level if resolved.level is not None else resolved.enabled

    async def _generate(
        self,
        prompt: str,
        generate_kwargs: Optional[dict] = None,
        stream: bool = False,
        images: Optional[list] = None,
        audio: Optional[list] = None,
        response_format: Optional[dict] = None,
    ) -> Union[str, AsyncIterator[StreamChunk]]:
        await self._ensure_pulled()
        generate_kwargs = self._resolve_generate_kwargs(generate_kwargs)
        gen_images = OllamaClient._extract_ollama_images(images)

        if stream:
            return self._generate_streamed(prompt, generate_kwargs, images=gen_images, response_format=response_format)

        think = self._pop_think(generate_kwargs)
        payload = {
            "model": self.model.value,
            "prompt": prompt,
            "images": gen_images,
            "options": generate_kwargs,
            "think": think,
            "keep_alive": self.model_keep_alive_seconds,
            "format": response_format,
        }
        self._record_request(payload)
        try:
            response = await self._client.generate(**payload)
        except ollama.ResponseError as exc:
            _raise_if_model_missing(exc, self.model.value, self._request_endpoint())
            raise
        self.last_usage = usage_from_ollama(response)
        self._record_stop_reason(stop_reason_from_ollama(response))

        self.last_thinking = ""
        if not self.is_thinking_model:
            return response["response"]
        self.last_thinking = response.thinking
        return response.response

    async def _generate_streamed(
        self,
        prompt: str,
        generate_kwargs: dict,
        images: Optional[list] = None,
        response_format: Optional[dict] = None,
    ) -> AsyncIterator[StreamChunk]:
        think = self._pop_think(generate_kwargs)
        payload = {
            "model": self.model.value,
            "prompt": prompt,
            "images": images,
            "options": generate_kwargs,
            "stream": True,
            "think": think,
            "keep_alive": self.model_keep_alive_seconds,
            "format": response_format,
        }
        self._record_request(payload)

        self.last_thinking = ""
        self.last_usage = None
        self._record_stop_reason(None)
        response_part = None
        # The SDK raises when the stream is first advanced, not at the call, so the iteration is
        # inside the try.
        try:
            async for response_part in await self._client.generate(**payload):
                if response_part.thinking:
                    self.last_thinking += response_part.thinking
                    yield StreamChunk(StreamingContentType.THINKING, response_part.thinking)
                yield StreamChunk(StreamingContentType.GENERATING, response_part["response"])
        except ollama.ResponseError as exc:
            _raise_if_model_missing(exc, self.model.value, self._request_endpoint())
            raise

        # The final part (done=true) carries the eval counts.
        if response_part is not None:
            self.last_usage = usage_from_ollama(response_part)
            self._record_stop_reason(stop_reason_from_ollama(response_part))

    async def _chat(
        self,
        user_message: Optional[str] = None,
        generate_kwargs: Optional[dict] = None,
        use_tools: bool = True,
        stream: bool = False,
        images: Optional[list] = None,
        audio: Optional[list] = None,
        response_format: Optional[dict] = None,
    ) -> Union[str, AsyncIterator[StreamChunk]]:
        # Before setup, so a failed pull leaves no user turn behind in the history.
        await self._ensure_pulled()
        generate_kwargs, tools = await self._chat_setup(
            user_message, generate_kwargs, use_tools, images=images, audio=audio
        )

        if stream:
            return self._chat_streamed(generate_kwargs, tools, response_format=response_format)

        think = self._pop_think(generate_kwargs)
        messages = _adapt_messages_for_ollama(outgoing_messages(self))
        payload = {
            "model": self.model.value,
            "messages": messages,
            "options": generate_kwargs,
            "tools": tools,
            "think": think,
            "keep_alive": self.model_keep_alive_seconds,
            "format": response_format,
        }
        self._record_request(payload)
        try:
            response = await self._client.chat(**payload)
        except ollama.ResponseError as exc:
            _raise_if_model_missing(exc, self.model.value, self._request_endpoint())
            _raise_if_context_overflowed(exc, messages)
            raise
        self.last_usage = usage_from_ollama(response)
        self._record_stop_reason(stop_reason_from_ollama(response))

        # Single turn: if the model called tools, execute them and return. The model's response
        # to the tool results comes on the next chat() call (the loop lives in Agent).
        if response["message"].tool_calls:
            tool_calls = [
                {"name": tc.function.name, "arguments": tc.function.arguments} for tc in response["message"].tool_calls
            ]
            content = response["message"].content or ""
            self._record_tool_calls(tool_calls, content=content)
            if response["message"].thinking:
                self.messages[-1]["thinking"] = response["message"].thinking
            return content

        self._append_message({"role": response["message"].role, "content": response["message"].content})
        if response["message"].thinking:
            self.messages[-1]["thinking"] = response["message"].thinking
        return response["message"].content

    async def _chat_streamed(
        self, generate_kwargs: dict, tools: list, response_format: Optional[dict] = None
    ) -> AsyncIterator[StreamChunk]:
        self.last_usage = None
        self._record_stop_reason(None)

        think = self._pop_think(generate_kwargs)
        messages = _adapt_messages_for_ollama(outgoing_messages(self))
        payload = {
            "model": self.model.value,
            "messages": messages,
            "options": generate_kwargs,
            "tools": tools,
            "stream": True,
            "think": think,
            "keep_alive": self.model_keep_alive_seconds,
            "format": response_format,
        }
        self._record_request(payload)

        async def _open():
            return await self._client.chat(**payload)

        # Single turn. Consume the whole stream, collecting tool calls from ANY part (Ollama can
        # emit an empty transitional part before the one carrying tool_calls) and streaming only
        # non-empty content (so empty/transitional/done parts never surface as stray output).
        turn: dict = {}
        try:
            async for chunk in self._consume_turn(await _open(), turn):
                yield chunk
        except ollama.ResponseError as exc:
            _raise_if_model_missing(exc, self.model.value, self._request_endpoint())
            _raise_if_context_overflowed(exc, messages)
            raise
        if turn["last_part"] is not None:
            self.last_usage = usage_from_ollama(turn["last_part"])
            self._record_stop_reason(stop_reason_from_ollama(turn["last_part"]))

        # If the model called tools, execute them and return; the response to the tool results
        # comes on the next chat() call (the loop lives in Agent). No follow-up turn here.
        if turn["tool_calls"]:
            msgs_before = len(self.messages)
            self._record_tool_calls(turn["tool_calls"], content=turn["content"])
            if turn["thinking"]:
                self.messages[msgs_before]["thinking"] = turn["thinking"]
            return

        message = {"role": turn["role"], "content": turn["content"]}
        if turn["thinking"]:
            message["thinking"] = turn["thinking"]
        self._append_message(message)

    @staticmethod
    async def _consume_turn(response, out: dict) -> AsyncIterator[StreamChunk]:
        """Stream one Ollama turn: yield THINKING and non-empty GENERATING chunks, and record
        ``thinking`` / ``content`` / ``tool_calls`` / ``role`` / ``last_part`` into ``out``.

        Collecting tool_calls across every part (not just the first non-thinking one) is what
        makes a tool call survive an empty transitional part; skipping empty content keeps the
        per-part empty ``done`` chunk from rendering as a stray response.
        """
        thinking = content = ""
        role = "assistant"
        tool_calls: list = []
        last_part = None
        async for part in response:
            msg = part["message"]
            last_part = part
            if msg.role:
                role = msg.role
            if msg.thinking:
                thinking += msg.thinking
                yield StreamChunk(StreamingContentType.THINKING, msg.thinking)
            if msg.tool_calls:
                tool_calls.extend(
                    {"name": tc.function.name, "arguments": tc.function.arguments} for tc in msg.tool_calls
                )
            if msg.content:
                content += msg.content
                yield StreamChunk(StreamingContentType.GENERATING, msg.content)
        out.update(thinking=thinking, content=content, tool_calls=tool_calls, role=role, last_part=last_part)
