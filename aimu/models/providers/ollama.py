from aimu.models._internal.chat_state import outgoing_messages
from ..base import (
    ContextOverflowError,
    ModelNotInstalledError,
    StreamingContentType,
    StreamChunk,
    Model,
    BaseModelClient,
    BaseEmbeddingClient,
    EmbeddingModel,
    OllamaEmbeddingSpec,
    classproperty,
)
from .._catalog import Wire
from .._internal.generate_kwargs import Unsupported
from .._internal.endpoint import recordable_endpoint
from .._internal.image_input import _adapt_messages_for_ollama, _build_user_content_blocks, _ollama_split_message
from .._internal.thinking import pop_thinking
from .._internal.usage import stop_reason_from_ollama, usage_from_ollama

import ollama
import logging
import re
from typing import Any, Iterator, Optional, Union

logger = logging.getLogger(__name__)


class OllamaModel(Model):
    # Alibaba
    # Qwen 3.5/3.6/3.8/4 are a unified vision-language family (vision is built into the base
    # weights, not a separate -VL variant), so the plain tags serve image input. The Ollama
    # registry lists these tags with "Text, Image" capability. (Qwen3 32B/8B/4B below are the
    # older text-only generation and stay vision=False.)
    #
    # Note the name spacing: QWEN_3_8_27B is Qwen *3.8* at 27B, while QWEN_3_8B further down is
    # Qwen *3* at 8B. Both follow the catalog's "version parts, then size" scheme.
    #
    # Qwen 4 needs Ollama 0.40.21 or newer; an older server refuses the pull.
    QWEN_4_35B = Wire("qwen4:35b-a3b", structured_output=True)
    QWEN_3_8_27B = Wire("qwen3.8:27b", structured_output=True)
    QWEN_3_6_35B = Wire("qwen3.6:35b", structured_output=True)
    QWEN_3_6_27B = Wire("qwen3.6:27b", structured_output=True)
    QWEN_3_5_9B = Wire("qwen3.5:9b", structured_output=True)
    QWEN_3_32B = Wire("qwen3:32b", structured_output=True)
    QWEN_3_8B = Wire("qwen3:8b", structured_output=True)
    QWEN_3_4B = Wire("qwen3:4b", structured_output=True)
    # Google: these weights support audio; add audio=True once Ollama API exposes audio input
    GEMMA_4_E4B = Wire("gemma4:e4b", structured_output=True)
    GEMMA_4_12B = Wire("gemma4:12b", structured_output=True)
    GEMMA_4_26B = Wire("gemma4:26b", structured_output=True)
    GEMMA_4_31B = Wire("gemma4:31b", structured_output=True)
    GEMMA_3_12B = Wire("gemma3:12b", structured_output=True)
    # NVIDIA
    NEMOTRON_CASCADE_2_30B = Wire("nemotron-cascade-2:30b", structured_output=True)
    NEMOTRON_3_NANO_30B = Wire("nemotron-3-nano:30b", structured_output=True)
    NEMOTRON_3_5_LIGHTNING_30B = Wire("nemotron-3.5-lightning:30b", structured_output=True)
    NEMOTRON_3_5_BOLT_E4B = Wire("nemotron-3.5-bolt:e4b", structured_output=True)
    NEMOTRON_3_5_BOLT_74B = Wire("nemotron-3.5-bolt:74b-a9b", structured_output=True)
    NEMOTRON_3_5_SUPER_120B = Wire("nemotron-3.5-super:120b", structured_output=True)
    # Zhipu AI: doesn't use tools when expected
    GLM_4_7_FLASH_31B_Q4 = Wire("glm-4.7-flash:q4_K_M", structured_output=True)
    # OpenAI
    GPT_OSS_20B = Wire("gpt-oss:20b", structured_output=True)
    # Thinking Machines Lab
    INKLING_2_MINI = Wire("inkling-2-mini:26b-a5b", structured_output=True)
    # Mistral
    MAGISTRAL_SMALL_24B = Wire("magistral:24b", structured_output=True)
    MINISTRAL_3_14B = Wire("ministral-3:14b", structured_output=True)
    MISTRAL_7B = Wire("mistral:7b", structured_output=True)
    # Microsoft
    PHI_4_MINI_3_8B = Wire("phi4-mini:3.8b", structured_output=True)
    PHI_4_14B = Wire("phi4:14b", structured_output=True)
    # DeepSeek
    DEEPSEEK_R1_8B = Wire("deepseek-r1:8b", structured_output=True)
    # HuggingFace: tool call responses don't always look correct
    SMOLLM2_1_7B = Wire("smollm2:1.7b", structured_output=True)
    # Meta: Muse Glimmer is an agentic vision-language model (a ViT-G/14 perception encoder
    # ships in the same weights, so the plain tag serves image input) that emits channel-scoped
    # reasoning and ATEM-style XML tool calls rather than <think> tags and JSON. Ollama parses
    # both server-side and exposes them as its native thinking field and tool_calls, so all
    # three capabilities are available on this path. The Ollama registry lists the tag as
    # Text, Image + Tools + Thinking.
    MUSE_GLIMMER_30B = Wire("muse-glimmer:30b", structured_output=True)
    # Tool calling verified reliable on current Ollama builds (both models called the
    # correct tool with correct arguments across every trial). An earlier flag disabled tools
    # here after older Ollama versions emitted unreliable calls; that no longer reproduces.
    LLAMA_3_2_3B = Wire("llama3.2:3b", structured_output=True)
    LLAMA_3_1_8B = Wire("llama3.1:8b", structured_output=True)


_DROPPED_USER_TURN = "no user query found in messages"


def _raise_if_context_overflowed(exc: ollama.ResponseError, messages: list[dict]) -> None:
    """Translate Ollama's post-truncation render failure into ``ContextOverflowError``, or return.

    Ollama trims a chat request's messages to fit the runner's context window *before* rendering the
    prompt. When the trim reaches the user turn, a model whose renderer requires one (the qwen3.5
    family) rejects the result with a 500 naming the missing user query rather than the overflow that
    caused it. Left raw, that reaches a delegating agent as a tool result it reads as a transient
    failure, so it re-runs the same over-long task.

    Only a request that *did* carry a user message is translated: without one the server's wording is
    already the accurate diagnosis (the caller sent no user turn), so the caller re-raises it
    untouched. This is why the check needs the messages and not just the exception.
    """
    if _DROPPED_USER_TURN not in str(exc).lower():
        return
    if not any(message.get("role") == "user" for message in messages):
        return
    raise ContextOverflowError(
        "The request no longer fits the model's context window: Ollama trimmed the message list to "
        "fit and dropped the user turn, which this model's prompt renderer requires. Shorten the "
        "conversation, advertise fewer tools, or raise the context window "
        "(generate_kwargs={'context_length': N}, or OLLAMA_CONTEXT_LENGTH on the server)."
    ) from exc


def _ollama_endpoint(sdk_client: Any) -> Optional[str]:
    """The base URL an ``ollama.Client`` / ``ollama.AsyncClient`` resolved, for logs and errors.

    The SDK exposes no public base URL; its wrapped httpx client holds the resolved host
    (``OLLAMA_HOST`` included). Private, so read defensively: a missing attribute yields ``None``
    rather than failing the caller.
    """
    return recordable_endpoint(getattr(getattr(sdk_client, "_client", None), "base_url", None))


def _format_bytes(count: int) -> str:
    """Binary units with one decimal (``9.3 GiB``), for pull logs."""
    for unit, size in (("GiB", 1024**3), ("MiB", 1024**2), ("KiB", 1024)):
        if count >= size:
            return f"{count / size:.1f} {unit}"
    return f"{count} B"


class _PullProgress:
    """Turns an Ollama pull's progress stream into log lines; shared by the sync and async helpers.

    Ollama has no "is there an update?" endpoint, so whether a pull will download anything is only
    known once a layer reports ``completed < total``. That first event is what earns the WARNING:
    construction or ``aimu.pull`` is about to block on a download. Layers already on disk arrive
    complete and stay silent, so an up-to-date pull logs nothing above DEBUG.
    """

    def __init__(self, model_id: str, endpoint: Optional[str]):
        self.model_id = model_id
        self.endpoint = endpoint or "the default host"
        self._first: dict[str, int] = {}
        self._last: dict[str, int] = {}
        self._logged_decile: dict[str, int] = {}
        self._warned = False

    def observe(self, event: Any) -> None:
        digest, total, completed = event.digest, event.total, event.completed
        if not digest or not total or completed is None:
            return
        self._first.setdefault(digest, completed)
        self._last[digest] = completed
        if completed >= total:
            return
        if not self._warned:
            self._warned = True
            logger.warning(
                "Pulling Ollama model %r on %s: downloading a %s layer (the total download size is not "
                "known in advance).",
                self.model_id,
                self.endpoint,
                _format_bytes(total),
            )
        decile = completed * 10 // total
        if decile > self._logged_decile.get(digest, 0):
            self._logged_decile[digest] = decile
            logger.info(
                "Pulling Ollama model %r: layer %s at %d%% of %s.",
                self.model_id,
                digest[:19],
                decile * 10,
                _format_bytes(total),
            )

    def finish(self) -> None:
        transferred = sum(self._last[digest] - self._first[digest] for digest in self._last)
        if transferred:
            logger.info(
                "Pulled Ollama model %r on %s: %s downloaded.", self.model_id, self.endpoint, _format_bytes(transferred)
            )
        else:
            logger.debug("Ollama model %r on %s is already up to date.", self.model_id, self.endpoint)


def pull_ollama_model(sdk_client: Any, model_id: str) -> None:
    """Pull ``model_id`` onto the server ``sdk_client`` talks to, logging when bytes actually move.

    Ollama's own rule applies: only missing or changed layers download, so pulling an up-to-date
    model costs one registry round trip and nothing else. A pull error (an unknown tag, an
    unreachable server) propagates as the SDK raised it.
    """
    progress = _PullProgress(model_id, _ollama_endpoint(sdk_client))
    for event in sdk_client.pull(model_id, stream=True):
        progress.observe(event)
    progress.finish()


# Ollama's wording for a missing model: `model "qwen3:8b" not found, try pulling it first`.
_MODEL_NOT_FOUND = re.compile(r"\bmodel\b.*\bnot found\b", re.IGNORECASE)


def _raise_if_model_missing(exc: ollama.ResponseError, model_id: str, endpoint: Optional[str]) -> None:
    """Translate Ollama's "model not found" 404 into ``ModelNotInstalledError``, or return.

    Clients no longer pull at construction, so this is the error a caller meets when a model was
    never installed. Both the status and the wording are checked: a proxy or a wrong path also
    answers 404 ("404 page not found"), and that is not a missing model.
    """
    if exc.status_code != 404 or not _MODEL_NOT_FOUND.search(str(exc)):
        return
    raise ModelNotInstalledError(
        f"Model {model_id!r} is not installed on the Ollama server at {endpoint or 'the default host'}. "
        f'Install it with aimu.pull("ollama:{model_id}") (or `ollama pull {model_id}` on that server), '
        "or construct the client with pull=True.",
        model=model_id,
        endpoint=endpoint,
    ) from exc


# Ollama's native options. ``repeat_penalty`` is the field its SDK actually has, so the portable
# spelling is renamed into it rather than dropped. ``min_p`` has no field at all: the SDK types
# ``options`` as a pydantic ``Options`` model, which discards unknown keys on validation, so the value
# never reaches the server whatever the server supports. This is also the only backend that sizes the
# context window per request.
OLLAMA_GENERATE_KWARGS = {
    "temperature": "temperature",
    "top_p": "top_p",
    "top_k": "top_k",
    "min_p": Unsupported(
        "The ollama Python SDK's Options model has no min_p field, so the key is dropped when the "
        "request is validated. Set it in the model's Modelfile instead (PARAMETER min_p)."
    ),
    "presence_penalty": "presence_penalty",
    "repetition_penalty": "repeat_penalty",
    "max_tokens": "num_predict",
    "context_length": "num_ctx",
}


def _ollama_client_kwargs(host: Optional[str], timeout: Optional[float]) -> dict:
    """Build the ``ollama.Client`` / ``ollama.AsyncClient`` constructor kwargs.

    Unset values are omitted rather than forwarded as ``None``, so with no ``host`` the SDK's
    own resolution (``OLLAMA_HOST``, else ``127.0.0.1:11434``) stays in charge. Shared with the
    async twin and the embedding client so the omit rule and the ``/v1`` guard live in one place.
    """
    if host is not None and host.rstrip("/").endswith("/v1"):
        raise ValueError(
            f"host={host!r} points at an OpenAI-compatible endpoint. The native Ollama API is served "
            "from the server root (the SDK appends '/api/...'), so drop the '/v1' suffix. To use "
            "Ollama's OpenAI-compatible endpoint instead, use the 'ollama-openai' provider."
        )
    kwargs: dict = {}
    if host is not None:
        kwargs["host"] = host
    if timeout is not None:
        kwargs["timeout"] = timeout
    return kwargs


class OllamaClient(BaseModelClient):
    """Chat client for Ollama's native API.

    Construction does no network I/O unless ``pull=True``, which pulls the model before returning
    (downloading only what is missing or changed, logged when bytes move). Without it, a model the
    server does not have raises :class:`ModelNotInstalledError` at the first request.
    """

    MODELS = OllamaModel

    GENERATE_KWARG_SUPPORT = OLLAMA_GENERATE_KWARGS

    # DEFAULT_GENERATE_KWARGS is deliberately left at the base's empty dict: whatever neither the
    # card nor the caller sets falls through to Ollama's own server-side defaults.

    def __init__(
        self,
        model: OllamaModel,
        system_message: Optional[str] = None,
        model_keep_alive_seconds: int = 60,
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

        # TODO extend model_keep_alive_seconds to other model clients
        self.model_keep_alive_seconds = model_keep_alive_seconds
        self._client = ollama.Client(**_ollama_client_kwargs(host, timeout))
        # Opt-in: a pull re-checks the registry and downloads a newer build of an installed model,
        # which is a side effect a caller has to ask for. Runs against `host` when set.
        if pull:
            pull_ollama_model(self._client, model.value)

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

    def _generate(
        self,
        prompt: str,
        generate_kwargs: Optional[dict] = None,
        stream: bool = False,
        images: Optional[list] = None,
        audio: Optional[list] = None,
        response_format: Optional[dict] = None,
    ) -> Union[str, Iterator[StreamChunk]]:
        generate_kwargs = self._resolve_generate_kwargs(generate_kwargs)
        gen_images = self._extract_ollama_images(images)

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
            response = self._client.generate(**payload)
        except ollama.ResponseError as exc:
            _raise_if_model_missing(exc, self.model.value, self._request_endpoint())
            raise

        logger.debug("LLM raw response: %s", response)
        self.last_usage = usage_from_ollama(response)
        self._record_stop_reason(stop_reason_from_ollama(response))

        self.last_thinking = ""

        if not self.is_thinking_model:
            return response["response"]

        self.last_thinking = response.thinking

        return response.response

    @staticmethod
    def _extract_ollama_images(images: Optional[list]) -> Optional[list]:
        """Normalise vision inputs to Ollama's bare-base64 list (the generate endpoint's ``images=``).

        Reuses ``_ollama_split_message`` so the http(s)-URL rejection matches the chat path.
        """
        if not images:
            return None
        adapted = _ollama_split_message({"role": "user", "content": _build_user_content_blocks("", images)})
        return adapted.get("images")

    def _generate_streamed(
        self,
        prompt: str,
        generate_kwargs: dict,
        images: Optional[list] = None,
        response_format: Optional[dict] = None,
    ) -> Iterator[StreamChunk]:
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
            for response_part in self._client.generate(**payload):
                logger.debug("LLM raw response part: %s", response_part)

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

    def _chat(
        self,
        user_message: str,
        generate_kwargs: Optional[dict] = None,
        use_tools: bool = True,
        stream: bool = False,
        images: Optional[list] = None,
        audio: Optional[list] = None,
        response_format: Optional[dict] = None,
    ) -> Union[str, Iterator[StreamChunk]]:
        generate_kwargs, tools = self._chat_setup(user_message, generate_kwargs, use_tools, images=images, audio=audio)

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
            response = self._client.chat(**payload)
        except ollama.ResponseError as exc:
            _raise_if_model_missing(exc, self.model.value, self._request_endpoint())
            _raise_if_context_overflowed(exc, messages)
            raise

        logger.debug("LLM raw response: %s", response)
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

    def _chat_streamed(
        self, generate_kwargs: dict, tools: list, response_format: Optional[dict] = None
    ) -> Iterator[StreamChunk]:
        self.last_usage = None
        self._record_stop_reason(None)

        # Single turn. Consume the whole stream, collecting tool calls from ANY part (Ollama can
        # emit an empty transitional part before the one carrying tool_calls) and streaming only
        # non-empty content (so empty/transitional/done parts never surface as stray output).
        think = self._pop_think(generate_kwargs)
        turn: dict = {}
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
        try:
            yield from self._consume_turn(
                self._client.chat(**payload),
                turn,
            )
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
    def _consume_turn(response, out: dict) -> Iterator[StreamChunk]:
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
        for part in response:
            logger.debug("LLM raw response part: %s", part)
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


class OllamaEmbeddingModel(EmbeddingModel):
    """Catalog of Ollama embedding models (pull with ``ollama pull <id>``).

    Each member's value is an :class:`OllamaEmbeddingSpec`. ``.value`` is the Ollama
    model tag; ``.spec`` returns the full spec.
    """

    # Ollama's embed API has no query/document switch, so these prefixes are how
    # embed(input_type=...) reaches the models whose cards ask for them.
    # No member declares matryoshka_dimensions. nomic-embed-text is v1.5, which is trained for
    # 768/512/256/128/64, but nomic's recipe layer-norms before slicing and nothing confirms
    # Ollama's `dimensions` parameter does, so a width here would promise unverified quality.
    # 2048, not the 8192 nomic v1.5 reaches elsewhere: the GGUF's context_length is 2048 and
    # Ollama enforces that, ignoring the Modelfile's num_ctx 8192.
    NOMIC_EMBED_TEXT = OllamaEmbeddingSpec(
        "nomic-embed-text",
        dimensions=768,
        max_input_tokens=2048,
        query_prompt="search_query: ",
        document_prompt="search_document: ",
    )
    MXBAI_EMBED_LARGE = OllamaEmbeddingSpec(
        "mxbai-embed-large",
        dimensions=1024,
        max_input_tokens=512,
        query_prompt="Represent this sentence for searching relevant passages: ",
    )
    BGE_M3 = OllamaEmbeddingSpec("bge-m3", dimensions=1024, max_input_tokens=8192)
    ALL_MINILM = OllamaEmbeddingSpec("all-minilm", dimensions=384, max_input_tokens=512)


def _parse_embedding_model_string(s: str) -> OllamaEmbeddingSpec:
    """Resolve an ``"ollama:<model_id>"`` string to a known :class:`OllamaEmbeddingModel` spec."""
    if ":" not in s:
        raise ValueError(
            f"Ollama embedding model string must be in 'provider:model_id' form "
            f"(e.g. 'ollama:nomic-embed-text'). Got: {s!r}"
        )
    provider, model_id = s.split(":", 1)
    if provider != "ollama":
        raise ValueError(f"Only 'ollama:' provider is supported for OllamaEmbeddingClient. Got provider: {provider!r}")
    for member in OllamaEmbeddingModel:
        if member.value == model_id:
            return member.spec
    available = sorted(m.value for m in OllamaEmbeddingModel)
    raise ValueError(
        f"Unknown Ollama embedding model id {model_id!r}. AIMU supports curated models only; "
        f"pass a known id, an OllamaEmbeddingModel member, or a hand-built OllamaEmbeddingSpec. "
        f"Available ids: {available}"
    )


class OllamaEmbeddingClient(BaseEmbeddingClient):
    """Text-embedding client for a local Ollama server.

    Pass an :class:`OllamaEmbeddingModel` member, an :class:`OllamaEmbeddingSpec`, or an
    ``"ollama:<model_id>"`` string. Construction does no network I/O unless ``pull=True``, which pulls
    the model (downloading only what is missing or changed), as on :class:`OllamaClient`.

    ``host`` targets a remote Ollama server; pass the same value used for the text client, since
    embedding a corpus against one server and querying against another silently produces vectors
    from two different models.
    """

    MODELS = OllamaEmbeddingModel

    def __init__(
        self,
        model: "OllamaEmbeddingModel | OllamaEmbeddingSpec | str",
        model_kwargs: Optional[dict] = None,
        *,
        host: Optional[str] = None,
        timeout: Optional[float] = None,
        dimensions: Optional[int] = None,
        pull: bool = False,
    ):
        if isinstance(model, str):
            spec = _parse_embedding_model_string(model)
        elif isinstance(model, OllamaEmbeddingModel):
            spec = model.spec
        elif isinstance(model, OllamaEmbeddingSpec):
            spec = model
        else:
            raise TypeError(
                f"OllamaEmbeddingClient expects an OllamaEmbeddingModel member, OllamaEmbeddingSpec, "
                f"or 'ollama:<model_id>' string. Got: {type(model).__name__}"
            )
        super().__init__(model=model, model_kwargs=model_kwargs, spec=spec, dimensions=dimensions)
        self._client = ollama.Client(**_ollama_client_kwargs(host, timeout))
        if pull:
            pull_ollama_model(self._client, spec.id)

    def _embed(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
        if self._output_dimensions:
            kwargs["dimensions"] = self._output_dimensions
        try:
            response = self._client.embed(model=self.spec.id, input=texts, **kwargs)
        except ollama.ResponseError as exc:
            _raise_if_model_missing(exc, self.spec.id, _ollama_endpoint(self._client))
            raise
        return [list(vector) for vector in response["embeddings"]]

    def __repr__(self) -> str:
        return f"OllamaEmbeddingClient(model={self.spec.id!r})"
