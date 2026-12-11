"""Async equivalents of :mod:`aimu.tools.builtin`.

Re-exports every sync tool from the sync module (the async client dispatches them
through :func:`asyncio.to_thread`) and provides an async-native ``generate_image``
streaming tool that yields :class:`~aimu.models.StreamChunk` progress chunks during
generation.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Callable, Optional, Protocol, Union

from aimu.agents._tool_loop import new_run_id
from aimu.events import EventSink
from aimu.models import ContextOverflowError, ModelNotInstalledError, StreamChunk, StreamingContentType
from aimu.tools.builtin import (  # noqa: F401 (re-exports)
    DEFAULT_SUBAGENT_SYSTEM_MESSAGE,
    calculate,
    compute,
    convert_time,
    echo,
    fs,
    get_current_date_and_time,
    get_weather,
    get_web_content,
    get_webpage_html,
    list_directory,
    make_collection_tools,
    make_command_tool,
    make_document_tools,
    make_memory_tools,
    make_page_tools,
    make_retrieval_tool,
    make_web_tools,
    misc,
    read_file,
    time,
    web_search,
    web,
    wikipedia,
)
from aimu.tools.builtin import _reference_image_path, _require_reference_support
from aimu.tools.builtin import (
    _check_built_agent,
    _check_builder_config,
    _RunEndingWatch,
    _subagent_docstring,
    _subagent_missing_model_result,
    _subagent_overflow_result,
    _subagent_result,
    _validate_subagent_config,
)
from aimu.tools.context import ToolContext
from aimu.tools.decorator import tool

if TYPE_CHECKING:
    # Type-annotation-only, mirroring the sync twin's reason: this module already has `from
    # __future__ import annotations`, so a module-level import here is unnecessary rather than unsafe,
    # but there is no reason to pay for it when the sync twin's identical import has to avoid it.
    from aimu.agents.inbox import Inbox
    from aimu.aio._base import AsyncBaseModelClient
    from aimu.aio.agent import Agent
    from aimu.models import BaseModelClient, Model

logger = logging.getLogger(__name__)


class SubagentObserver(Protocol):
    """Display hook for one sub-agent spawn, so a front end can show its work as it happens.

    Passing an observer to :func:`make_async_subagent_tool` switches the spawn to a streamed child
    run: every chunk is forwarded here while the tool's return value stays the child's final answer.
    The spawn tool itself remains a plain (non-streaming) tool, so concurrent spawns still overlap
    under the parent's ``concurrent_tool_calls``. Callbacks are display-only; an exception raised by
    one is logged and swallowed rather than failing the spawn.

    Attaching an observer is therefore not purely additive: an observed spawn issues its model calls
    through the provider's *streaming* request path, where an unobserved one uses the non-streaming
    path. The answer is the same either way, but any behavior that differs between a provider's two
    request paths applies to observed spawns.
    """

    async def spawned(self, spawn_id: str, agent_type: Optional[str], task: str) -> None:
        """A sub-agent has been built for ``task``. ``agent_type`` is None in generic (untyped) mode."""

    async def chunk(self, spawn_id: str, chunk: StreamChunk) -> None:
        """One chunk from the child's streamed run."""

    async def finished(self, spawn_id: str, result: str, error: Optional[BaseException]) -> None:
        """The spawn ended. ``result`` is the final (or partial, on failure) generated text, and
        ``error`` is the exception that ended it, including a ``CancelledError``."""


async def _notify_observer(observer: SubagentObserver, name: str, *args) -> None:
    """Call one named callback on a display-only observer, logging rather than propagating its failure.

    The observer and the method name are passed separately, rather than an already-resolved callable,
    so that both failure modes stay inside this guard instead of at the call site, where nothing would
    catch them and a display hook would break the spawn: a partial observer (the Protocol is satisfied
    structurally, so implementing only some callbacks is a realistic input) missing ``name`` entirely,
    and a callback with the wrong signature (the seam-drift case: an observer written against an older
    parameter list).
    """
    callback = getattr(observer, name, None)
    if callback is None:
        logger.warning("A sub-agent observer has no %r callback; skipping.", name)
        return
    try:
        await callback(*args)
    except Exception:
        logger.warning("A sub-agent observer callback failed; continuing the spawn.", exc_info=True)


async def _run_observed(
    agent,
    agent_type: Optional[str],
    task: str,
    observer: SubagentObserver,
    *,
    run_id: str,
    parent_run_id: Optional[str],
    events: Optional[EventSink] = None,
) -> str:
    """Run one spawn streamed, reporting it to ``observer``, and return the child's final answer.

    ``parts`` is cleared whenever the child's loop advances an iteration, so the return value is the
    final answer rather than every intermediate tools-only response concatenated -- which is what
    keeps this path's result identical to the non-streamed one.

    ``run_id`` is reported as the ``spawn_id``, so a host keyed on the spawn reads the same value off
    every event of the child's run. ``events`` is that run's sink, the spawn's ``_RunEndingWatch``, so
    this path learns how the child ended exactly as the unobserved one does. It defaults to None, which
    leaves the child on its own ``events``, because hosts drive this helper directly in their tests.
    """
    spawn_id = run_id
    await _notify_observer(observer, "spawned", spawn_id, agent_type, task)
    parts: list[str] = []
    iteration = 0
    error: Optional[BaseException] = None
    try:
        async for chunk in await agent.run(
            task, stream=True, run_id=run_id, parent_run_id=parent_run_id, events=events
        ):
            if chunk.iteration > iteration:
                iteration = chunk.iteration
                parts.clear()
            if chunk.phase == StreamingContentType.GENERATING and isinstance(chunk.content, str):
                parts.append(chunk.content)
            await _notify_observer(observer, "chunk", spawn_id, chunk)
        return "".join(parts)
    except BaseException as exc:  # including CancelledError: the observer must hear about it
        error = exc
        raise
    finally:
        await _notify_observer(observer, "finished", spawn_id, "".join(parts), error)


_async_image_client = None


def _get_async_image_client():
    """Lazy singleton :class:`AsyncImageClient` for the async built-in tool.

    Reads ``AIMU_IMAGE_MODEL`` from the environment. Raises ``ValueError`` if it is
    unset (no model is downloaded implicitly). Accepts any model string supported by
    :func:`aimu.aio.image_client`: ``"hf:..."`` / ``"gemini:..."``.
    """
    global _async_image_client
    if _async_image_client is None:
        import aimu
        from aimu.aio import image_client as _aio_image_client

        _async_image_client = _aio_image_client(aimu.image_client())  # resolves AIMU_IMAGE_MODEL or raises
    return _async_image_client


async def _astream_image(client, prompt: str, reference_image: Optional[str], **generate_kwargs):
    """Async twin of the sync ``_stream_image``: yield one streamed generation's chunks.

    The final chunk's ``content["result"]`` is the saved path, which the tool-loop engine's
    ``_dispatch_streamed`` takes as the tool response (async generators carry no return value).
    """
    if reference_image:
        _require_reference_support(client)
        generate_kwargs["reference_image"] = _reference_image_path(reference_image)
    async for chunk in await client.generate(prompt, format="path", stream=True, **generate_kwargs):
        yield chunk


@tool
async def generate_image(prompt: str, reference_image: Optional[str] = None):
    """Generate an image from a text prompt and return the saved file path.

    Pass reference_image to guide the new image by an existing one, for example to refine
    an image an earlier call generated. Not every image model accepts one.

    **Streaming async tool**: async generator yielding
    :attr:`~aimu.models.StreamingContentType.IMAGE_GENERATING` chunks during
    denoising. When dispatched by ``aio.Agent.run(stream=True)``, chunks flow
    through the agent's own stream and into the UI live.

    Uses an :class:`aimu.aio.AsyncImageClient`. The model is controlled by
    ``AIMU_IMAGE_MODEL`` (required; the tool raises if it is unset). Use
    :func:`make_async_image_tool` to override the client, opt into
    ``preview_every=N`` intermediate previews, or advertise ``reference_image``
    only when the model can use one.

    A reference image must be a single file under the output directory this tool saves to.

    Args:
        prompt: A description of the desired image.
        reference_image: Optional path to one image this tool generated earlier (the path it returned), used as a starting point. Only images under the output directory are accepted.
    """
    async for chunk in _astream_image(_get_async_image_client(), prompt, reference_image):
        yield chunk


def make_async_image_tool(client, *, preview_every: Optional[int] = None):
    """Build an async streaming ``generate_image`` tool bound to a specific client.

    Pass a sync :class:`aimu.BaseImageClient` (e.g.
    :class:`HuggingFaceImageClient`, :class:`GeminiImageClient`), which will be
    wrapped automatically, or an existing :class:`aimu.aio.AsyncImageClient`.
    ``preview_every=N`` opts into intermediate denoised-image previews (HF only;
    Gemini ignores it). As with the sync :func:`aimu.tools.builtin.make_image_tool`,
    ``reference_image`` is advertised only when ``client.spec.supports_reference_image``
    is true, and is limited to one file under ``aimu.paths.output``.
    """
    from aimu.aio import image_client as _aio_image_client
    from aimu.aio.image import AsyncImageClient
    from aimu.models.base import BaseImageClient

    if isinstance(client, BaseImageClient):
        client = _aio_image_client(client)
    elif not isinstance(client, AsyncImageClient):
        # Permit the per-provider async classes (AsyncHuggingFaceImageClient,
        # AsyncGeminiImageClient) directly; they expose .generate() too.
        pass

    if client.spec.supports_reference_image:

        @tool
        async def generate_image(prompt: str, reference_image: Optional[str] = None):
            """Generate an image from a text prompt and return the saved file path.

            Pass reference_image to guide the new image by an existing one, for example to
            refine an image an earlier call generated. Yields progress chunks.

            Args:
                prompt: A description of the desired image.
                reference_image: Optional path to one image this tool generated earlier (the path it returned), used as a starting point. Only images under the output directory are accepted.
            """
            async for chunk in _astream_image(client, prompt, reference_image, preview_every=preview_every):
                yield chunk

    else:

        @tool
        async def generate_image(prompt: str):
            """Generate an image from a text prompt and return the saved file path.

            Async streaming tool: yields progress chunks during generation.

            Args:
                prompt: A description of the desired image.
            """
            async for chunk in _astream_image(client, prompt, None, preview_every=preview_every):
                yield chunk

    return generate_image


image = [generate_image]


def _is_in_process_model(model) -> bool:
    """True for HuggingFace / LlamaCpp enum members (which the aio surface must wrap, not construct)."""
    try:
        from aimu.models.providers.hf.text import HuggingFaceModel

        if isinstance(model, HuggingFaceModel):
            return True
    except ImportError:
        pass
    try:
        from aimu.models.providers.llamacpp import LlamaCppModel

        if isinstance(model, LlamaCppModel):
            return True
    except ImportError:
        pass
    return False


def _fresh_async_subagent_client(model):
    """Build a fresh isolated :class:`AsyncModelClient` for one spawn.

    Cloud/Ollama models are constructed directly. In-process providers (HuggingFace, LlamaCpp) can't
    be built from an enum on the aio surface, so a *fresh* sync client is wrapped per spawn (fresh
    preserves message isolation, and the process weight cache prevents a reload).

    A string model reaches :class:`AsyncModelClient` unresolved, and is resolved here only to answer
    the in-process question. That split is the point: an extended model string carries an
    ``@base_url`` and ``;flags`` that no resolved enum can hold, so resolving *for* the constructor
    would drop the endpoint and run the sub-agent against the provider default while its parent
    talked to the override. The sync twin hands its string to ``ModelClient`` for the same reason.
    """
    from aimu.aio._model_client import AsyncModelClient
    from aimu.models.model_client import resolve_model

    resolved = resolve_model(model).model if isinstance(model, str) else model
    if _is_in_process_model(resolved):
        import aimu

        return AsyncModelClient(aimu.client(resolved))
    return AsyncModelClient(model if isinstance(model, str) else resolved)


def make_async_subagent_tool(
    model: Union[str, Model, BaseModelClient],
    *,
    system_message: str = DEFAULT_SUBAGENT_SYSTEM_MESSAGE,
    tools: Optional[list[Callable]] = None,
    agent_types: Optional[dict[str, dict]] = None,
    max_depth: int = 1,
    max_iterations: int = 10,
    concurrent_tool_calls: bool = True,
    deps: Any = None,
    tool_approval: Optional[Callable] = None,
    tool_name: str = "spawn_subagent",
    observer: Optional[SubagentObserver] = None,
    events: Optional[EventSink] = None,
    compaction: Optional[Callable[[list[dict]], list[dict]]] = None,
    inbox: Optional[Inbox] = None,
    build_agent: Optional[Callable[[Optional[str], AsyncBaseModelClient], Agent]] = None,
) -> Callable:
    """Async twin of :func:`aimu.tools.builtin.make_subagent_tool`.

    Produces an ``async def spawn_subagent`` tool (``__tool_is_async__=True``) that builds a fresh,
    isolated :class:`aimu.aio.Agent` per call and awaits its ``run``. Parallelism is free: give the
    parent :class:`aimu.aio.Agent` ``concurrent_tool_calls=True`` and multiple spawn calls in one turn
    overlap under an ``asyncio.TaskGroup``. See the sync docstring for the full contract (generic vs
    typed mode, the per-spec ``"model"`` / ``"thinking"`` / ``"generate_kwargs"`` / ``"max_iterations"`` /
    ``"inbox"`` / ``"tool_groups"`` / ``"tool_approval"`` keys, ``max_depth`` recursion guard, unknown-``agent_type`` handling, and the
    ``tool_approval`` gate forwarded to every spawned sub-agent). ``build_agent`` is the same host-supplied
    builder, called synchronously with ``(agent_type, client)`` where the client is an
    :class:`~aimu.aio.AsyncBaseModelClient` and the result must be an :class:`aimu.aio.Agent` (or subclass,
    e.g. ``SkillAgent``); the sync docstring has its contract, and the returned agent goes through the same
    dispatch as AIMU's own, observer included.

    In-process providers (HuggingFace, LlamaCpp) are wrapped per spawn via a fresh sync client (the aio
    surface can't construct them from an enum); the process weight cache prevents reloading weights.

    Passing ``observer`` (a :class:`SubagentObserver`) switches each spawn to a streamed child run and
    reports it as it happens, without making this a streaming tool (which would disable the parent's
    concurrent dispatch). Nested spawns inherit it.

    ``compaction`` is the ``list[dict] -> list[dict]`` callable each spawned agent applies to every
    request, so a long-running worker sends a trimmed context rather than dying in it; a spec's own
    ``"compaction"`` key overrides it, and ``"compaction": None`` in a spec turns it off. When a child
    runs out of context anyway, the ``ContextOverflowError`` becomes a tool result attributing the full
    window to the sub-agent rather than to the caller, which is what an uncaught one would imply.

    ``events`` is the sink each spawned child reports to. It has to be passed explicitly: a spawn
    builds a fresh client per call, which is outside the client family a caller's scoped per-run
    override reaches, so a delegated run is otherwise invisible to a caller measuring the whole
    turn. Each spawn passes it to the child's ``run`` wrapped in a ``_RunEndingWatch``, which forwards
    every event and keeps the child's ``RunFinished``, so the tool can say when the round cap ended
    the child; the observed path passes the same watch to ``_run_observed``. The child ``Agent`` also
    holds it as its own ``events``, for anything that reads the field outside a run.

    ``inbox`` is the :class:`~aimu.agents.inbox.Inbox` source each spawned agent's loop drains
    for mid-run messages. Each spawn opens its own reader from it, so several concurrent spawns (or
    nested ones) sharing one source never share a cursor. A spec's own ``"inbox"`` key overrides it,
    and ``"inbox": None`` in a spec turns it off for that one specialist, read by the same
    *membership* rule as ``"compaction"``. A nested spawn tool (``max_depth > 1``) carries **this**
    factory-level source to the grandchildren it builds, never the spec-level one that happened to
    build its parent, by the same argument as ``max_iterations``: a nested tool serves the whole
    roster again, so it is built from the factory's tier rather than from one specialist's. So
    ``"inbox": None`` in a spec turns the source off for that one agent and not for anything it goes
    on to spawn. See the sync :func:`aimu.tools.builtin.make_subagent_tool`.
    """
    from aimu.models.base import BaseModelClient

    _validate_subagent_config(max_depth, agent_types, compaction, inbox)
    _check_builder_config(
        build_agent,
        agent_types,
        system_message=system_message != DEFAULT_SUBAGENT_SYSTEM_MESSAGE,
        tools=tools is not None,
        max_iterations=max_iterations != 10,
        concurrent_tool_calls=concurrent_tool_calls is not True,
        deps=deps is not None,
        tool_approval=tool_approval is not None,
        compaction=compaction is not None,
        inbox=inbox is not None,
        max_depth=max_depth != 1,
    )
    default_model = model.model if isinstance(model, BaseModelClient) else model

    def _build_client(model_override=None, generate_kwargs=None):
        client = _fresh_async_subagent_client(model_override if model_override is not None else default_model)
        if generate_kwargs:
            # Copied, not aliased: see the sync twin.
            client.default_generate_kwargs = dict(generate_kwargs)
        return client

    def _host_built_agent(agent_type: Optional[str], spec: dict):
        from aimu.aio.agent import Agent

        agent = build_agent(agent_type, _build_client(spec.get("model"), spec.get("generate_kwargs")))
        _check_built_agent(agent, Agent)
        return agent

    def _build_agent(
        sys_msg: str,
        agent_tools: Optional[list[Callable]],
        name: str,
        model_override=None,
        thinking=None,
        generate_kwargs=None,
        max_iter=None,
        compact=None,
        agent_inbox=None,
        groups=None,
        agent_approval=None,
    ):
        from aimu.aio.agent import Agent

        m = model_override if model_override is not None else default_model
        # See the sync twin: this key has a factory-level tier to fall back to, unlike thinking.
        cap = max_iterations if max_iter is None else max_iter
        child_tools = list(agent_tools or [])
        if max_depth > 1:
            # The factory-level cap, deliberately not `cap`: a nested spawn tool serves the whole roster
            # again, so it carries the factory's tier rather than the spec that happened to build it.
            child_tools.append(
                make_async_subagent_tool(
                    m,
                    system_message=system_message,
                    tools=tools,
                    agent_types=agent_types,
                    max_depth=max_depth - 1,
                    max_iterations=max_iterations,
                    concurrent_tool_calls=concurrent_tool_calls,
                    deps=deps,
                    tool_approval=tool_approval,
                    tool_name=tool_name,
                    observer=observer,
                    events=events,
                    compaction=compaction,
                    inbox=inbox,
                )
            )
        return Agent(
            _build_client(m, generate_kwargs),
            system_message=sys_msg,
            name=name,
            tools=child_tools,
            max_iterations=cap,
            concurrent_tool_calls=concurrent_tool_calls,
            deps=deps,
            tool_approval=agent_approval,
            thinking=thinking,
            events=events,
            compaction=compact,
            inbox=agent_inbox,
            tool_groups=list(groups or []),
        )

    async def _dispatch(agent, agent_type: Optional[str], task: str, parent_run_id: Optional[str]) -> str:
        """Run one spawn, turning a full child window into a tool result rather than an exception.

        The catch sits *outside* ``_run_observed`` on purpose: the observer still hears ``finished``
        with the exception, so a front end's spawn card is still marked failed, while the parent model
        gets the message that names whose context filled. Display keeps the error; the model gets the
        explanation. See :func:`aimu.tools.builtin._subagent_overflow_result`.
        """
        run_id = new_run_id(agent.name)
        watch = _RunEndingWatch(events, run_id)
        try:
            if observer is None:
                answer = await agent.run(task, run_id=run_id, parent_run_id=parent_run_id, events=watch)
            else:
                answer = await _run_observed(
                    agent, agent_type, task, observer, run_id=run_id, parent_run_id=parent_run_id, events=watch
                )
        except ContextOverflowError as exc:
            return _subagent_overflow_result(agent_type, exc)
        except ModelNotInstalledError as exc:
            return _subagent_missing_model_result(agent_type, exc)
        return _subagent_result(agent_type, answer, watch)

    if agent_types is None:

        async def spawn_subagent(task: str, ctx: Optional[ToolContext] = None) -> str:
            if build_agent is not None:
                agent = _host_built_agent(None, {})
            else:
                agent = _build_agent(
                    system_message,
                    tools,
                    name="subagent",
                    compact=compaction,
                    agent_inbox=inbox,
                    agent_approval=tool_approval,
                )
            return await _dispatch(agent, None, task, ctx.run_id if ctx is not None else None)

    else:

        async def spawn_subagent(agent_type: str, task: str, ctx: Optional[ToolContext] = None) -> str:
            spec = agent_types.get(agent_type)
            if spec is None:
                return (
                    f"Unknown agent_type {agent_type!r}. Available agent_type values: {', '.join(sorted(agent_types))}."
                )
            if build_agent is not None:
                return await _dispatch(
                    _host_built_agent(agent_type, spec), agent_type, task, ctx.run_id if ctx is not None else None
                )
            agent = _build_agent(
                spec["system_message"],
                spec.get("tools", tools),
                name=f"subagent-{agent_type}",
                model_override=spec.get("model"),
                thinking=spec.get("thinking"),
                generate_kwargs=spec.get("generate_kwargs"),
                max_iter=spec.get("max_iterations"),
                # Membership, not `.get()`: see the sync twin. A spec naming `"compaction": None` is
                # turning the factory's policy off, not omitting the key.
                compact=spec["compaction"] if "compaction" in spec else compaction,
                # Membership, not `.get()`, for the same reason: a spec naming `"inbox": None` is
                # turning the factory's source off, not omitting the key.
                agent_inbox=spec["inbox"] if "inbox" in spec else inbox,
                groups=spec.get("tool_groups"),
                # Membership, not ``.get()``: ``"tool_approval": None`` turns the factory's gate off for this
                # one specialist, which ``.get()`` cannot tell from a spec that never mentioned the key.
                agent_approval=spec["tool_approval"] if "tool_approval" in spec else tool_approval,
            )
            return await _dispatch(agent, agent_type, task, ctx.run_id if ctx is not None else None)

    spawn_subagent.__name__ = tool_name
    spawn_subagent.__qualname__ = tool_name
    spawn_subagent.__doc__ = _subagent_docstring(agent_types)
    return tool(spawn_subagent)
