from __future__ import annotations

import logging
import threading
from collections import Counter
from contextlib import closing
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Iterator, Optional, Union

from aimu.agents._loop import _AgentLoopMixin
from aimu.agents._tool_loop import _identifying, _ToolLoop, new_run_id
from aimu.agents.base import MessageHistory, Runner
from aimu.agents.inbox import Inbox
from aimu.events import EventSink
from aimu.models.base import BaseModelClient, StreamChunk

if TYPE_CHECKING:
    from aimu.tools.groups import ToolGroup, ToolGroupState

logger = logging.getLogger(__name__)

# Between successful tool rounds the agent continues by calling chat() with no user message. The
# ``continuation_prompt`` is injected only to recover a degenerate empty turn (the model returned no
# content and no tool calls): it nudges the model to continue, with tools still enabled.
DEFAULT_CONTINUATION_PROMPT = (
    "Continue working on the task using available tools as needed. If you have the answer "
    "and don't need to use any more tools, just provide the final response."
)


@dataclass
class Agent(_AgentLoopMixin, Runner):
    """A model client wrapped in an agentic loop.

    ``model_client.chat()`` is a single turn: it issues one model request and, if the model
    requests tools, executes them and returns. This agent is the loop over that: it calls
    ``chat(task)`` and then ``chat()`` (no user message — a continuation turn on the current
    messages) until a turn makes no tool calls, or the loop has made ``max_iterations`` real
    model calls. ``max_iterations`` counts every call the bounded loop itself makes (the
    initial turn plus each continuation/tool-follow-up turn); the forced wrap-up call below
    is the one exception, since it runs after this cap and exists specifically to guarantee
    an answer once the cap is hit. No synthetic "continue" prompt is injected between
    successful tool rounds.

    Tools are plain callables in ``tools=``: functions decorated with
    ``@aimu.tools.tool`` for in-process tools, and/or ``MCPClient(...).as_tools()`` for
    cross-process FastMCP tools (each MCP tool becomes a callable). Mix them freely in
    one list, ``tools=builtin.web + mcp.as_tools()``.

    When ``system_message`` is set or ``reset_messages_on_run`` is True, the agent
    clears ``model_client.messages`` and re-applies ``system_message`` before every
    run. This isolates state when a client is shared (e.g. inside a :class:`Chain`).

    The loop guards against degenerate turns so a run never ends silently:

    - **Empty turn.** If a turn comes back with no content and no tool calls, the agent injects
      ``continuation_prompt`` (tools still enabled, so the model can resume a multi-step plan) and
      continues. These nudges are bounded by ``max_iterations`` and tagged so a UI can hide them.
    - **Cap with tools pending.** On exhausting ``max_iterations`` with a tool call still pending,
      the agent sends one forced wrap-up turn with tools disabled, so the model must synthesize an
      answer from the context it has gathered. ``final_answer_prompt`` customizes this wrap-up
      prompt; when unset a built-in default is used. This turn is *not* counted against
      ``max_iterations``. A natural finish (a real answer) is unaffected. The pending calls are
      first answered with results stating they were not executed and why (logged at ``WARNING``),
      since the wrap-up prompt is a user message and no provider accepts one on top of an
      unanswered tool call -- so the transcript stays valid to send, persist, and resume.
    - **Still degenerate after wrap-up.** If even the wrap-up yields no answer, the agent raises
      :class:`~aimu.agents.DegenerateTurnError` rather than returning empty output.

    Quick start::

        from aimu.tools import tool
        from aimu.agents import Agent
        import aimu

        @tool
        def letter_counter(word: str, letter: str) -> int:
            \"\"\"Count occurrences of a letter in a word.\"\"\"
            return word.lower().count(letter.lower())

        client = aimu.client("ollama:qwen3.5:9b")
        agent = Agent(client, "You are a helpful assistant.", tools=[letter_counter])
        print(agent.run("How many r's in strawberry?"))
    """

    model_client: BaseModelClient
    system_message: Optional[str] = None
    name: Optional[str] = None
    tools: list[Callable] = field(default_factory=list)
    # The maximum number of real model calls *the loop itself* makes: the initial turn plus
    # every continuation/tool-follow-up turn the bounded loop drives. The one deliberate
    # exception is the forced wrap-up turn below (see "Cap with tools pending" in the class
    # docstring) -- it runs one call *after* this cap is reached and is never counted against
    # it. Sync (aimu/agents/_tool_loop.py) and async (aimu/aio/_tool_loop.py) drivers both
    # implement this definition identically; see tests/test_loop_iteration_parity.py.
    max_iterations: int = 10
    continuation_prompt: str = field(default=DEFAULT_CONTINUATION_PROMPT)
    reset_messages_on_run: bool = False
    final_answer_prompt: Optional[str] = None
    deps: Optional[Any] = None
    tool_approval: Optional[Callable] = None
    thinking: Optional[Union[bool, str]] = None
    # Delivered for the run's duration via a scoped ContextVar override (see
    # BaseModelClient.events / _events_override / _effective_sink), not a mutation of
    # model_client.events -- so this is safe even when this agent's model_client is shared
    # with another concurrently running agent (e.g. every worker Agent in a Parallel built via
    # Parallel.from_client): each OS thread gets its own independent context, so one agent's
    # override can't leak into another's. The override is also scoped to this client (and
    # whatever it delegates to or from -- see _client_family), not to "any client called while
    # the scope is open": a *different* client called from inside a tool (e.g. a fresh client
    # the tool builds for itself, as make_subagent_tool does) never receives this run's sink,
    # on either surface and regardless of concurrent_tool_calls -- it falls back to its own
    # self.events, so give it an explicit events= if it needs to report anywhere. The one case
    # that still depends on the surface is a tool that calls the *same* client (e.g. reusing
    # ctx.deps): concurrent_tool_calls=True dispatches sync tools via a plain
    # ThreadPoolExecutor.submit() with no context copy, so that thread's empty context makes
    # the override invisible there even though the client matches; async's equivalent case is
    # the opposite -- see aio.Agent.events -- because asyncio.TaskGroup.create_task always
    # copies the current context. Sequential tool dispatch (the default) sees it on both
    # surfaces, since no thread/task boundary is crossed.
    # On the streamed path this scope is held open across the run generator's yields, so it is
    # torn down when that generator finishes, is closed, or is dropped. Dropping is clean here:
    # a sync generator is refcount-finalized on the thread that abandoned it, so the teardown
    # runs immediately. (The async surface has a bounded residual on that last case -- see
    # aio.Agent.events and docs/how-to/observe-a-run.md.)
    events: Optional[EventSink] = None
    # None (default): every request sends the whole conversation. Set to a callable such as
    # ``lambda msgs: trim_messages(msgs, max_tokens=8000)`` (see aimu.context) and every request of
    # every run sends what it returns instead. It decides what the model is sent, never what the
    # conversation holds: model_client.messages keeps the full history. What it leaves out is
    # announced when that changes (a ContextCompacted event for a sink, a WARNING regardless; see
    # _BaseToolLoop._compacted_request for the full rationale), judged by content, not identity. If
    # the callable raises, the run raises: a compaction that cannot be trusted to run should stop
    # the turn, not be silently skipped while the caller believes their context is being managed.
    compaction: Optional[Callable[[list[dict]], list[dict]]] = None
    inbox: Optional[Inbox] = None
    concurrent_tool_calls: bool = False
    # Tools this agent holds without advertising them until loaded (see aimu.tools.groups). A group with
    # build=None is resident: its tools are already in `tools`, and it is listed only. When any group is
    # deferred, the agent also carries available_tools and load_tools.
    tool_groups: list["ToolGroup"] = field(default_factory=list)
    _groups: Optional["ToolGroupState"] = field(default=None, init=False, repr=False)
    _group_tools: list = field(default_factory=list, init=False, repr=False)
    # concurrent_tool_calls dispatches sync tools on a thread pool, so two loads can arrive at once.
    _group_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    _last_messages: list = field(default_factory=list, init=False, repr=False)
    # What this agent's last compacted request left out, so a run announces a change in that
    # rather than re-announcing every omission an earlier run already reported.
    _compaction_omitted: Counter = field(default_factory=Counter, init=False, repr=False)
    # This agent's get_message, built on its first compacted run (see _AgentLoopMixin._run_tools).
    _history_tools: list = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.name is None:
            # Stable but unique-per-instance default. Users who need readable names
            # in messages histories should pass ``name=`` explicitly.
            self.name = f"agent-{id(self) & 0xFFFFFF:06x}"
        from aimu.tools.groups import ToolGroupState, check_core_names, check_tool_groups

        check_tool_groups(self.tool_groups, "tool_groups")
        check_core_names(self.tools, self.tool_groups, "tools")
        self._groups = ToolGroupState(self.tool_groups)
        self._group_tools = self._make_group_tools() if self._groups.has_deferred else []

    def load_tool_group(self, name: str) -> str:
        """Load a deferred tool group into this agent and return what ``load_tools`` tells the model.

        The host's route to the same load, for restoring a conversation's loads into a freshly built agent
        without a model call; the ``load_tools`` tool calls this, so both get the same text.
        """
        with self._group_lock:
            blocked = self._groups.precheck(name)
            if blocked is not None:
                return blocked
            group = self._groups.group(name)
            try:
                built = group.build()
            except Exception as exc:
                return self._groups.build_failed(group.name, exc)
            return self._record_tool_group(group.name, built)

    def record_tool_group(self, name: str, built: list) -> str:
        """Restore a deferred group from tools the host already built.

        Return the same text as ``load_tools`` without calling the group's builder.
        """
        with self._group_lock:
            return self._record_tool_group(name, built)

    def _make_group_tools(self) -> list:
        """This instance's ``available_tools`` and ``load_tools``, closures over its own state."""
        from aimu.tools.decorator import tool

        groups = self._groups

        @tool
        def available_tools(filter: str = "") -> str:
            """List the tool groups you can use. Resident ones are already in your tools; loadable ones must
            be loaded with load_tools before their tools can be called; loaded ones are ready.

            Args:
                filter: Optional. Show only groups whose name or description contains this text.
            """
            return groups.listing(filter)

        @tool
        def load_tools(name: str) -> str:
            """Load a tool group by name so its tools can be called from your next step on. A load lasts for
            the rest of this conversation, and loading a group twice is harmless.

            Args:
                name: The group's name, as available_tools lists it.
            """
            return self.load_tool_group(name)

        return [available_tools, load_tools]

    def _group_tail(self) -> list:
        """The core tools, then loaded tools in load order: always last, so loading only appends."""
        return self._group_tools + self._groups.loaded_tools()

    def run(
        self,
        task: str,
        generate_kwargs: Optional[dict[str, Any]] = None,
        stream: bool = False,
        images: Optional[list] = None,
        tools: Optional[list[Callable]] = None,
        deps: Optional[Any] = None,
        tool_approval: Optional[Callable] = None,
        schema: Optional[type] = None,
        thinking: Optional[Union[bool, str]] = None,
        events: Optional[EventSink] = None,
        compaction: Optional[Callable[[list[dict]], list[dict]]] = None,
        inbox: Optional[Inbox] = None,
        run_id: Optional[str] = None,
        parent_run_id: Optional[str] = None,
    ) -> Union[str, Any, Iterator[StreamChunk]]:
        """Run the agentic loop. ``images`` attach only to the initial turn.

        The loop makes at most ``self.max_iterations`` real model calls (the initial turn
        plus every continuation/tool-follow-up turn), then, if a tool call is still pending
        at that cap, one additional forced wrap-up call (tools disabled) to guarantee a
        final answer -- that one call is deliberately not counted against
        ``max_iterations``. See the class docstring's "Cap with tools pending" note.

        ``tools`` is a per-run override of the agent's configured ``self.tools``: ``None``
        (default) uses them, any other value (including ``[]`` to disable Python tools for
        this run) replaces them for every ``chat()`` call in the loop and is restored
        afterward.

        ``deps`` is a per-run override of the agent's ``self.deps`` field, the value injected
        as ``ctx.deps`` into tools that declare a :class:`~aimu.tools.ToolContext` parameter.

        ``tool_approval`` is a per-run override of the agent's ``self.tool_approval`` field, the
        gate run before each tool call (``(name, arguments) -> bool``; deny appends a refusal tool
        message). Defaults to approving everything.

        ``schema`` (a dataclass or Pydantic v2 model) makes the run a single structured-output
        turn that returns a validated instance instead of looping with tools. Use it for an
        agent whose job is to return a typed object (e.g. a critic's verdict). It is mutually
        exclusive with the tool-calling loop. With ``stream=True`` the run yields
        :class:`StreamChunk`s (thinking/generation) ending in a terminal ``DONE`` chunk carrying
        ``{"result": <object>}``; the object is also on ``model_client.last_structured``.

        ``thinking`` is a per-run override of the agent's ``self.thinking`` field, the portable
        reasoning control (``True``/``False``/``"low"``/``"medium"``/``"high"``). ``None``
        (default) uses the field. The effective value is applied to *every* model turn the run
        makes, including the continuation nudge and the forced wrap-up, so effort is uniform
        across the run. It is the public argument, so the model client validates it and warns
        once if its model cannot honour it; the agent itself makes no capability decisions.

        ``events`` is a per-run override of the agent's ``self.events`` field: a callable taking
        one :class:`~aimu.events.RunEvent` (see :mod:`aimu.events`). ``None`` (default) uses the
        field. The resolved sink is installed as the *active* sink for the run's duration via a
        scoped ``contextvars.ContextVar`` override (restored afterward, even if the run raises),
        so the client's own turn events reach it alongside the loop's own
        :class:`~aimu.events.RunStarted` / :class:`RunFinished` / :class:`ToolCalled` /
        :class:`ToolDenied`, every one stamped with this agent's name and the current loop
        iteration. **Safe across agents that share a ``model_client`` and run concurrently**
        (e.g. every worker ``Agent`` in a :class:`~aimu.agents.Parallel` built via
        ``Parallel.from_client``): the override lives in a per-execution-context ``ContextVar``,
        not a mutation of the client, so each concurrently-running agent's OS thread gets its
        own independent copy and cannot clobber another's. It is also scoped to this specific
        client (and whatever it delegates to or from), not to any client called while the scope
        is open: a **different** client called from inside a tool (e.g. a fresh client the tool
        builds for itself, as ``make_subagent_tool`` does) never receives this run's sink, on
        either surface and regardless of ``concurrent_tool_calls`` -- it falls back to its own
        ``self.events``, so give it an explicit ``events=`` if it needs to report anywhere. The
        one case that still depends on the surface is a tool that calls the **same** client
        (e.g. reusing ``ctx.deps``): ``concurrent_tool_calls=True`` dispatches sync tools via a
        plain ``ThreadPoolExecutor.submit()`` with no context copy, so that thread's empty
        context makes the override invisible there even though the client matches;
        ``aio.Agent.run(events=...)``'s equivalent case is the opposite, since
        ``asyncio.TaskGroup.create_task`` always copies the current context -- see its
        docstring. Sequential tool dispatch (the default) sees it on both surfaces, since no
        thread/task boundary is crossed.

        ``compaction`` is a per-run override of the agent's ``self.compaction`` field: a
        callable applied to the conversation before every model turn the run makes (see
        :mod:`aimu.context` for ``trim_messages`` / ``summarize_messages``). ``None``
        (default) uses the field. Not used by the ``schema=`` structured-output path, which
        makes a single model turn rather than running the tool loop.

        ``inbox`` is a per-run override of the agent's ``self.inbox`` field: an
        :class:`~aimu.agents.inbox.Inbox` source of user messages that arrive while the run is
        in progress. The loop opens one reader from it at the run's start and drains that reader once
        per round; whatever it gets is sent as that round's user message. A delivered message resets
        the round budget. Not used by the ``schema=`` structured-output path, which makes a single
        model turn rather than running the tool loop, so there is no round boundary to drain at and
        no reader is ever opened.

        ``run_id`` names this run on every event it emits; one is generated (``<name>-<8 hex>``)
        when omitted (an empty string counts as omitted). ``parent_run_id`` names the run that started this one, stamped on every
        event too; AIMU's spawn tools pass it (from ``ToolContext.run_id``), and anything else
        that starts an agent from inside a tool should do the same, or the child is unparented.
        """
        thinking = thinking if thinking is not None else self.thinking
        events = events if events is not None else self.events
        compaction = compaction if compaction is not None else self.compaction
        inbox = inbox if inbox is not None else self.inbox
        run_id = run_id or new_run_id(self.name)
        if schema is not None:
            events = _identifying(events, run_id, parent_run_id)
            if stream:
                return self._run_structured_streamed(
                    task, generate_kwargs, images, deps, tool_approval, schema, thinking, events
                )
            self._prepare_run(deps, tool_approval)
            try:
                with self._structured_run_events(task, events):
                    with self.model_client._events_override(self._structured_sink(events)):
                        return self.model_client.chat(
                            task, generate_kwargs=generate_kwargs, images=images, schema=schema, thinking=thinking
                        )
            finally:
                self._last_messages = list(self.model_client.messages)
        if stream:
            return self._run_streamed(
                task,
                generate_kwargs,
                images=images,
                tools=tools,
                deps=deps,
                tool_approval=tool_approval,
                thinking=thinking,
                events=events,
                compaction=compaction,
                inbox=inbox,
                run_id=run_id,
                parent_run_id=parent_run_id,
            )
        self._prepare_run(deps, tool_approval)
        loop = self._make_tool_loop(
            tools, deps, tool_approval, thinking, events, compaction, inbox, run_id, parent_run_id
        )
        try:
            return loop.run(task, generate_kwargs=generate_kwargs, images=images)
        finally:
            self._last_messages = list(self.model_client.messages)

    def _effective_tools(self, tools: Optional[list[Callable]]) -> list[Callable]:
        """The tool callables for this run: the ``tools=`` override, else the agent's ``self.tools``, then
        the tool-group tail (see :meth:`_group_tail`)."""
        own = list(tools) if tools is not None else list(self.tools)
        return own + self._group_tail()

    def _make_tool_loop(
        self,
        tools: Optional[list[Callable]],
        deps: Optional[Any],
        tool_approval: Optional[Callable],
        thinking: Optional[Union[bool, str]] = None,
        events: Optional[EventSink] = None,
        compaction: Optional[Callable[[list[dict]], list[dict]]] = None,
        inbox: Optional[Inbox] = None,
        run_id: Optional[str] = None,
        parent_run_id: Optional[str] = None,
    ) -> _ToolLoop:
        """Build the iterative tool-calling engine with this run's effective tools + policy."""
        from aimu.tools.approval import approve_all

        compaction = compaction if compaction is not None else self.compaction
        return _ToolLoop(
            self.model_client,
            self._run_tools(tools, compaction),  # re-read each round (SkillAgent may add skill tools mid-run)
            deps=deps if deps is not None else self.deps,
            tool_approval=tool_approval or self.tool_approval or approve_all,
            concurrent_tool_calls=self.concurrent_tool_calls,
            max_rounds=self.max_iterations,
            final_answer_prompt=self.final_answer_prompt,
            continuation_prompt=self.continuation_prompt,
            thinking=thinking,
            events=events if events is not None else self.events,
            agent_name=self.name,
            compaction=compaction,
            inbox=inbox if inbox is not None else self.inbox,
            run_id=run_id,
            parent_run_id=parent_run_id,
            compaction_omitted=self._compaction_omitted,
        )

    def _run_streamed(
        self,
        task: str,
        generate_kwargs: Optional[dict[str, Any]] = None,
        images: Optional[list] = None,
        tools: Optional[list[Callable]] = None,
        deps: Optional[Any] = None,
        tool_approval: Optional[Callable] = None,
        thinking: Optional[Union[bool, str]] = None,
        events: Optional[EventSink] = None,
        compaction: Optional[Callable[[list[dict]], list[dict]]] = None,
        inbox: Optional[Inbox] = None,
        run_id: Optional[str] = None,
        parent_run_id: Optional[str] = None,
    ) -> Iterator[StreamChunk]:
        self._prepare_run(deps, tool_approval)
        loop = self._make_tool_loop(
            tools, deps, tool_approval, thinking, events, compaction, inbox, run_id, parent_run_id
        )
        # ``closing`` mirrors the ``aclosing`` in aio.Agent._run_loop_streamed, which is load-bearing
        # there: the engine's generator holds the run's scoped event-sink override open across its
        # yields, and on the async surface merely dropping it defers teardown to the event loop's
        # asyncgen hook. Here CPython's refcounting already finalizes it the moment this frame is
        # cleared, so this is explicitness and parity rather than a fix -- it just stops the
        # teardown from depending on when the interpreter happens to collect the generator.
        try:
            with closing(loop.run_streamed(task, generate_kwargs=generate_kwargs, images=images)) as stream:
                for chunk in stream:
                    yield StreamChunk(chunk.phase, chunk.content, agent=self.name, iteration=chunk.iteration)
        finally:
            self._last_messages = list(self.model_client.messages)

    def _run_structured_streamed(
        self,
        task: str,
        generate_kwargs: Optional[dict[str, Any]],
        images: Optional[list],
        deps: Optional[Any],
        tool_approval: Optional[Callable],
        schema: type,
        thinking: Optional[Union[bool, str]] = None,
        events: Optional[EventSink] = None,
    ) -> Iterator[StreamChunk]:
        """Single structured-output turn, streamed: forward the client's chunks (thinking /
        generation / terminal DONE) tagged with this agent's name. Snapshots ``_last_messages``
        in a ``finally`` so a cancelled/partial run still records its turn."""
        self._prepare_run(deps, tool_approval)
        try:
            with (
                self._structured_run_events(task, events),
                self.model_client._events_override(self._structured_sink(events)),
            ):
                for chunk in self.model_client.chat(
                    task,
                    generate_kwargs=generate_kwargs,
                    stream=True,
                    images=images,
                    schema=schema,
                    thinking=thinking,
                ):
                    yield StreamChunk(chunk.phase, chunk.content, agent=self.name, iteration=0)
        finally:
            self._last_messages = list(self.model_client.messages)

    @property
    def messages(self) -> MessageHistory:
        return {self.name: self._last_messages}

    def as_model_client(self) -> BaseModelClient:
        """Return a :class:`BaseModelClient` view of this agent.

        Each ``chat()`` call on the returned object runs the full agent loop, looping
        until the model stops calling tools. Use this only where an API expects a
        ``BaseModelClient``. For direct use, call :meth:`run` instead.
        """
        from aimu.agents.agentic_client import _AgenticView

        return _AgenticView(self)

    @classmethod
    def from_config(cls, config: dict[str, Any], model_client: BaseModelClient) -> Agent:
        """Create an Agent from a plain dict config.

        Recognised keys: ``name``, ``system_message``, ``max_iterations``,
        ``continuation_prompt``, ``final_answer_prompt``, ``thinking``.
        """
        sm = config.get("system_message")
        return cls(
            model_client=model_client,
            system_message=sm,
            name=config.get("name"),
            max_iterations=config.get("max_iterations", 10),
            continuation_prompt=config.get("continuation_prompt", DEFAULT_CONTINUATION_PROMPT),
            final_answer_prompt=config.get("final_answer_prompt"),
            thinking=config.get("thinking"),
        )
