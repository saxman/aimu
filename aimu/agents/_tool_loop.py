"""The iterative tool-calling engine (sync).

This is the middle layer between a pure model client and an autonomous ``Agent``. A model
client's ``chat()`` is a single turn: it advertises the tools it is given, parses any tool
calls out of the response, stores them on the assistant message, and returns — it never runs
a tool. ``_ToolLoop`` owns the *iterative tool-calling logic*: call the client, and while the
model's turn requested tools, execute them (dispatch, approval, deps injection, concurrency),
append the results, and call the client again — until a turn makes no tool calls (bounded by
``max_rounds``). It holds the tool callables and resolves tool names against them.

It is internal: the public ladder is ``chat()`` (one turn) -> ``Agent`` (autonomy + composition)
-> workflows. ``Agent`` composes a ``_ToolLoop`` per run. The async twin is
``aimu.aio._tool_loop._AsyncToolLoop``.
"""

from __future__ import annotations

import copy
import inspect
import json
import logging
import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
from typing import Any, Callable, Iterator, Optional, Union
from uuid import uuid4

from aimu.agents.inbox import Inbox
from aimu.context import count_tokens
from aimu.events import (
    ContextCompacted,
    EventSink,
    RunEnding,
    RunEvent,
    RunFinished,
    RunStarted,
    ToolCalled,
    ToolDenied,
    emit,
)
from aimu.models._internal.message_meta import PROVENANCE_CONTINUATION, PROVENANCE_FINAL_ANSWER, PROVENANCE_KEY
from aimu.models.base import StreamChunk, StreamingContentType
from aimu.tools.approval import Denied
from aimu.tools.result import ToolResult, tool_message_text

logger = logging.getLogger(__name__)


def _check_reader_arity(inbox: "Inbox", agent_name: Optional[str]) -> None:
    """Rehearse the ``reader(agent_name)`` call the loop will make, and refuse an inbox it fails on.

    A ``runtime_checkable`` Protocol tests a method's *presence*, never its signature, so a host
    carrying the 0.33.0-era zero-argument ``reader()`` satisfies both ``isinstance(x, Inbox)`` and
    ``_check_inbox`` and then fails at the one call the loop makes. Before this check that failure
    landed in ``_open_inbox``'s broad ``except``: one WARNING line, and an inbox that was inert for
    the life of every run the host made.

    Rehearsing the real call rather than asking "does ``reader`` accept an argument" is what keeps
    the check honest in both directions. It cannot refuse an implementation that would have worked
    (``def reader(self, label)``, with no default, binds fine), and it cannot accept one that will
    fail (``def reader(self, **kwargs)`` takes a keyword and not the positional the loop passes).

    Raising here rather than at the call is safe for a reason ``_open_inbox``'s docstring gives from
    the other side: a loop constructor runs before its driver emits ``RunStarted``, so nothing has
    begun that an exception would leave half-finished. ``_open_inbox`` runs *after* that emit, which
    is why its own guard stays broad and logs instead.

    It fails open on a reader ``inspect`` cannot read (a ``functools.partial`` over a C-implemented
    function, a builtin): an unreadable signature is no evidence of a wrong one, and refusing a
    conforming inbox because it is unusually constructed would be the worse error of the two. Such a
    reader is accepted unchecked and fails at the call exactly as it did before this check existed.
    """
    try:
        reader_signature = inspect.signature(inbox.reader)
    except TypeError, ValueError:
        return
    # Deliberately a second try: `bind` reports an arity mismatch with TypeError, and so does
    # `signature` on something it cannot introspect. One combined try would swallow the mismatch
    # into the fail-open branch above and leave a check that can never fire.
    try:
        reader_signature.bind(agent_name)
    except TypeError as exc:
        reader = type(inbox)
        raise TypeError(
            f"{reader.__module__}.{reader.__qualname__}.reader{reader_signature} cannot be called "
            "the way an agent's loop calls it: reader(agent), passing the name of the run opening "
            "the reader as one positional argument. Widen the signature in the class body, "
            "`def reader(self, agent=None)`, which is generally not the file the `run(inbox=...)` "
            "keyword took you to; grep for `def reader(`. The name is passed positionally, so the "
            "parameter may be called anything, and an unused label may be ignored: only its "
            "presence matters."
        ) from exc


def new_run_id(agent_name: Optional[str]) -> str:
    """A fresh run id, prefixed with the agent's name so a log line is readable on its own."""
    return f"{agent_name or 'run'}-{uuid4().hex[:8]}"


def _identifying(sink, run_id: str, parent_run_id: Optional[str]):
    """Wrap ``sink`` so every event that reaches it carries this run's identity.

    Installed once, where a run builds its sink, rather than at each of the places the loop and
    the client construct an event: the loop's own events and the client's turn events (via
    ``_attributing``, which wraps this) all pass through it. Fills only what is missing, so an
    event already identified (none today) is left alone.
    """
    if sink is None:
        return None

    def wrapped(event: RunEvent) -> None:
        updates = {}
        if event.run_id is None:
            updates["run_id"] = run_id
        if event.parent_run_id is None and parent_run_id is not None:
            updates["parent_run_id"] = parent_run_id
        sink(replace(event, **updates) if updates else event)

    return wrapped


def _attributing(sink, agent_name, iteration_getter):
    """Wrap ``sink`` so events the client emits carry the loop's attribution.

    The client emits turn events (``ModelTurnStarted`` / ``ModelTurnFinished`` /
    ``RequestPrepared``) and has no idea which agent, or which loop iteration, it is
    serving -- that would mean every provider threading an agent name and a round
    counter it should not have to know about. The loop knows both, so this stamps
    them on the way past instead.

    Only fills in what is missing (``agent is None`` / the still-default
    ``iteration == 0``): an event the loop already stamped itself (``RunStarted``,
    ``ToolCalled``, ...) never passes through this wrapper in the first place, but a
    client-emitted event that ever does carry its own attribution is left alone.
    ``iteration_getter`` is a callable, not a snapshot, so successive turns within one
    run report the round they actually happened in.
    """
    if sink is None:
        return None

    def wrapped(event: RunEvent) -> None:
        updates = {}
        if event.agent is None and agent_name is not None:
            updates["agent"] = agent_name
        if event.iteration == 0:
            updates["iteration"] = iteration_getter()
        sink(replace(event, **updates) if updates else event)

    return wrapped


# Forced wrap-up prompt used when the loop hits the round cap with tools still pending and the
# agent configured no ``final_answer_prompt``. Tools are disabled for this turn, so it asks the
# model to answer from the context it has already gathered.
#
# A run cut off here is unfinished by definition, and an answer that does not say so reads exactly
# like a finished one. Asking only for a "best final answer" invited the model to cover the gap from
# memory, so the prompt asks it to name what it did not reach, and to keep "looked and found nothing"
# apart from "never looked", which are different findings that read alike once written up.
DEFAULT_WRAP_UP_PROMPT = (
    "You have reached the tool-use limit for this task. Do not call any more tools. Give your final "
    "answer now from what you have already gathered, and say plainly which parts of the task you did "
    "not finish: keep what you checked and found nothing on apart from what you never reached, and do "
    "not fill a gap from memory."
)

# Terminal-turn classifications (shared by the sync and async loops).
TERMINAL_PENDING_TOOLS = "pending_tools"  # last turn requested tools (or a tool result trails)
TERMINAL_EMPTY = "empty"  # last assistant turn has no tool calls and no usable content
TERMINAL_HEALTHY = "healthy"  # last assistant turn is a real answer


class DegenerateTurnError(RuntimeError):
    """The loop could not obtain a real answer from the model.

    Raised when, even after a forced tools-disabled wrap-up, the model's terminal turn is still
    degenerate (empty, or still only requesting tools). Small local models occasionally emit such
    turns; raising surfaces the failure to the caller instead of returning silent empty output.
    """


class TruncatedTurnError(DegenerateTurnError):
    """The model's turn was cut off at an output limit before it produced anything usable.

    A subclass because the loop's outcome is the same -- no answer -- but the cause is not the model
    failing to answer, it is the model never getting the room to. The loop raises this *instead of*
    injecting its continuation nudge, because the nudge adds tokens to a request that already had
    none to spare: retrying makes each turn shorter than the last rather than better.
    """


def classify_terminal_turn(messages: list[dict]) -> str:
    """Classify the transcript's most recent turn as pending-tools, empty, or healthy.

    ``chat()`` is single-turn: it stores parsed tool_calls but does not execute, so the transcript
    ends in an ``assistant`` message carrying ``tool_calls`` (wants tools), a trailing ``tool``
    result (mid dispatch), an ``assistant`` message with usable content (a real answer), or an
    ``assistant`` message with neither (a degenerate empty turn). Shared by the sync and async loops.
    """
    for msg in reversed(messages):
        role = msg.get("role")
        if role == "tool":
            return TERMINAL_PENDING_TOOLS
        if role == "assistant":
            if msg.get("tool_calls"):
                return TERMINAL_PENDING_TOOLS
            content = msg.get("content")
            if content is None or (isinstance(content, str) and not content.strip()):
                return TERMINAL_EMPTY
            return TERMINAL_HEALTHY
    return TERMINAL_HEALTHY


def last_turn_called_tools(messages: list[dict]) -> bool:
    """True if the model's most recent turn ended by requesting tools.

    A trailing ``tool`` result (mid dispatch) also counts as "still working". Shared by the sync
    and async loops. Thin wrapper over :func:`classify_terminal_turn` kept for existing callers.
    """
    return classify_terminal_turn(messages) == TERMINAL_PENDING_TOOLS


def _content_key(message: dict) -> str:
    """A message's identity for compaction bookkeeping: its content, serialized, never its ``id()``."""
    return json.dumps(message, sort_keys=True, default=str)


def _take(messages: list[dict], counts: Counter) -> list[dict]:
    """The messages of *messages* that *counts* names, one per count, in order. Does not mutate *counts*."""
    wanted = Counter(counts)
    taken = []
    for message in messages:
        key = _content_key(message)
        if wanted[key] > 0:
            wanted[key] -= 1
            taken.append(message)
    return taken


def _dropped_by_content(before: list[dict], after: list[dict]) -> list[dict]:
    """Multiset diff of *before* against *after*, by JSON-serialized content, not identity.

    A compaction callable's type (``list[dict] -> list[dict]``) does not promise it only ever
    removes messages -- a plausible normalize/dedupe rebuilds every kept message into a new
    dict object (e.g. ``lambda msgs: [dict(m) for m in msgs]``). Comparing by identity
    (``id()``) would then report every message as "dropped" even though nothing was actually
    removed, which is exactly the every-request false alarm the change-only announcement in
    :meth:`_BaseToolLoop._compacted_request` exists to prevent, reached through a different door.
    Comparing by content means a rebuild-without-removal correctly yields no diff.

    Multiset (not set) semantics: matches are consumed one-for-one via a ``Counter``, so two
    identical-content messages where only one survives report exactly one drop, not zero (set
    difference would see the content as "still present") or two (a naive membership test would
    double-count). Order of *before* determines which duplicate is reported dropped, which
    doesn't matter since the messages are content-identical.
    """
    remaining = Counter(_content_key(m) for m in after)
    dropped = []
    for message in before:
        key = _content_key(message)
        if remaining[key] > 0:
            remaining[key] -= 1
        else:
            # Deep-copied: an event is a record of what happened, and these dicts are still
            # live in client.messages, where a later in-place write (the provenance tag the
            # loop stamps on an injected turn, say) would otherwise mutate an event a sink
            # has already seen.
            dropped.append(copy.deepcopy(message))
    return dropped


class _BaseToolLoop:
    """State and sync-safe helpers shared by the sync and async tool-loop engines.

    Holds only members free of ``async``/``await``: construction, tool-list resolution,
    pending-call extraction, provenance tagging, wrap-up prompt selection, argument
    coercion + ``deps`` injection, and the not-approved message. The loop drivers
    (``run`` / ``run_streamed``) and dispatch (which differ by threads vs
    ``asyncio.TaskGroup`` and sync vs ``await``) live on the concrete subclasses.
    """

    def __init__(
        self,
        model_client: Any,
        tools,
        *,
        deps: Optional[Any] = None,
        tool_approval: Optional[Callable] = None,
        concurrent_tool_calls: bool = False,
        max_rounds: int = 10,
        final_answer_prompt: Optional[str] = None,
        continuation_prompt: Optional[str] = None,
        thinking: Optional[Union[bool, str]] = None,
        events: Optional[EventSink] = None,
        agent_name: Optional[str] = None,
        compaction: Optional[Callable[[list[dict]], list[dict]]] = None,
        inbox: Optional["Inbox"] = None,
        run_id: Optional[str] = None,
        parent_run_id: Optional[str] = None,
        compaction_omitted: Optional[Counter] = None,
    ):
        # ``tools`` is either the tool-callable list, or a zero-arg callable returning it
        # (re-read each round so tools added mid-run — e.g. SkillAgent.reload_skills authoring a
        # skill callable in the same turn — are advertised and dispatchable on the next round).
        self._client = model_client
        self._tools = tools
        self._deps = deps
        self._tool_approval = tool_approval
        self._concurrent = concurrent_tool_calls
        self._max_rounds = max_rounds
        self._final_answer_prompt = final_answer_prompt
        self._continuation_prompt = continuation_prompt or DEFAULT_WRAP_UP_PROMPT
        # The public thinking= argument, not a resolved request: the client's own chat() validates
        # it against its model and warns once, so re-passing it every round is safe and silent.
        self._thinking = thinking
        # The event sink and the agent's name -- the loop is the one caller that knows both a
        # run started and which tool a policy refused, so it emits RunStarted/RunFinished and
        # ToolCalled/ToolDenied directly, stamped with the agent's name and the current round.
        self._run_id = run_id or new_run_id(agent_name)
        self._events = _identifying(events, self._run_id, parent_run_id)
        self._agent_name = agent_name
        # None (default): every request sends the whole history. Set, it decides what each
        # request of this run sends (see _compacted_request), and model_client.messages is never
        # rewritten. What it leaves out is announced whenever that changes, never silently.
        self._compaction = compaction
        # What the previous compacted request left out, as content keys. Owned by the Agent and
        # passed in, so it outlives one run: a conversation that keeps leaving the same old
        # messages out is announced when that starts, not again on every later run.
        self._compaction_omitted = compaction_omitted if compaction_omitted is not None else Counter()
        # The host's source of mid-run user messages, and this run's own cursor over it. The
        # cursor is opened once per run (see _open_inbox) rather than per call, because the
        # source hands out one per reader and a run is what a reader identifies.
        if inbox is not None:
            _check_reader_arity(inbox, agent_name)
        self._inbox = inbox
        self._inbox_reader: Optional[Callable[[], list[str]]] = None
        # Where the current round budget starts counting from. A delivered message moves it to
        # the round it landed in, which gives the loop a fresh max_rounds: the cap bounds
        # autonomous iteration, and a human message ends the autonomous stretch.
        self._budget_base = 0
        # How many times a message has moved that base, and whether the refusal has been
        # reported. Bounded for the reason _extend_budget explains: the human action a reset
        # stands for is self-limiting and a misbehaving drain is not.
        self._message_resets = 0
        self._message_cap_reported = False
        # Updated by run()/run_streamed() right before every client call, so the attributing
        # sink (see _attributing_sink) can report which round a client-emitted event happened
        # in without the client itself ever knowing about rounds.
        self._current_iteration = 0
        # The decision that ended the current run, set where the loop makes it and reported on
        # RunFinished. An exception overrides it (see _run_finished): a wrap-up that raised did not
        # end the run by wrapping up.
        self._ended_by: Optional[RunEnding] = None

    def _run_finished(self, iteration: int, result: Optional[str], error: Optional[BaseException]) -> RunFinished:
        """The ``RunFinished`` all four drivers emit, built once so they cannot report a run differently."""
        return RunFinished(
            agent=self._agent_name,
            iteration=iteration,
            result=result,
            error=error,
            ended_by="error" if error is not None else self._ended_by,
            max_iterations=self._max_rounds,
        )

    def _attributing_sink(self) -> Optional[EventSink]:
        """The sink installed on the client for the run's duration: ``self._events``, wrapped
        to fill in the agent name and current iteration the client cannot know on its own."""
        return _attributing(self._events, self._agent_name, lambda: self._current_iteration)

    def _current_tools(self) -> list[Callable]:
        return list(self._tools() if callable(self._tools) else self._tools)

    def _pending(self) -> list[tuple[dict, str]]:
        """Extract ``[( {"name","arguments"}, tool_call_id ), ...]`` from the last assistant turn.

        The provider already parsed the response and stored the assistant message with
        ``tool_calls`` (each ``{"type":"function","function":{"name","arguments"},"id"}``); the
        engine only executes them.
        """
        for msg in reversed(self._client.messages):
            if msg.get("role") == "assistant" and msg.get("tool_calls"):
                return [
                    ({"name": t["function"]["name"], "arguments": t["function"]["arguments"]}, t["id"])
                    for t in msg["tool_calls"]
                ]
            if msg.get("role") == "user":
                break
        return []

    def _raise_if_truncated(self) -> None:
        """Turn a provider's "output ran out of room" report into a typed error, with the numbers.

        Only called where the turn came back with nothing usable. A truncated turn that still carries
        an answer is a caller's own ``max_tokens`` doing its job, and is left alone.
        """
        if not getattr(self._client, "last_output_truncated", False):
            return
        usage = getattr(self._client, "last_usage", None) or {}
        counts = [
            f"{usage[key]} {label}"
            for key, label in (("input_tokens", "input"), ("output_tokens", "output"))
            if usage.get(key)
        ]
        detail = f" The request used {' and '.join(counts)} tokens." if counts else ""
        # Two causes end a turn this way, and only the counts tell them apart: the output reached its
        # max_tokens cap (any backend), or the prompt left too little of the window to generate in
        # (only where the window is sized per request). Naming context_length alone sent cloud callers,
        # whose window is fixed, after a knob their backend drops.
        raise TruncatedTurnError(
            "The model's output was cut off before it produced an answer, so there is nothing to "
            f"continue from.{detail} If the output reached its max_tokens cap, raise it "
            "(generate_kwargs={'max_tokens': N}) or lower the thinking level, which shares that cap. "
            "If the prompt filled the context window instead, shorten the conversation, advertise fewer "
            "tools, or raise context_length where the backend sizes the window per request (see "
            "docs/how-to/set-context-length.md)."
        )

    @contextmanager
    def _tagging_injected(self, provenance: Optional[str]) -> Iterator[Callable[[], None]]:
        """Tag the prompt the enclosed ``chat()`` call appends, however that call ends.

        The client appends the prompt before it asks the model anything, so a call that raises or is
        cancelled leaves it in the history, where an untagged one reads as a message the user sent. The
        tag is therefore written on the way out of the block, error or not. A streamed call also calls
        the yielded function before passing on each chunk, because a consumer cancelled between chunks
        leaves the generator suspended and may read ``messages`` before it is closed.

        ``provenance=None`` tags nothing, for a round an inbox message opened instead.
        """
        index = len(self._client.messages)

        def tag() -> None:
            messages = self._client.messages
            if provenance is not None and index < len(messages) and messages[index].get("role") == "user":
                messages[index][PROVENANCE_KEY] = provenance

        try:
            yield tag
        finally:
            tag()

    def _settle_pending_tools(self) -> None:
        """Answer any tool call the loop is about to walk away from, so the transcript stays valid.

        ``chat()`` is single-turn: it records the assistant turn's ``tool_calls`` and leaves
        execution to the loop. So reaching the round cap on a turn that requested tools leaves
        those calls with no results, and the forced wrap-up's prompt is a *user* message. Appending
        it there produces a transcript every tool-calling provider rejects: Anthropic answers 400
        ``tool_use ids were found without tool_result blocks immediately after``, and OpenAI
        requires an assistant ``tool_calls`` message be followed by tool messages. Called before
        each wrap-up, this closes the pending calls with synthesized results instead, which keeps
        the transcript valid for the wrap-up request *and* for every later resume or export of it.

        The result says the call was not executed, rather than standing in for a plausible one:
        the model is about to write a final answer, and a blank or invented result would let it
        report as gathered what was never fetched.

        No event is emitted. ``ToolDenied`` is the nearest fit in shape but means an approval
        policy refused the call, and a sink cannot tell a real denial from this one if both use it;
        the ``WARNING`` is what keeps the synthesis from being silent, matching
        :meth:`_compacted_request`'s unconditional log when a request starts leaving messages out.

        Deliberately not routed through :meth:`_pending`, whose scan walks back past an empty
        terminal turn to an *older*, already-answered tool turn. That is harmless where it is used
        (only ever called on a turn already classified as pending tools) and would be a bug here,
        since this also runs on the empty-turn path and would synthesize a duplicate result for a
        call that really did run.
        """
        answered: set[str] = set()
        tool_calls: list[dict] = []
        # The trailing run of tool results, then the single message before it: a mid-dispatch turn
        # has some results appended already, and only the calls missing from that run are stranded.
        for msg in reversed(self._client.messages):
            if msg.get("role") == "tool":
                answered.add(msg["tool_call_id"])
                continue
            if msg.get("role") == "assistant":
                tool_calls = msg.get("tool_calls") or []
            break
        stranded = [tc for tc in tool_calls if tc["id"] not in answered]
        if not stranded:
            return
        logger.warning(
            "Reached the tool-use limit with %d tool call(s) still pending (%s); recording them as "
            "not executed so the forced wrap-up has a valid transcript.",
            len(stranded),
            ", ".join(tc["function"]["name"] for tc in stranded),
        )
        for tc in stranded:
            name = tc["function"]["name"]
            self._client._append_message(
                {
                    "role": "tool",
                    "name": name,
                    "content": f"Tool '{name}' was not executed: the tool-use limit for this task was reached.",
                    "tool_call_id": tc["id"],
                }
            )

    def _wrap_up_prompt(self) -> str:
        """The forced tools-disabled wrap-up prompt: the configured one, else the built-in default."""
        return self._final_answer_prompt or DEFAULT_WRAP_UP_PROMPT

    def _boundary_chunk(self, kind: str, prompt: str, iteration: int) -> StreamChunk:
        """The chunk that opens an injected round, naming which injection this is and what was sent.

        Defined once on the base rather than in each driver because the two streamed drivers are held
        to one definition of loop semantics (``tests/test_loop_iteration_parity.py``), and because the
        pair of values is the contract: ``kind`` is the same provenance value the injected message will
        be tagged with, so a consumer reading a live stream and one reading stored messages agree on
        *which* injection happened.

        They agree on the value and not on the key. The same field is spelled three ways along the
        way out: ``PROVENANCE_KEY`` (``"provenance"``) on the message in ``client.messages``, ``kind``
        here on the chunk, and ``reason`` in :class:`~aimu.aio.channels.web.WebChannel`'s ``loop``
        frame. Re-keying this dict to ``PROVENANCE_KEY`` would close only one of those two gaps (the
        frame's ``reason`` belongs to a protocol with its own naming), so the three names are stated
        rather than merged.
        """
        return StreamChunk(
            StreamingContentType.CONTINUING,
            {"kind": kind, "prompt": prompt},
            agent=self._agent_name,
            iteration=iteration,
        )

    def _open_inbox(self) -> None:
        """Open this run's own cursor over the inbox. Called once, at the run's start.

        Guarded for the same reason the drain is, and it is the more important of the two: this
        runs *ahead* of the try/finally that emits ``RunFinished``, so a host whose ``reader()``
        raises used to end the run before it began and leave a sink holding a ``RunStarted`` with
        nothing after it. A run with no working inbox still runs.
        """
        if self._inbox is None:
            self._inbox_reader = None
            return
        try:
            self._inbox_reader = self._inbox.reader(self._agent_name)
        except Exception:
            logger.warning("Inbox could not open a reader; the run continues without one.", exc_info=True)
            self._inbox_reader = None

    def _take_message(self) -> Optional[str]:
        """Pending inbox messages as one user message, or None if there are none.

        Several messages that arrived at the same boundary are delivered together, in one round:
        they are all things the user said before the model next read anything, so splitting them
        across rounds would spend model calls to no purpose.

        Never raises into the loop, and the shape check is part of keeping that true. The inbox
        belongs to the host application, and a run that died because the host's mailbox misbehaved
        would lose work the mailbox has nothing to do with.

        A bare string is the return worth naming, because it is the one wrong shape that does not
        announce itself: ``str`` is iterable, so an unchecked comprehension accepts ``"stop"`` and
        delivers it to the model as four one-character paragraphs. That is worse than a raise.
        """
        if self._inbox_reader is None:
            return None
        try:
            pending = self._inbox_reader()
            if isinstance(pending, str) or not isinstance(pending, (list, tuple)):
                raise TypeError(f"an inbox drain must return a list of strings, got {type(pending).__name__}")
            for text in pending:
                if not isinstance(text, str):
                    raise TypeError(f"an inbox drain must return strings, got a {type(text).__name__}")
            texts = [text.strip() for text in pending if text.strip()]
        except Exception:
            logger.warning("Inbox misbehaved; the run continues without delivering its message.", exc_info=True)
            return None
        return "\n\n".join(texts) if texts else None

    def _extend_budget(self, position: int) -> None:
        """Move the round budget's base, so a message round begins a fresh ``max_rounds`` stretch.

        Capped, unlike the human action it stands for. ``max_rounds`` is the only bound on what a
        run can spend, and a drain that never advances its cursor (returning its whole list again
        instead of the unread slice, which is a one-character mistake) makes every round look like
        a fresh human message and lifts that bound entirely. The allowance is one extension per
        permitted round, which no conforming host reaches.

        Refusing an extension does not refuse the message: the text is still delivered on the call
        the loop was making anyway, and only the budget stops growing, so a host that genuinely
        messages this often degrades to a turn that ends sooner rather than one that drops input.
        """
        if self._message_resets >= self._max_rounds:
            if not self._message_cap_reported:
                self._message_cap_reported = True
                logger.warning(
                    "The inbox has extended this run's round budget %d times; refusing further extensions. "
                    "A drain returning already-delivered messages instead of the unread slice does this.",
                    self._message_resets,
                )
            return
        self._message_resets += 1
        self._budget_base = position

    def _message_chunk(self, text: str, iteration: int) -> StreamChunk:
        """The chunk that opens a message round, carrying the words the user sent.

        Deliberately not :meth:`_boundary_chunk`. That one's ``kind`` is the provenance value the
        injected message is tagged with, so a live-stream consumer and a stored-message consumer
        agree on which injection happened. An inbox message is tagged with nothing, because it
        is the user's message rather than one the loop composed, and reporting it as a
        ``CONTINUING`` injection would have a transcript attribute the user's words to the loop.
        """
        return StreamChunk(
            StreamingContentType.INBOX,
            {"text": text},
            agent=self._agent_name,
            iteration=iteration,
        )

    def _request_compaction(self) -> Optional[Callable[[list[dict]], list[dict]]]:
        """The hook this run installs on its client (``_compaction_override``), or None for none."""
        return self._compacted_request if self._compaction is not None else None

    def _compacted_request(self, messages: list[dict]) -> list[dict]:
        """What the request being built sends in place of *messages*, the conversation's full history.

        The client calls this once per request while it builds it (see
        ``aimu.models._internal.chat_state.outgoing_messages``), after the turn's own prompt has been appended, so the
        compaction sees exactly what the request would otherwise carry. Its result is sent and then
        discarded: ``model_client.messages`` is never rewritten, so nothing a compaction leaves out is
        lost, and a different compaction on a later request (a per-run override, say) can send it again.

        **What it leaves out is announced when that changes**, per principle 6: a model working from
        less than the conversation holds is the kind of quiet change that principle forbids. So when
        a request omits a message the previous one sent, a :class:`~aimu.events.ContextCompacted`
        event carries it (``dropped``) for a caller with a sink, and a ``WARNING`` is logged
        unconditionally for one without. When a request sends one the previous left out, the event
        carries it as ``restored``, logged at ``INFO``, since nothing was lost. A request that omits
        what the previous one omitted announces nothing: once a conversation is over budget every
        request is compacted, and a warning per request would train callers to ignore it. "The
        previous request" is remembered by the Agent (``compaction_omitted``), so it spans runs.

        Omission is judged by content (:func:`_dropped_by_content`), not identity, so a callable that
        rebuilds every dict without removing anything omits nothing, and a message it shortens counts
        as omitted, reported with its original content. ``before_tokens``/``after_tokens`` are AIMU's
        own estimate (:func:`aimu.context.count_tokens`) of the history and of what is sent, not
        whatever the callable counted.

        If ``compaction`` raises, the exception propagates through the request and stops the run: a
        compaction that cannot be trusted to run should stop the turn, not be skipped while the caller
        believes their context is being managed.
        """
        after = self._compaction(messages)
        omitted = _dropped_by_content(messages, after)
        now = Counter(_content_key(message) for message in omitted)
        previously = self._compaction_omitted
        newly_counts = now - previously
        restored_counts = previously - now
        dropped = _take(omitted, newly_counts)
        restored = [copy.deepcopy(message) for message in _take(after, restored_counts)]
        self._compaction_omitted.clear()
        self._compaction_omitted.update(now)
        if not dropped and not restored:
            return after
        before_tokens = count_tokens(messages)
        after_tokens = count_tokens(after)
        emit(
            self._events,
            ContextCompacted(
                agent=self._agent_name,
                iteration=self._current_iteration,
                dropped=dropped,
                before_tokens=before_tokens,
                after_tokens=after_tokens,
                restored=restored,
            ),
        )
        if dropped:
            logger.warning(
                "Compacted the request for agent '%s': %d more message(s) left out (~%d -> ~%d tokens sent, "
                "AIMU's own estimate). The history keeps them.",
                self._agent_name,
                len(dropped),
                before_tokens,
                after_tokens,
            )
        if restored:
            logger.info(
                "The request for agent '%s' sends %d message(s) its compaction had left out.",
                self._agent_name,
                len(restored),
            )
        return after

    def _tool_call_kwargs(self, fn: Callable, arguments: dict) -> dict:
        """Coerce model-supplied args to the tool's hints and inject ``ToolContext(deps)``."""
        from aimu.tools.decorator import coerce_tool_arguments

        kwargs = coerce_tool_arguments(fn, arguments)
        injected = getattr(fn, "__tool_injected__", None)
        if injected:
            from aimu.tools.context import ToolContext

            ctx = ToolContext(deps=self._deps, run_id=self._run_id)
            for name in injected:
                kwargs[name] = ctx
        return kwargs

    def _tool_message(self, tc: dict, tc_id: str, response: Any) -> dict:
        """The ``role: "tool"`` message for a call that answered *response*.

        A ``ToolResult`` carrying images becomes a content-block list, but only on a vision model: a
        text-only model is sent the text alone, a valid request where the image blocks would not be.
        See ``aimu.tools.result``.
        """
        message = {"role": "tool", "name": tc["name"], "content": str(response), "tool_call_id": tc_id}
        model = getattr(self._client, "model", None)
        if isinstance(response, ToolResult) and response.images and getattr(model, "supports_vision", False):
            message["content"] = response.content_blocks()
        return message

    def _not_approved(self, tc: dict, tc_id: str, iteration: int = 0, reason: str = "") -> dict:
        """The tool message a refused call gets, carrying the policy's *reason* when it gave one.

        A bare refusal tells the model only that something was disallowed, so its next move is
        usually the identical call; a reason is what lets it correct the argument instead. See
        ``aimu.tools.approval.Denied``.
        """
        emit(
            self._events,
            ToolDenied(
                agent=self._agent_name,
                iteration=iteration,
                name=tc["name"],
                arguments=tc["arguments"],
                reason=reason,
            ),
        )
        refusal = f"Tool '{tc['name']}' was not approved"
        return {
            "role": "tool",
            "name": tc["name"],
            "content": f"{refusal}: {reason}" if reason else f"{refusal}.",
            "tool_call_id": tc_id,
        }


class _ToolLoop(_BaseToolLoop):
    """Runs the model<->tools loop over a pure model client. See module docstring."""

    # ------------------------------------------------------------------ #
    # The loop                                                            #
    # ------------------------------------------------------------------ #

    def run(
        self,
        user_message: Optional[str] = None,
        *,
        generate_kwargs: Optional[dict[str, Any]] = None,
        images: Optional[list] = None,
    ) -> str:
        emit(self._events, RunStarted(agent=self._agent_name, iteration=0, task=user_message or ""))
        self._open_inbox()
        self._ended_by = None
        result: Optional[str] = None
        error: Optional[BaseException] = None
        last_iteration = 0
        self._current_iteration = 0
        try:
            with (
                self._client._events_override(self._attributing_sink()),
                self._client._compaction_override(self._request_compaction()),
            ):
                response = self._client.chat(
                    user_message,
                    generate_kwargs=generate_kwargs,
                    images=images,
                    tools=self._current_tools(),
                    thinking=self._thinking,
                )
                chats = 1  # ``max_rounds`` caps the total number of model turns in the loop.
                # A delivered message moves ``self._budget_base`` to the round it landed in,
                # which gives the loop a fresh ``max_rounds`` counted from there.
                while chats - self._budget_base < self._max_rounds:
                    last_iteration = chats - 1
                    state = classify_terminal_turn(self._client.messages)
                    if state == TERMINAL_PENDING_TOOLS:
                        self._dispatch(last_iteration)
                        self._current_iteration = chats
                        # After dispatch, for the tool_use/tool_result adjacency the provider requires.
                        message = self._take_message()
                        if message is not None:
                            self._extend_budget(chats)
                        response = self._client.chat(
                            message,
                            generate_kwargs=generate_kwargs,
                            tools=self._current_tools(),
                            thinking=self._thinking,
                        )
                    elif state == TERMINAL_EMPTY:
                        # A degenerate empty turn: nudge with tools still enabled so the model can
                        # resume a multi-step plan (not just answer from nothing). Unless the turn
                        # was empty because it was cut off, in which case there is nothing to resume
                        # and nudging only shrinks the next one.
                        self._raise_if_truncated()
                        self._current_iteration = chats
                        # A real user message is a better resumption than the generic nudge, so a
                        # pending one replaces it rather than queuing behind it.
                        message = self._take_message()
                        if message is not None:
                            self._extend_budget(chats)
                        # Only the loop's own prompt is tagged. An inbox message is the
                        # user's, and tagging it would report it as something the loop said.
                        injected = PROVENANCE_CONTINUATION if message is None else None
                        with self._tagging_injected(injected):
                            response = self._client.chat(
                                message if message is not None else self._continuation_prompt,
                                generate_kwargs=generate_kwargs,
                                tools=self._current_tools(),
                                thinking=self._thinking,
                            )
                    else:  # TERMINAL_HEALTHY
                        message = self._take_message()
                        if message is None:
                            self._ended_by = "answered"
                            result = response
                            return result
                        # A message that arrived while the model was producing its answer. Taking
                        # one more round rather than ending here is what makes the inbox usable at
                        # all: a turn that calls one tool and then answers offers no other window.
                        self._current_iteration = chats
                        self._extend_budget(chats)
                        response = self._client.chat(
                            message,
                            generate_kwargs=generate_kwargs,
                            tools=self._current_tools(),
                            thinking=self._thinking,
                        )
                    chats += 1

                result = self._forced_wrap_up(response, generate_kwargs)
                return result
        except BaseException as exc:
            error = exc
            raise
        finally:
            # self._current_iteration (not last_iteration) so the forced-wrap-up turn -- one
            # more real model call, made after the while loop above stops updating either
            # variable -- is reported at the round it actually happened in.
            emit(self._events, self._run_finished(self._current_iteration, result, error))

    def run_streamed(
        self,
        user_message: Optional[str] = None,
        *,
        generate_kwargs: Optional[dict[str, Any]] = None,
        images: Optional[list] = None,
    ) -> Iterator[StreamChunk]:
        emit(self._events, RunStarted(agent=self._agent_name, iteration=0, task=user_message or ""))
        self._open_inbox()
        self._ended_by = None
        error: Optional[BaseException] = None
        iteration = 0
        self._current_iteration = 0
        try:
            with (
                self._client._events_override(self._attributing_sink()),
                self._client._compaction_override(self._request_compaction()),
            ):
                yield from self._retag(
                    self._client.chat(
                        user_message,
                        generate_kwargs=generate_kwargs,
                        stream=True,
                        images=images,
                        tools=self._current_tools(),
                        thinking=self._thinking,
                    ),
                    iteration,
                )
                while iteration + 1 - self._budget_base < self._max_rounds:
                    state = classify_terminal_turn(self._client.messages)
                    if state == TERMINAL_PENDING_TOOLS:
                        yield from self._dispatch_streamed(iteration)
                        iteration += 1
                        self._current_iteration = iteration
                        # Drained after dispatch and never before: a tool result has to sit
                        # immediately after its tool_use block, so a user message slipped between
                        # them is rejected outright by the provider.
                        message = self._take_message()
                        if message is not None:
                            self._extend_budget(iteration)
                            yield self._message_chunk(message, iteration)
                        yield from self._retag(
                            self._client.chat(
                                message,
                                generate_kwargs=generate_kwargs,
                                stream=True,
                                tools=self._current_tools(),
                                thinking=self._thinking,
                            ),
                            iteration,
                        )
                    elif state == TERMINAL_EMPTY:
                        self._raise_if_truncated()  # cut off, not degenerate: a nudge cannot recover it
                        iteration += 1
                        self._current_iteration = iteration
                        # A real user message is a better resumption than the generic nudge, so a
                        # pending one replaces it rather than queuing behind it.
                        message = self._take_message()
                        if message is None:
                            yield self._boundary_chunk(PROVENANCE_CONTINUATION, self._continuation_prompt, iteration)
                        else:
                            self._extend_budget(iteration)
                            yield self._message_chunk(message, iteration)
                        # Only the loop's own prompt is tagged. An inbox message is the
                        # user's, and tagging it would report it as something the loop said.
                        injected = PROVENANCE_CONTINUATION if message is None else None
                        with self._tagging_injected(injected) as tag_injected:
                            stream = self._client.chat(
                                message if message is not None else self._continuation_prompt,
                                generate_kwargs=generate_kwargs,
                                stream=True,
                                tools=self._current_tools(),
                                thinking=self._thinking,
                            )
                            for chunk in self._retag(stream, iteration):
                                tag_injected()
                                yield chunk
                    else:  # TERMINAL_HEALTHY
                        message = self._take_message()
                        if message is None:
                            self._ended_by = "answered"
                            return
                        # A message that arrived while the model was producing its answer. Taking
                        # one more round rather than ending here is what makes the inbox usable at
                        # all: a turn that calls one tool and then answers offers no other window.
                        iteration += 1
                        self._current_iteration = iteration
                        self._extend_budget(iteration)
                        yield self._message_chunk(message, iteration)
                        yield from self._retag(
                            self._client.chat(
                                message,
                                generate_kwargs=generate_kwargs,
                                stream=True,
                                tools=self._current_tools(),
                                thinking=self._thinking,
                            ),
                            iteration,
                        )

                self._ended_by = "answered"
                if classify_terminal_turn(self._client.messages) != TERMINAL_HEALTHY:
                    self._ended_by = "wrap_up"
                    iteration += 1
                    self._current_iteration = iteration
                    # Before _tagging_injected is entered: it tags the next message appended, which
                    # must be the wrap-up prompt.
                    self._settle_pending_tools()
                    prompt = self._wrap_up_prompt()
                    yield self._boundary_chunk(PROVENANCE_FINAL_ANSWER, prompt, iteration)
                    with self._tagging_injected(PROVENANCE_FINAL_ANSWER) as tag_injected:
                        stream = self._client.chat(
                            prompt,
                            generate_kwargs=generate_kwargs,
                            stream=True,
                            use_tools=False,
                            tools=[],
                            thinking=self._thinking,
                        )
                        for chunk in self._retag(stream, iteration):
                            tag_injected()
                            yield chunk
                    if classify_terminal_turn(self._client.messages) != TERMINAL_HEALTHY:
                        self._raise_if_truncated()  # says which of the two failures this was
                        raise DegenerateTurnError(
                            "The model produced no answer (empty or tools-only turn) even after a forced wrap-up."
                        )
        except BaseException as exc:
            error = exc
            raise
        finally:
            emit(self._events, self._run_finished(iteration, None, error))

    def _forced_wrap_up(self, response: str, generate_kwargs: Optional[dict[str, Any]]) -> str:
        """At the round cap with a degenerate terminal turn, force one tools-disabled answer.

        Runs when the loop exhausted ``max_rounds`` while the last turn was still pending tools or
        empty. Disables tools so the model must synthesize an answer from gathered context. Raises
        :class:`DegenerateTurnError` if the wrap-up is *still* degenerate, rather than returning
        silent empty output.
        """
        if classify_terminal_turn(self._client.messages) == TERMINAL_HEALTHY:
            self._ended_by = "answered"
            return response
        self._ended_by = "wrap_up"
        # Only advance past the last real turn's iteration when a real call is about to be
        # made (this branch): the healthy check above already returned without one, so
        # self._current_iteration must stay put and keep pointing at that last real turn.
        self._current_iteration += 1
        # Before _tagging_injected is entered: it tags the next message appended, which must be
        # the wrap-up prompt.
        self._settle_pending_tools()
        with self._tagging_injected(PROVENANCE_FINAL_ANSWER):
            response = self._client.chat(
                self._wrap_up_prompt(),
                generate_kwargs=generate_kwargs,
                use_tools=False,
                tools=[],
                thinking=self._thinking,
            )
        if classify_terminal_turn(self._client.messages) != TERMINAL_HEALTHY:
            self._raise_if_truncated()  # says which of the two failures this was
            raise DegenerateTurnError(
                "The model produced no answer (empty or tools-only turn) even after a forced wrap-up."
            )
        return response

    @staticmethod
    def _retag(chunks: Iterator[StreamChunk], iteration: int) -> Iterator[StreamChunk]:
        for chunk in chunks:
            yield StreamChunk(chunk.phase, chunk.content, agent=chunk.agent, iteration=iteration)

    # ------------------------------------------------------------------ #
    # Dispatch (execute the pending tool calls stored on the last turn)   #
    # ------------------------------------------------------------------ #

    def _dispatch(self, iteration: int = 0) -> None:
        prepared = self._pending()
        if self._concurrent and len(prepared) > 1:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor() as executor:
                futures = [executor.submit(self._call_plain_tool, tc, tc_id, iteration) for tc, tc_id in prepared]
                results = [f.result() for f in futures]
        else:
            results = [self._call_plain_tool(tc, tc_id, iteration) for tc, tc_id in prepared]
        for result_msg in results:
            self._client._append_message(result_msg)

    def _dispatch_streamed(self, iteration: int) -> Iterator[StreamChunk]:
        from aimu.tools.decorator import ToolArgumentError

        prepared = self._pending()
        by_name = {fn.__name__: fn for fn in self._current_tools()}
        has_streaming_tool = any(getattr(by_name.get(tc["name"]), "__tool_is_streaming__", False) for tc, _ in prepared)

        def _tool_chunk(tc: dict, tc_id: str, response: str) -> StreamChunk:
            return StreamChunk(
                StreamingContentType.TOOL_CALLING,
                {"name": tc["name"], "arguments": tc["arguments"], "response": response, "id": tc_id},
                iteration=iteration,
            )

        # Every call is announced before any of them is approved or run, on every path below, so a
        # streamed caller can show a slow tool while it works instead of only once it returns.
        for tc, tc_id in prepared:
            yield StreamChunk(
                StreamingContentType.TOOL_REQUESTED,
                {"name": tc["name"], "arguments": tc["arguments"], "id": tc_id},
                iteration=iteration,
            )

        if self._concurrent and len(prepared) > 1 and not has_streaming_tool:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor() as executor:
                futures = [executor.submit(self._call_plain_tool, tc, tc_id, iteration) for tc, tc_id in prepared]
                results = [f.result() for f in futures]
            for (tc, tc_id), result_msg in zip(prepared, results):
                self._client._append_message(result_msg)
                yield _tool_chunk(tc, tc_id, tool_message_text(result_msg["content"]))
            return

        for tc, tc_id in prepared:
            fn = by_name.get(tc["name"])
            if fn is not None and getattr(fn, "__tool_is_streaming__", False):
                if getattr(fn, "__tool_is_async__", False):
                    raise ValueError(
                        f"Tool '{tc['name']}' is an async streaming tool. Use the aimu.aio surface to dispatch it."
                    )
                verdict = self._tool_call_approved(tc["name"], tc["arguments"], tc_id)
                if not verdict:
                    result_msg = self._not_approved(tc, tc_id, iteration, reason=getattr(verdict, "reason", ""))
                    self._client._append_message(result_msg)
                    yield _tool_chunk(tc, tc_id, result_msg["content"])
                    continue
                started = time.monotonic()
                error_str: Optional[str] = None
                try:
                    gen = fn(**self._tool_call_kwargs(fn, tc["arguments"]))
                    return_value = None
                    last_content: Any = None
                    while True:
                        try:
                            chunk = next(gen)
                        except StopIteration as stop:
                            return_value = stop.value
                            break
                        yield chunk
                        last_content = chunk.content
                    if return_value is not None:
                        response = return_value
                    elif isinstance(last_content, dict) and "result" in last_content:
                        response = last_content["result"]
                    else:
                        response = last_content if last_content is not None else "(no response)"
                    content = str(response)
                except ToolArgumentError as exc:
                    response = content = str(exc)
                    error_str = content
                except Exception as exc:
                    response = content = f"Tool '{tc['name']}' raised an error: {exc}"
                    error_str = str(exc)
                    logger.warning("Tool call '%s' failed: %s", tc["name"], exc)
                emit(
                    self._events,
                    ToolCalled(
                        agent=self._agent_name,
                        iteration=iteration,
                        name=tc["name"],
                        arguments=tc["arguments"],
                        result=content,
                        error=error_str,
                        duration_s=time.monotonic() - started,
                    ),
                )
                result_msg = self._tool_message(tc, tc_id, response)
            else:
                result_msg = self._call_plain_tool(tc, tc_id, iteration)

            self._client._append_message(result_msg)
            yield _tool_chunk(tc, tc_id, tool_message_text(result_msg["content"]))

    def _call_plain_tool(self, tc: dict, tc_id: str, iteration: int = 0) -> dict:
        """Dispatch one non-streaming tool call. Returns the ``role:"tool"`` message dict."""
        from aimu.tools.decorator import ToolArgumentError
        from aimu.tools.groups import missing_tool_hint

        by_name = {f.__name__: f for f in self._current_tools()}
        fn = by_name.get(tc["name"])
        if fn is None:
            # A model inventing a tool name is one of the most interesting things a sink can
            # see, so it is a ToolCalled with the error set, not silence. The transcript
            # already records it; the telemetry channel must too.
            content = f"Tool '{tc['name']}' not found." + missing_tool_hint(by_name)
            emit(
                self._events,
                ToolCalled(
                    agent=self._agent_name,
                    iteration=iteration,
                    name=tc["name"],
                    arguments=tc["arguments"],
                    result=content,
                    error=content,
                ),
            )
            return {"role": "tool", "name": tc["name"], "content": content, "tool_call_id": tc_id}
        if getattr(fn, "__tool_is_async__", False):
            raise ValueError(
                f"Tool '{tc['name']}' is an async function (`async def`). The sync Agent cannot "
                "dispatch async tools. Use the aimu.aio surface, or convert the tool to a regular `def`."
            )
        if getattr(fn, "__tool_is_streaming__", False):
            raise ValueError(
                f"Tool '{tc['name']}' is a generator (streaming) tool. Run the agent with stream=True "
                "to dispatch it, or convert the tool to a plain function."
            )
        verdict = self._tool_call_approved(tc["name"], tc["arguments"], tc_id)
        if not verdict:
            return self._not_approved(tc, tc_id, iteration, reason=getattr(verdict, "reason", ""))
        started = time.monotonic()
        error_str: Optional[str] = None
        try:
            response = fn(**self._tool_call_kwargs(fn, tc["arguments"]))
            content = str(response)
        except ToolArgumentError as exc:
            response = content = str(exc)
            error_str = content
        except Exception as exc:
            response = content = f"Tool '{tc['name']}' raised an error: {exc}"
            error_str = str(exc)
            logger.warning("Tool call '%s' failed: %s", tc["name"], exc)
        emit(
            self._events,
            ToolCalled(
                agent=self._agent_name,
                iteration=iteration,
                name=tc["name"],
                arguments=tc["arguments"],
                result=content,
                error=error_str,
                duration_s=time.monotonic() - started,
            ),
        )
        return self._tool_message(tc, tc_id, response)

    def _tool_call_approved(self, name: str, arguments: dict, call_id: Optional[str]) -> "bool | Denied":
        """Run the approval policy (default approves everything). Rejects a coroutine policy.

        Returns the policy's verdict rather than a plain bool, so a ``Denied(reason)`` reaches
        ``_not_approved``. Callers test it for truthiness, which ``Denied`` fails.
        """
        import inspect

        from aimu.tools.approval import approve_all, current_tool_call_id

        policy = self._tool_approval or approve_all
        # Set here, inside the per-call task or worker thread, so concurrent calls keep their own id.
        token = current_tool_call_id.set(call_id)
        try:
            result = policy(name, arguments)
        finally:
            current_tool_call_id.reset(token)
        if inspect.isawaitable(result):
            result.close()
            raise ValueError(
                "tool_approval returned a coroutine on the sync Agent. Use a synchronous policy, "
                "or run on the aimu.aio surface for async approval."
            )
        return result if isinstance(result, Denied) else bool(result)
