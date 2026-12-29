"""Pure agent-loop helpers shared by the sync and async ``Agent``.

These methods work with agent and model-client state and never ``await``, so
:class:`aimu.agents.Agent` and :class:`aimu.aio.Agent` share them. The surface-specific
``run()`` / ``_run_streamed()`` bodies stay on each class (their return types and
``await`` points differ).

The mixin reads attributes (``model_client``, ``reset_messages_on_run``,
``system_message``, ``tools``, ``deps``) that the concrete ``Agent`` dataclasses
define as fields. It is intentionally **not** a dataclass, so its annotations are
not collected as fields by the ``@dataclass`` decorator on the concrete classes.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Callable, Iterator, Optional


class _AgentLoopMixin:
    """Shared, surface-agnostic helpers for the tool-calling loop."""

    # Provided by the concrete Agent dataclasses (annotations only; not dataclass fields here).
    model_client: Any
    name: str
    reset_messages_on_run: bool
    system_message: Any
    tools: list
    deps: Any
    tool_approval: Any
    _history_tools: list
    _groups: Any

    def _record_tool_group(self, name: str, built: list) -> str:
        """Check and record a completed build. The sync agent holds its group lock here."""
        blocked = self._groups.precheck(name)
        if blocked is not None:
            return blocked
        group = self._groups.group(name)
        existing = {getattr(fn, "__name__", None) for fn in self._effective_tools(None)}
        return self._groups.record(group.name, built, existing)

    def _structured_sink(self, events: Any) -> Any:
        """The sink to install on the client for a ``schema=`` run.

        ``events`` wrapped so the client's own turn events (``ModelTurnStarted`` /
        ``RequestPrepared`` / ``ModelTurnFinished``) carry this agent's name, exactly as the
        tool-loop engine does for a looping run. Without it the structured path produced
        events attributed to nobody. ``iteration`` is always 0: this path makes one model
        turn, not a loop.
        """
        from ._tool_loop import _attributing

        return _attributing(events, self.name, lambda: 0)

    @contextmanager
    def _structured_run_events(self, task: Optional[str], events: Any) -> Iterator[None]:
        """Bracket a ``schema=`` run with ``RunStarted`` / ``RunFinished``.

        A structured run is still a run: it must open and close a span like any other, so a
        sink pairing the two does not leak. ``RunFinished.result`` is ``None`` here because
        the run returns a validated object rather than a string (it is the return value, and
        is also on ``model_client.last_structured``); ``error`` carries an exception that
        ended the run. ``ended_by`` is ``"answered"`` or ``"error"``, and ``max_iterations`` stays
        ``None``: one call is not a loop, so there is no budget to report.
        """
        from aimu.events import RunFinished, RunStarted, emit

        emit(events, RunStarted(agent=self.name, iteration=0, task=task or ""))
        error: Optional[BaseException] = None
        try:
            yield
        except BaseException as exc:
            error = exc
            raise
        finally:
            ended_by = "error" if error is not None else "answered"
            emit(events, RunFinished(agent=self.name, iteration=0, result=None, error=error, ended_by=ended_by))

    def _run_tools(self, tools: Optional[list], compaction: Any) -> Callable[[], list]:
        """The tool list a run's loop re-reads each round: the effective tools, plus ``get_message``
        when the run has a compaction.

        A compaction's notes name ``get_message(<index>)`` as the way back to what a request leaves
        out (see :mod:`aimu.context.compaction`), so any run with a compaction carries the tool,
        without the caller listing it; a note naming a tool the model cannot call would send it into
        a refusal. It goes ahead of the tool-group tail, which stays last so loading a group only
        appends. Refused when the agent's own tools already have a ``get_message``, which would be
        two tools with one name in every request.
        """
        if compaction is None:
            return lambda: self._effective_tools(tools)
        from aimu.tools.builtin import HISTORY_TOOL_NAME, make_history_tools

        if any(getattr(fn, "__name__", None) == HISTORY_TOOL_NAME for fn in self._effective_tools(tools)):
            raise ValueError(
                f"tools contains a tool named {HISTORY_TOOL_NAME!r}, which an agent with a compaction already "
                "provides. Rename the tool."
            )
        if not self._history_tools:
            self._history_tools = make_history_tools(self.model_client)
        history = self._history_tools

        def read() -> list:
            effective = self._effective_tools(tools)
            split = len(effective) - len(self._group_tail())
            return effective[:split] + history + effective[split:]

        return read

    def _prepare_run(self, deps: Any = None, tool_approval: Any = None) -> None:
        """Reset client state and re-apply system_message before a run, when configured.

        Tool callables, ``deps``, and the approval policy are the Agent's own state now and are
        passed to the tool-loop engine per run (see :meth:`Agent._make_tool_loop`); the model
        client no longer holds them. ``deps`` / ``tool_approval`` are accepted for call-site
        compatibility but are not pushed onto the client here.
        """
        if self.reset_messages_on_run or self.system_message is not None:
            self.model_client.reset(system_message=self.system_message)

    def restore(self, messages: list[dict]) -> None:
        """Restore agent state from a saved message list for resuming after failure.

        Saves the partial state from a failed run via ``agent.model_client.messages``
        (the live list, not the post-run snapshot from ``agent.messages``), then call
        this method before the next ``run()`` to resume from that point.

        Handles the system-message duplication hazard: ``model_client.reset()`` clears
        history and preserves the ``system_message`` attribute, and this method strips
        the leading system message from *messages* (if present) so it is not prepended
        twice on the next ``chat()`` call.

        Example::

            try:
                result = agent.run(task)
            except Exception:
                import json
                with open("checkpoint.json", "w") as f:
                    json.dump(agent.model_client.messages, f)
                raise

            # On retry:
            with open("checkpoint.json") as f:
                saved = json.load(f)
            agent.restore(saved)
            result = agent.run(continuation_prompt)
        """
        self.model_client.reset()  # clears messages, keeps system_message value
        stripped = [m for m in messages if m.get("role") != "system"]
        self.model_client.messages = stripped
