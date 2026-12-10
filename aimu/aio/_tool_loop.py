"""The iterative tool-calling engine (async twin of ``aimu.agents._tool_loop._ToolLoop``).

Same responsibility — run the model<->tools loop over a pure async model client — with
``await``/``asyncio.TaskGroup`` in place of threads. Internal; composed by ``aimu.aio.Agent``.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, AsyncIterator, Optional

from aimu.agents._tool_loop import (
    TERMINAL_EMPTY,
    TERMINAL_HEALTHY,
    TERMINAL_PENDING_TOOLS,
    DegenerateTurnError,
    _BaseToolLoop,
    classify_terminal_turn,
)
from aimu.events import RunStarted, ToolCalled, emit
from aimu.models._internal.message_meta import PROVENANCE_CONTINUATION, PROVENANCE_FINAL_ANSWER
from aimu.models.base import StreamChunk, StreamingContentType
from aimu.tools.approval import Denied
from aimu.tools.result import tool_message_text

logger = logging.getLogger(__name__)


class _AsyncToolLoop(_BaseToolLoop):
    """Runs the async model<->tools loop over a pure async model client.

    Construction and the sync-safe helpers (``_current_tools``, ``_pending``,
    ``_tag_injected``, ``_wrap_up_prompt``, ``_boundary_chunk``, ``_tool_call_kwargs``,
    ``_not_approved``) are inherited from :class:`aimu.agents._tool_loop._BaseToolLoop`.
    """

    # ------------------------------------------------------------------ #
    # The loop                                                            #
    # ------------------------------------------------------------------ #

    async def run(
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
                response = await self._client.chat(
                    user_message,
                    generate_kwargs=generate_kwargs,
                    images=images,
                    tools=self._current_tools(),
                    thinking=self._thinking,
                )
                rounds = 0
                # ``max_rounds`` caps the total number of real model calls the *bounded loop*
                # makes (mirrors the sync engine's ``chats - self._budget_base < self._max_rounds``
                # with ``chats`` counting from 1): the initial call above is the first of those,
                # so the loop may run at most ``max_rounds - 1`` further times before a delivered
                # message moves ``self._budget_base`` to the round it landed in and buys a fresh
                # budget counted from there. The forced wrap-up below is the one deliberate call
                # beyond this cap.
                while rounds + 1 - self._budget_base < self._max_rounds:
                    last_iteration = rounds
                    state = classify_terminal_turn(self._client.messages)
                    if state == TERMINAL_PENDING_TOOLS:
                        await self._dispatch(last_iteration)
                        self._current_iteration = rounds + 1
                        # After dispatch, for the tool_use/tool_result adjacency the provider requires.
                        message = self._take_message()
                        if message is not None:
                            self._extend_budget(rounds + 1)
                        response = await self._client.chat(
                            message,
                            generate_kwargs=generate_kwargs,
                            tools=self._current_tools(),
                            thinking=self._thinking,
                        )
                    elif state == TERMINAL_EMPTY:
                        self._raise_if_truncated()  # cut off, not degenerate: a nudge cannot recover it
                        self._current_iteration = rounds + 1
                        # A real user message is a better resumption than the generic nudge, so a
                        # pending one replaces it rather than queuing behind it.
                        message = self._take_message()
                        if message is not None:
                            self._extend_budget(rounds + 1)
                        injected_at = len(self._client.messages)
                        response = await self._client.chat(
                            message if message is not None else self._continuation_prompt,
                            generate_kwargs=generate_kwargs,
                            tools=self._current_tools(),
                            thinking=self._thinking,
                        )
                        if message is None:
                            # Only the loop's own prompt is tagged. An inbox message is the
                            # user's, and tagging it would report it as something the loop said.
                            self._tag_injected(injected_at, PROVENANCE_CONTINUATION)
                    else:  # TERMINAL_HEALTHY
                        message = self._take_message()
                        if message is None:
                            self._ended_by = "answered"
                            result = response
                            return result
                        # A message that arrived while the model was producing its answer. Taking
                        # one more round rather than ending here is what makes the inbox usable at
                        # all: a turn that calls one tool and then answers offers no other window.
                        self._current_iteration = rounds + 1
                        self._extend_budget(rounds + 1)
                        response = await self._client.chat(
                            message,
                            generate_kwargs=generate_kwargs,
                            tools=self._current_tools(),
                            thinking=self._thinking,
                        )
                    rounds += 1

                result = await self._forced_wrap_up(response, generate_kwargs)
                return result
        except BaseException as exc:
            error = exc
            raise
        finally:
            # self._current_iteration (not last_iteration) so the forced-wrap-up turn -- one
            # more real model call, made after the while loop above stops updating either
            # variable -- is reported at the round it actually happened in.
            emit(self._events, self._run_finished(self._current_iteration, result, error))

    async def run_streamed(
        self,
        user_message: Optional[str] = None,
        *,
        generate_kwargs: Optional[dict[str, Any]] = None,
        images: Optional[list] = None,
    ) -> AsyncIterator[StreamChunk]:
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
                stream = await self._client.chat(
                    user_message,
                    generate_kwargs=generate_kwargs,
                    stream=True,
                    images=images,
                    tools=self._current_tools(),
                    thinking=self._thinking,
                )
                async for chunk in stream:
                    yield StreamChunk(chunk.phase, chunk.content, agent=chunk.agent, iteration=iteration)
                # Mirrors the sync engine's ``run_streamed``
                # (``iteration + 1 - self._budget_base < self._max_rounds``): the initial stream
                # above already made the first of ``max_rounds`` calls the bounded loop is
                # permitted, so it may run at most ``max_rounds - 1`` further times, counted from
                # ``_budget_base`` rather than from zero so a delivered inbox message buys a fresh
                # budget. The forced wrap-up below is the one deliberate call beyond this cap.
                while iteration + 1 - self._budget_base < self._max_rounds:
                    state = classify_terminal_turn(self._client.messages)
                    if state == TERMINAL_PENDING_TOOLS:
                        async for chunk in self._dispatch_streamed(iteration):
                            yield chunk
                        iteration += 1
                        self._current_iteration = iteration
                        # Drained after dispatch and never before: a tool result has to sit
                        # immediately after its tool_use block, so a user message slipped between
                        # them is rejected outright by the provider.
                        message = self._take_message()
                        if message is not None:
                            self._extend_budget(iteration)
                            yield self._message_chunk(message, iteration)
                        stream = await self._client.chat(
                            message,
                            generate_kwargs=generate_kwargs,
                            stream=True,
                            tools=self._current_tools(),
                            thinking=self._thinking,
                        )
                        async for chunk in stream:
                            yield StreamChunk(chunk.phase, chunk.content, agent=chunk.agent, iteration=iteration)
                    elif state == TERMINAL_EMPTY:
                        self._raise_if_truncated()  # cut off, not degenerate: a nudge cannot recover it
                        iteration += 1
                        self._current_iteration = iteration
                        # A real user message is a better resumption than the generic nudge, so a
                        # pending one replaces it rather than queuing behind it.
                        message = self._take_message()
                        injected_at = len(self._client.messages)
                        if message is None:
                            yield self._boundary_chunk(PROVENANCE_CONTINUATION, self._continuation_prompt, iteration)
                        else:
                            self._extend_budget(iteration)
                            yield self._message_chunk(message, iteration)
                        stream = await self._client.chat(
                            message if message is not None else self._continuation_prompt,
                            generate_kwargs=generate_kwargs,
                            stream=True,
                            tools=self._current_tools(),
                            thinking=self._thinking,
                        )
                        async for chunk in stream:
                            yield StreamChunk(chunk.phase, chunk.content, agent=chunk.agent, iteration=iteration)
                        if message is None:
                            # Only the loop's own prompt is tagged. An inbox message is the
                            # user's, and tagging it would report it as something the loop said.
                            self._tag_injected(injected_at, PROVENANCE_CONTINUATION)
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
                        stream = await self._client.chat(
                            message,
                            generate_kwargs=generate_kwargs,
                            stream=True,
                            tools=self._current_tools(),
                            thinking=self._thinking,
                        )
                        async for chunk in stream:
                            yield StreamChunk(chunk.phase, chunk.content, agent=chunk.agent, iteration=iteration)

                self._ended_by = "answered"
                if classify_terminal_turn(self._client.messages) != TERMINAL_HEALTHY:
                    self._ended_by = "wrap_up"
                    iteration += 1
                    self._current_iteration = iteration
                    # Before injected_at is read: the wrap-up prompt must still be the message at
                    # that index for _tag_injected to find (it tags a user message and nothing else).
                    self._settle_pending_tools()
                    injected_at = len(self._client.messages)
                    prompt = self._wrap_up_prompt()
                    yield self._boundary_chunk(PROVENANCE_FINAL_ANSWER, prompt, iteration)
                    stream = await self._client.chat(
                        prompt,
                        generate_kwargs=generate_kwargs,
                        stream=True,
                        use_tools=False,
                        tools=[],
                        thinking=self._thinking,
                    )
                    async for chunk in stream:
                        yield StreamChunk(chunk.phase, chunk.content, agent=chunk.agent, iteration=iteration)
                    self._tag_injected(injected_at, PROVENANCE_FINAL_ANSWER)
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

    async def _forced_wrap_up(self, response: str, generate_kwargs: Optional[dict[str, Any]]) -> str:
        """At the round cap with a degenerate terminal turn, force one tools-disabled answer.

        Async twin of :meth:`aimu.agents._tool_loop._ToolLoop._forced_wrap_up`. Raises
        :class:`DegenerateTurnError` if the wrap-up is still degenerate rather than returning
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
        # Before injected_at is read: the wrap-up prompt must still be the message at that
        # index for _tag_injected to find (it tags a user message and nothing else).
        self._settle_pending_tools()
        injected_at = len(self._client.messages)
        response = await self._client.chat(
            self._wrap_up_prompt(),
            generate_kwargs=generate_kwargs,
            use_tools=False,
            tools=[],
            thinking=self._thinking,
        )
        self._tag_injected(injected_at, PROVENANCE_FINAL_ANSWER)
        if classify_terminal_turn(self._client.messages) != TERMINAL_HEALTHY:
            self._raise_if_truncated()  # says which of the two failures this was
            raise DegenerateTurnError(
                "The model produced no answer (empty or tools-only turn) even after a forced wrap-up."
            )
        return response

    # ------------------------------------------------------------------ #
    # Dispatch                                                            #
    # ------------------------------------------------------------------ #

    async def _dispatch(self, iteration: int = 0) -> None:
        prepared = self._pending()
        if self._concurrent and len(prepared) > 1:
            async with asyncio.TaskGroup() as tg:
                tasks = [tg.create_task(self._call_plain_tool(tc, tc_id, iteration)) for tc, tc_id in prepared]
            results = [t.result() for t in tasks]
        else:
            results = [await self._call_plain_tool(tc, tc_id, iteration) for tc, tc_id in prepared]
        for result_msg in results:
            self._client._append_message(result_msg)

    async def _dispatch_streamed(self, iteration: int) -> AsyncIterator[StreamChunk]:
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
            async with asyncio.TaskGroup() as tg:
                tasks = [tg.create_task(self._call_plain_tool(tc, tc_id, iteration)) for tc, tc_id in prepared]
            results = [t.result() for t in tasks]
            for (tc, tc_id), result_msg in zip(prepared, results):
                self._client._append_message(result_msg)
                yield _tool_chunk(tc, tc_id, tool_message_text(result_msg["content"]))
            return

        for tc, tc_id in prepared:
            fn = by_name.get(tc["name"])
            if fn is not None and getattr(fn, "__tool_is_streaming__", False):
                verdict = await self._tool_call_approved(tc["name"], tc["arguments"], tc_id)
                if not verdict:
                    result_msg = self._not_approved(tc, tc_id, iteration, reason=getattr(verdict, "reason", ""))
                    self._client._append_message(result_msg)
                    yield _tool_chunk(tc, tc_id, result_msg["content"])
                    continue
                started = time.monotonic()
                error_str: Optional[str] = None
                try:
                    return_value: Any = None
                    last_content: Any = None
                    kwargs = self._tool_call_kwargs(fn, tc["arguments"])
                    if getattr(fn, "__tool_is_async__", False):
                        agen = fn(**kwargs)
                        async for chunk in agen:
                            yield chunk
                            last_content = chunk.content
                    else:
                        gen = fn(**kwargs)
                        _SENTINEL = object()

                        def _next_chunk(_gen=gen):
                            try:
                                return next(_gen), None
                            except StopIteration as stop:
                                return _SENTINEL, stop.value

                        while True:
                            chunk, ret_val = await asyncio.to_thread(_next_chunk)
                            if chunk is _SENTINEL:
                                return_value = ret_val
                                break
                            yield chunk
                            last_content = chunk.content
                    if return_value is not None:
                        response: Any = return_value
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
                result_msg = await self._call_plain_tool(tc, tc_id, iteration)

            self._client._append_message(result_msg)
            yield _tool_chunk(tc, tc_id, tool_message_text(result_msg["content"]))

    async def _call_plain_tool(self, tc: dict, tc_id: str, iteration: int = 0) -> dict:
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
        if getattr(fn, "__tool_is_streaming__", False):
            raise ValueError(
                f"Tool '{tc['name']}' is a generator (streaming) tool. Run the agent with stream=True "
                "to dispatch it, or convert the tool to a plain function."
            )
        verdict = await self._tool_call_approved(tc["name"], tc["arguments"], tc_id)
        if not verdict:
            return self._not_approved(tc, tc_id, iteration, reason=getattr(verdict, "reason", ""))
        started = time.monotonic()
        error_str: Optional[str] = None
        try:
            kwargs = self._tool_call_kwargs(fn, tc["arguments"])
            if getattr(fn, "__tool_is_async__", False):
                response = await fn(**kwargs)
            else:
                response = await asyncio.to_thread(lambda: fn(**kwargs))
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

    async def _tool_call_approved(self, name: str, arguments: dict, call_id: Optional[str]) -> "bool | Denied":
        """Run the approval policy, awaiting a coroutine one.

        Returns the verdict rather than a plain bool so a ``Denied(reason)`` reaches
        ``_not_approved``; the isinstance check runs *after* the await, since a coroutine policy
        returns its verdict from the await rather than from the call.
        """
        import inspect

        from aimu.tools.approval import approve_all, current_tool_call_id

        policy = self._tool_approval or approve_all
        # Set here, inside the per-call task or worker thread, so concurrent calls keep their own id.
        token = current_tool_call_id.set(call_id)
        try:
            result = policy(name, arguments)
            # Awaited inside the set: a coroutine policy runs its body here, not at the call above.
            if inspect.isawaitable(result):
                result = await result
        finally:
            current_tool_call_id.reset(token)
        return result if isinstance(result, Denied) else bool(result)
