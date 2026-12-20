"""Notebook 33's compaction: a reviewer model reads the history and decides what to summarize.

The reviewer sees a numbered listing of the messages, may ask to read up to ``MAX_READS`` of them
in full, and returns spans to summarize, each with its summary. A plan is applied in place, the way
masking notes are: a span's first message holds the summary and a ``get_message`` pointer for each
message it covers, and the rest of the span become short notes. Nothing is inserted and no role
changes, so tool calls keep their results and no mid-conversation system message appears.

The trigger matches ``compaction_eval.StickySummary``: the first request over budget asks for a
plan, the plan stands until a later request goes over budget, and a request that still does not
fit is trimmed to the budget and counted in ``floors``. A plan that fails the checks twice, or a
reviewer that raises, falls back to trimming and is also counted in ``fallbacks``;
``rejected_plans`` counts the plans that failed the checks.
"""

from __future__ import annotations

import json

from pydantic import BaseModel, Field

from aimu.context import count_tokens
from aimu.context.compaction import trim

from compaction_eval import UNREACHABLE

MAX_READS = 5


# Pydantic rather than dataclasses: schema= describes a nested list's items only for a Pydantic
# model, and only Pydantic turns each span in the reply into a Span rather than leaving a dict.
class Span(BaseModel):
    first: int
    last: int
    summary: str


class ReadRequest(BaseModel):
    read: list[int] = Field(default_factory=list)


class ReviewPlan(BaseModel):
    spans: list[Span] = Field(default_factory=list)


def _text(message: dict) -> str:
    content = message.get("content") or ""
    if isinstance(content, list):
        return " ".join(block.get("text", f"[{block.get('type')}]") for block in content)
    return str(content)


def _groups(messages: list[dict]) -> list[tuple[int, int]]:
    """(first, last) of each assistant tool call together with the tool results answering it."""
    groups, i = [], 0
    while i < len(messages):
        if messages[i]["role"] == "assistant" and messages[i].get("tool_calls"):
            end = i
            while end + 1 < len(messages) and messages[end + 1]["role"] == "tool":
                end += 1
            groups.append((i, end))
            i = end + 1
        else:
            i += 1
    return groups


def _task_index(messages: list[dict]) -> int | None:
    return next((i for i, m in enumerate(messages) if m["role"] != "system"), None)


def review_listing(messages: list[dict], *, preview_chars: int = 200) -> str:
    """One line per message: its index, role, tool and arguments if any, estimated size, and a preview."""
    lines = []
    for i, message in enumerate(messages):
        tool = ""
        if message.get("tool_calls"):
            calls = [
                f"{c['function']['name']}({json.dumps(c['function']['arguments'])})" for c in message["tool_calls"]
            ]
            tool = " calls " + ", ".join(calls)
        elif message["role"] == "tool":
            tool = f" result of {message.get('name', 'a tool')}"
        preview = " ".join(_text(message).split())[:preview_chars]
        lines.append(f"{i}. {message['role']}{tool} (~{count_tokens([message])} tokens): {preview}")
    return "\n".join(lines)


def check_plan(messages: list[dict], spans: list[Span]) -> list[str]:
    """Everything that stops a plan being applied, one sentence each. An empty list means it is valid."""
    problems = []
    task = _task_index(messages)
    latest = max((i for i, m in enumerate(messages) if m["role"] == "user"), default=None)
    ordered = sorted(spans, key=lambda s: s.first)
    for span in ordered:
        if not 0 <= span.first <= span.last < len(messages):
            problems.append(f"span {span.first}-{span.last} is out of range (messages run 0-{len(messages) - 1})")
            continue
        covered = range(span.first, span.last + 1)
        if any(messages[i]["role"] == "system" for i in covered):
            problems.append(f"span {span.first}-{span.last} covers a system message")
        if task is not None and task in covered:
            problems.append(f"span {span.first}-{span.last} covers message {task}, the task, which is always kept")
        if latest is not None and span.last >= latest and latest != task:
            problems.append(
                f"span {span.first}-{span.last} reaches message {latest}, the user's latest request, which is kept "
                "with everything after it"
            )
        for first, last in _groups(messages):
            inside = sum(i in covered for i in range(first, last + 1))
            if 0 < inside < last - first + 1:
                problems.append(
                    f"span {span.first}-{span.last} splits the tool call at {first} from its results "
                    f"(the group runs {first}-{last}); cover all of it or none"
                )
    for before, after in zip(ordered, ordered[1:]):
        if after.first <= before.last:
            problems.append(f"spans {before.first}-{before.last} and {after.first}-{after.last} overlap")
    return problems


def apply_plan(messages: list[dict], spans: list[Span]) -> list[dict]:
    """The history with each span's content replaced: its summary at the first message, notes after."""
    out = [dict(m) for m in messages]
    for span in spans:
        pointers = ", ".join(f"get_message({i})" for i in range(span.first, span.last + 1))
        out[span.first]["content"] = (
            f"{span.summary}\n\n(Summarized here: messages {span.first}-{span.last}. "
            f"Read any of them in full with {pointers}.)"
        )
        for i in range(span.first + 1, span.last + 1):
            out[i]["content"] = f"(Message {i} is summarized above, at message {span.first}.)"
    return out


REVIEW_PROMPT = """This conversation is too long to send in full. Choose spans of older messages to replace with a
summary you write, so the rest fits with room to spare. Each summary should keep what a continuation of this
conversation will need: facts and figures with their sources, what the user asked for and any constraints they
set (the latest value, if they changed one), and what has already been done.
Rules: keep the system message, the task, and the user's latest request with everything after it; a span must
include an assistant's tool call together with all its results, or neither; spans must not overlap. Recent
messages are usually worth keeping.

Size: about {tokens:,} tokens now. The budget is {budget:,}; aim for {target:,} or less, so the plan lasts.
The task is message {task}.{request}
Messages:
{listing}"""

READ_PROMPT = """
First, list up to {reads} message numbers you want to read in full before deciding (or none)."""

PLAN_PROMPT = """
Full text of the messages you asked to read:
{texts}

Now return the spans to summarize, each with its summary."""

RETRY_PROMPT = """
Your plan could not be applied:
{problems}
Return a corrected plan."""


class ReviewedSummary:
    """A compaction whose summaries a reviewer model plans. See the module docstring."""

    def __init__(self, budget: int, reviewer, *, sees_request: bool = False):
        self.budget, self.reviewer, self.sees_request = budget, reviewer, sees_request
        self.spans: list[Span] = []
        self.calls: list[dict] = []
        self.rejections: list[str] = []
        self.rejected_plans = 0
        self.fallbacks = 0
        self.floors = 0
        self.__name__ = f"reviewed_summary({budget})"

    def copy(self) -> "ReviewedSummary":
        twin = ReviewedSummary(self.budget, self.reviewer, sees_request=self.sees_request)
        twin.spans, twin.calls = list(self.spans), list(self.calls)
        twin.rejections, twin.floors = list(self.rejections), self.floors
        twin.rejected_plans, twin.fallbacks = self.rejected_plans, self.fallbacks
        return twin

    def _ask(self, prompt: str, schema):
        reply = self.reviewer.generate(prompt, schema=schema)
        self.calls.append({"usage": getattr(self.reviewer, "last_usage", None)})
        return reply

    def _floor(self, request: list[dict]) -> list[dict]:
        self.floors += 1
        return trim(self.budget)(request)

    def __call__(self, messages: list[dict]) -> list[dict]:
        request = apply_plan(messages, self.spans)
        if count_tokens(request) <= self.budget:
            return request
        try:
            return self._review(messages, request)
        except UNREACHABLE:
            raise  # a lost server is not the reviewer's failure, and a fallback would change the plan measured
        except Exception as exc:  # a reply that will not parse, an overflowing reviewer: fall back, counted
            self.rejections.append(f"the reviewer failed: {type(exc).__name__}: {exc}")
            self.fallbacks += 1
            return self._floor(request)

    def _review(self, messages: list[dict], request: list[dict]) -> list[dict]:
        latest = next((_text(m) for m in reversed(messages) if m["role"] == "user"), "")
        prompt = REVIEW_PROMPT.format(
            tokens=count_tokens(request),
            budget=self.budget,
            target=self.budget // 2,
            task=_task_index(messages),
            request=f"\nThe user's latest request: {latest}" if self.sees_request else "",
            listing=review_listing(request),
        )
        wanted = self._ask(prompt + READ_PROMPT.format(reads=MAX_READS), ReadRequest)
        reads = [i for i in wanted.read if 0 <= i < len(request)][:MAX_READS]
        texts = "\n\n".join(f"Message {i}:\n{_text(request[i])}" for i in reads) or "(none)"
        plan_prompt = prompt + PLAN_PROMPT.format(texts=texts)
        for attempt in range(2):
            plan = self._ask(plan_prompt, ReviewPlan)
            kept = [
                old for old in self.spans if not any(s.first <= old.first and old.last <= s.last for s in plan.spans)
            ]
            problems = check_plan(messages, [*plan.spans, *kept])
            if not problems:
                self.spans = sorted([*plan.spans, *kept], key=lambda s: s.first)
                request = apply_plan(messages, self.spans)
                return request if count_tokens(request) <= self.budget else self._floor(request)
            self.rejected_plans += 1
            self.rejections.extend(problems)
            plan_prompt += RETRY_PROMPT.format(problems="\n".join(f"- {p}" for p in problems))
        self.fallbacks += 1
        return self._floor(request)
