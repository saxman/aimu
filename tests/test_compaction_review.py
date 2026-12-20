"""Mock-only tests for notebook 33's LLM-reviewed summary."""

import pytest

from aimu.context import count_tokens

import compaction_review as cr
from compaction_review import ReadRequest, ReviewPlan, Span


def _history() -> list[dict]:
    """0 system, 1 task, 2-4 a tool group and reply, 5 user, 6-8 another, 9 user, 10 reply."""

    def group(i, size):
        return [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": f"c{i}",
                        "type": "function",
                        "function": {"name": "get_web_content", "arguments": {"url": f"u{i}"}},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": f"c{i}", "name": "get_web_content", "content": "x" * size},
            {"role": "assistant", "content": f"reply {i} " + "y" * 400},
        ]

    return [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "the task"},
        *group(1, 8000),
        {"role": "user", "content": "next question"},
        *group(2, 8000),
        {"role": "user", "content": "latest request about R21"},
        {"role": "assistant", "content": "final reply"},
    ]


class FakeReviewer:
    def __init__(self, replies):
        self.replies, self.prompts, self.last_usage = list(replies), [], None

    def generate(self, prompt, schema=None, **kwargs):
        self.prompts.append(prompt)
        self.last_usage = {"input_tokens": len(prompt) // 4, "output_tokens": 20}
        reply = self.replies.pop(0)
        assert isinstance(reply, schema)
        return reply


def test_apply_plan_keeps_length_and_roles():
    history = _history()
    out = cr.apply_plan(history, [Span(first=2, last=4, summary="S")])
    assert len(out) == len(history)
    assert [m["role"] for m in out] == [m["role"] for m in history]
    assert history[3]["content"] == "x" * 8000  # the history itself is untouched


def test_span_first_message_holds_summary_and_get_message_pointers():
    out = cr.apply_plan(_history(), [Span(first=2, last=5, summary="S")])
    assert out[2]["content"].startswith("S")
    assert "get_message(3)" in out[2]["content"] and "get_message(5)" in out[2]["content"]
    assert all("summarized above" in out[i]["content"] for i in (3, 4, 5))


def test_tool_calls_and_ids_survive_in_a_summarized_group():
    history = _history()
    out = cr.apply_plan(history, [Span(first=2, last=4, summary="S")])
    assert out[2]["tool_calls"] == history[2]["tool_calls"]
    assert out[3]["tool_call_id"] == "c1" and out[3]["name"] == "get_web_content"


def test_check_plan_rejects_split_group():
    problems = cr.check_plan(_history(), [Span(first=2, last=2, summary="S")])
    assert any("tool" in p and "2" in p for p in problems)


def test_check_plan_rejects_overlap_out_of_range_and_protected():
    history = _history()
    assert any(
        "overlap" in p
        for p in cr.check_plan(history, [Span(first=2, last=5, summary="a"), Span(first=4, last=8, summary="b")])
    )
    assert any("range" in p for p in cr.check_plan(history, [Span(first=6, last=40, summary="a")]))
    assert any("range" in p for p in cr.check_plan(history, [Span(first=5, last=3, summary="a")]))
    assert any("system" in p for p in cr.check_plan(history, [Span(first=0, last=4, summary="a")]))
    assert any("task" in p for p in cr.check_plan(history, [Span(first=1, last=4, summary="a")]))
    assert cr.check_plan(history, [Span(first=2, last=4, summary="a"), Span(first=5, last=8, summary="b")]) == []


def test_review_listing_names_tools_and_sizes():
    listing = cr.review_listing(_history(), preview_chars=20)
    line = listing.splitlines()[2]
    assert line.startswith("2. assistant") and "get_web_content" in line and "u1" in line
    assert "tokens" in listing.splitlines()[3]


def test_reviewed_summary_stays_within_budget():
    reviewer = FakeReviewer(
        [
            ReadRequest(read=[3]),
            ReviewPlan(spans=[Span(first=2, last=4, summary="first"), Span(first=5, last=8, summary="second")]),
        ]
    )
    compaction = cr.ReviewedSummary(3000, reviewer)
    out = compaction(_history())
    assert count_tokens(out) <= 3000 and compaction.floors == 0
    assert len(compaction.calls) == 2
    assert "x" * 8000 in reviewer.prompts[1]  # the message it asked to read, in full


def test_reviewed_summary_sticks_until_next_overflow():
    plan = ReviewPlan(spans=[Span(first=2, last=4, summary="first"), Span(first=5, last=8, summary="second")])
    compaction = cr.ReviewedSummary(3000, FakeReviewer([ReadRequest(read=[]), plan]))
    history = _history()
    compaction(history)
    compaction(history + [{"role": "user", "content": "one more"}])
    assert len(compaction.calls) == 2


def test_reviewer_rejected_plan_retries_once_then_floors():
    bad = ReviewPlan(spans=[Span(first=2, last=2, summary="split")])
    reviewer = FakeReviewer([ReadRequest(read=[]), bad, bad])
    compaction = cr.ReviewedSummary(3000, reviewer)
    out = compaction(_history())
    assert compaction.rejections and compaction.floors == 1
    assert len(reviewer.prompts) == 3 and "split" in reviewer.prompts[2].lower()
    assert count_tokens(out) <= 3000


def test_sees_request_includes_latest_user_message_in_prompt():
    plan = ReviewPlan(spans=[Span(first=2, last=4, summary="first"), Span(first=5, last=8, summary="second")])
    seeing = FakeReviewer([ReadRequest(read=[]), plan])
    cr.ReviewedSummary(3000, seeing, sees_request=True)(_history())
    blind = FakeReviewer([ReadRequest(read=[]), plan])
    cr.ReviewedSummary(3000, blind)(_history())
    assert "latest request about R21" in seeing.prompts[0].split("Messages:")[0]
    assert "latest request about R21" not in blind.prompts[0].split("Messages:")[0]


def test_copy_is_independent():
    plan = ReviewPlan(spans=[Span(first=2, last=4, summary="first"), Span(first=5, last=8, summary="second")])
    compaction = cr.ReviewedSummary(3000, FakeReviewer([ReadRequest(read=[]), plan]))
    compaction(_history())
    twin = compaction.copy()
    twin.spans.append(Span(first=9, last=9, summary="z"))
    assert len(compaction.spans) == 2 and len(twin.calls) == 2


def test_a_real_structured_reply_parses_into_spans():
    import aimu
    from aimu.models._internal.structured import schema_to_json_schema

    plan = aimu.parse_json_response('{"spans": [{"first": 2, "last": 4, "summary": "s"}]}', ReviewPlan)
    assert isinstance(plan.spans[0], Span) and plan.spans[0].last == 4
    span_schema = str(schema_to_json_schema(ReviewPlan))
    assert "first" in span_schema and "summary" in span_schema  # the model is told a span's fields


def _plan():
    return ReviewPlan(spans=[Span(first=2, last=4, summary="first"), Span(first=5, last=8, summary="second")])


def test_check_plan_protects_the_latest_request_and_what_follows():
    history = _history()
    assert any("latest" in p for p in cr.check_plan(history, [Span(first=5, last=9, summary="a")]))
    assert any("latest" in p for p in cr.check_plan(history, [Span(first=10, last=10, summary="a")]))


def test_reviewer_is_asked_for_headroom_with_the_changing_parts_last():
    reviewer = FakeReviewer([ReadRequest(read=[]), _plan()])
    cr.ReviewedSummary(3000, reviewer)(_history())
    prompt = reviewer.prompts[0]
    assert "1,500" in prompt  # half the budget, so the plan lasts more than one request
    assert prompt.index("Rules:") < prompt.index("3,000") < prompt.index("Messages:")


def test_a_twice_rejected_plan_counts_one_fallback_and_two_rejected_plans():
    bad = ReviewPlan(spans=[Span(first=2, last=2, summary="split")])
    compaction = cr.ReviewedSummary(3000, FakeReviewer([ReadRequest(read=[]), bad, bad]))
    compaction(_history())
    assert compaction.fallbacks == 1 and compaction.rejected_plans == 2


def test_a_reviewer_that_raises_falls_back_instead_of_crashing():
    class Broken(FakeReviewer):
        def generate(self, prompt, schema=None, **kwargs):
            raise ValueError("could not parse the reply")

    compaction = cr.ReviewedSummary(3000, Broken([]))
    out = compaction(_history())
    assert count_tokens(out) <= 3000 and compaction.fallbacks == 1
    assert any("could not parse" in r for r in compaction.rejections)


def test_an_unreachable_reviewer_raises_instead_of_falling_back():
    # A lost server is not a reviewer failure: counted as a fallback, it would change the plan being measured.
    class Unreachable(FakeReviewer):
        def generate(self, prompt, schema=None, **kwargs):
            raise ConnectionError("Failed to connect to Ollama")

    compaction = cr.ReviewedSummary(3000, Unreachable([]))
    with pytest.raises(ConnectionError):
        compaction(_history())
    assert compaction.fallbacks == 0
