"""Mock-only tests for the compaction-eval harness behind notebooks 32 and 33."""

import httpx
import pytest

from aimu.models import ModelConnectionError

from aimu.tools import builtin

import compaction_eval as ce

R21 = "https://en.wikipedia.org/wiki/R21/Matrix-M"
RTSS = "https://en.wikipedia.org/wiki/RTS,S"
BEDNET = "https://en.wikipedia.org/wiki/Mosquito_net"

PAGES = {
    R21: "# R21/Matrix-M\n\nR21/Matrix-M is a malaria vaccine.\n\nIn a phase III trial its efficacy was 75 percent.",
    RTSS: "# RTS,S\n\nRTS,S is a malaria vaccine developed by GSK.\n\nIts efficacy over four doses was 36 percent.",
    BEDNET: "# Mosquito net\n\nA mosquito net protects sleepers from biting insects.",
}


def _fake_fetch(url):
    for key, text in PAGES.items():
        if ce.normalize_url(url) == key:
            return text
    raise builtin._FetchRefused(f"Error fetching page: 404 Client Error: Not Found for url: {url}")


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    monkeypatch.setattr(builtin, "_fetch_document", _fake_fetch)
    ce.build_corpus(list(PAGES), tmp_path)
    monkeypatch.undo()
    return ce.load_corpus(tmp_path)


# --- Task 1: frozen web -------------------------------------------------------------------------


def test_normalize_url_folds_variants():
    for variant in [
        "http://en.wikipedia.org/wiki/R21/Matrix-M",
        "https://en.m.wikipedia.org/wiki/R21/Matrix-M",
        "https://en.wikipedia.org/wiki/R21/Matrix-M#Efficacy",
        "https://en.wikipedia.org/wiki/R21%2FMatrix-M",
        "https://en.wikipedia.org/wiki/R21/Matrix-M/",
        "https://EN.Wikipedia.org/wiki/R21/Matrix-M?useskin=vector",
    ]:
        assert ce.normalize_url(variant) == R21


def test_search_tool_ranks_by_bm25_and_matches_builtin_shape(corpus):
    search = ce.make_search_tool(corpus)
    assert search.__name__ == "web_search"
    out = search("R21 efficacy trial", num_results=2)
    assert out.startswith(f"1. R21/Matrix-M\n   {R21}\n   ")
    assert out.count("\n\n") == 1


def test_search_with_no_match_says_so(corpus):
    assert ce.make_search_tool(corpus)("zzzz qqqq") == "No results found."


def test_get_web_content_reads_snapshot(corpus):
    with ce.frozen_web(corpus):
        assert "75 percent" in builtin.get_web_content("https://en.m.wikipedia.org/wiki/R21/Matrix-M#x")


def test_unknown_url_reads_like_a_dead_link(corpus):
    with ce.frozen_web(corpus):
        out = builtin.get_web_content("https://example.org/nope")
    assert out.startswith("Error fetching page: 404")


def test_fetch_page_uses_snapshot(corpus, tmp_path):
    tools = {t.__name__: t for t in ce.web_tools(corpus, tmp_path / "pages")}
    assert set(tools) == {"web_search", "get_web_content", "fetch_page", "read_page", "find_in_page"}
    with ce.frozen_web(corpus):
        out = tools["fetch_page"](R21, "efficacy")
    assert "page-" in out and "75 percent" in out


def test_frozen_web_restores_real_fetch(corpus):
    real = builtin._fetch_document
    with ce.frozen_web(corpus):
        assert builtin._fetch_document is not real
    assert builtin._fetch_document is real


def test_load_corpus_round_trips(corpus):
    assert set(corpus) == set(PAGES)
    page = corpus[R21]
    assert page["title"] == "R21/Matrix-M"
    assert page["text"] == PAGES[R21]
    assert page["license"] == "CC BY-SA 4.0"
    assert page["retrieved"]


def test_build_corpus_skips_pages_already_present(corpus, tmp_path, monkeypatch):
    def refuse(url):
        raise AssertionError(f"fetched {url} again")

    monkeypatch.setattr(builtin, "_fetch_document", refuse)
    ce.build_corpus(list(PAGES), tmp_path)


def test_a_redirect_is_an_alias_of_its_target(tmp_path, monkeypatch):
    alias = "https://en.wikipedia.org/wiki/R21_vaccine"
    target_text = PAGES[R21] + '\n\nRetrieved from "<https://en.wikipedia.org/w/index.php?title=R21/Matrix-M&oldid=1>"'
    alias_text = "(Redirected from R21 vaccine)\n\n" + target_text.replace("oldid=1", "oldid=1#R21_vaccine")
    monkeypatch.setattr(builtin, "_fetch_document", lambda url: {R21: target_text, alias: alias_text}[url])
    ce.build_corpus([R21, alias], tmp_path)
    corpus = ce.load_corpus(tmp_path)
    assert corpus[alias]["text"] == alias_text  # what the real tool returns for the redirect, banner included
    assert corpus[alias]["alias_of"] == R21 and corpus[R21]["alias_of"] is None
    assert ce.make_search_tool(corpus)("R21").count("\n\n") == 0  # listed once, not once per URL


def test_web_guidance_prefers_fetch_page():
    assert "prefer `fetch_page`" in ce.WEB_GUIDANCE


# --- Task 2: scenario checks ---------------------------------------------------------------------


@pytest.fixture
def scenario():
    return {
        "topic": "malaria vaccines",
        "turns": ["Compare R21 and RTS,S.", "My audience is district nurses.", "And the trial sizes?", "Summarize."],
        "checkpoints": [2, 4],
        "keys_reviewed": True,
        "probes": [
            {
                "id": "p1",
                "category": 1,
                "checkpoint": 4,
                "question": "What efficacy did R21 show in phase III?",
                "key": "75 percent",
                "evidence": {"source": R21, "quote": "its efficacy was 75 percent"},
                "drafted_by": "author",
            },
            {
                "id": "p2",
                "category": 3,
                "checkpoint": 4,
                "question": "Who is my audience?",
                "key": "district nurses",
                "evidence": {"source": "turn:2", "quote": "district nurses"},
                "drafted_by": "author",
            },
        ],
    }


def test_check_scenario_accepts_a_consistent_scenario(scenario, corpus):
    assert ce.check_scenario(scenario, corpus) == []


def test_check_names_a_quote_missing_from_its_page(scenario, corpus):
    scenario["probes"][0]["evidence"]["quote"] = "not on the page"
    problems = ce.check_scenario(scenario, corpus)
    assert any("p1" in p and "not on the page" in p for p in problems)


def test_check_reads_turn_evidence_from_the_script(scenario, corpus):
    scenario["probes"][1]["evidence"]["source"] = "turn:3"
    problems = ce.check_scenario(scenario, corpus)
    assert any("p2" in p and "turn:3" in p for p in problems)


def test_check_names_a_source_outside_the_corpus(scenario, corpus):
    scenario["probes"][0]["evidence"]["source"] = "https://example.org/x"
    assert any("p1" in p and "example.org" in p for p in ce.check_scenario(scenario, corpus))


def test_check_requires_evidence_for_categories_1_to_4(scenario, corpus):
    scenario["probes"][0]["evidence"] = None
    assert any("p1" in p and "evidence" in p for p in ce.check_scenario(scenario, corpus))


def test_check_allows_model_scoped_keys_without_evidence_for_5_and_6(scenario, corpus):
    scenario["probes"].append(
        {
            "id": "p3",
            "category": 5,
            "checkpoint": 4,
            "question": "What did you recommend first?",
            "key": "R21",
            "evidence": None,
            "drafted_by": "anthropic:claude-sonnet-5-5",
            "model": "anthropic:claude-opus-5-5",
        }
    )
    assert ce.check_scenario(scenario, corpus) == []
    scenario["probes"][0]["model"] = "anthropic:claude-opus-5-5"
    assert any("p1" in p and "model" in p for p in ce.check_scenario(scenario, corpus))


def test_check_rejects_duplicate_ids_bad_checkpoint_and_bad_category(scenario, corpus):
    scenario["probes"][1]["id"] = "p1"
    scenario["probes"][0]["checkpoint"] = 3
    scenario["probes"][1]["category"] = 7
    problems = " | ".join(ce.check_scenario(scenario, corpus))
    assert "duplicate" in problems and "checkpoint 3" in problems and "category 7" in problems


def test_last_checkpoint_must_be_the_last_turn(scenario, corpus):
    scenario["checkpoints"] = [2, 3]
    assert any("last checkpoint" in p for p in ce.check_scenario(scenario, corpus))


def test_quote_match_ignores_case_and_whitespace(scenario, corpus):
    scenario["probes"][0]["evidence"]["quote"] = "Its  EFFICACY\nwas 75 percent"
    assert ce.check_scenario(scenario, corpus) == []


def test_quote_match_reads_through_markdown_links_and_citations(scenario, corpus):
    corpus[R21]["text"] = (
        'Trials ran in [Nanoro](/wiki/Nanoro "Nanoro"), [Burkina Faso](/wiki/Burkina_Faso)'
        "[[7]](#cite_note-7) with Halidou Tinto."
    )
    scenario["probes"][0]["evidence"]["quote"] = "Trials ran in Nanoro, Burkina Faso with Halidou Tinto"
    assert ce.check_scenario(scenario, corpus) == []


def test_replay_refuses_unreviewed_keys(scenario):
    scenario["keys_reviewed"] = False
    with pytest.raises(RuntimeError, match="keys_reviewed"):
        ce.require_reviewed(scenario)


def test_save_and_load_scenario_round_trip(scenario, tmp_path):
    path = tmp_path / "scenario.json"
    ce.save_scenario(scenario, path)
    assert ce.load_scenario(path) == scenario


# --- Task 3: recording ---------------------------------------------------------------------------

from tests.helpers import MockModelClient  # noqa: E402

from aimu.context import compaction  # noqa: E402


class UsageMock(MockModelClient):
    """A mock whose every turn reports usage, as a real provider does."""

    def _chat(self, *args, **kwargs):
        result = super()._chat(*args, **kwargs)
        self.last_usage = {"input_tokens": 10, "output_tokens": 2, "cache_read_input_tokens": 5}
        return result


@pytest.fixture
def two_turns(scenario):
    return {**scenario, "turns": ["Find R21 efficacy.", "Thanks."], "checkpoints": [1, 2]}


def test_record_runs_every_turn_and_marks_turn_ends(two_turns, corpus):
    client = MockModelClient([{"tool": "web_search", "arguments": {"query": "R21"}}, "a1", "a2"])
    rec = ce.record(client, two_turns, corpus)
    assert rec["turn_ends"] == sorted(set(rec["turn_ends"])) and rec["turn_ends"][-1] == len(rec["messages"])
    assert [m["content"] for m in rec["messages"] if m["role"] == "user"] == two_turns["turns"]
    assert client.system_message == ce.SYSTEM_PROMPT  # real providers seed it as messages[0]; the mock does not


def test_each_request_points_at_the_assistant_message_it_produced(two_turns, corpus):
    client = MockModelClient([{"tool": "web_search", "arguments": {"query": "R21"}}, "a1", "a2"])
    rec = ce.record(client, two_turns, corpus)
    assert len(rec["requests"]) == 3
    assert [rec["messages"][r["index"]]["role"] for r in rec["requests"]] == ["assistant"] * 3


def test_the_search_result_comes_from_the_corpus(two_turns, corpus):
    client = MockModelClient([{"tool": "web_search", "arguments": {"query": "R21"}}, "a1", "a2"])
    rec = ce.record(client, two_turns, corpus)
    tool_message = next(m for m in rec["messages"] if m["role"] == "tool")
    assert R21 in tool_message["content"]


def test_record_keeps_usage_per_request(two_turns, corpus):
    rec = ce.record(UsageMock(["a1", "a2"]), two_turns, corpus)
    assert [r["usage"]["input_tokens"] for r in rec["requests"]] == [10, 10]
    assert all(r["error"] is None for r in rec["requests"])


def test_record_with_compaction_counts_compacted_requests(two_turns, corpus):
    client = MockModelClient([{"tool": "web_search", "arguments": {"query": "R21"}}, "a1", "a2"])
    rec = ce.record(client, two_turns, corpus, compaction=compaction.trim(1))
    assert rec["compacted"] >= 1
    assert rec["get_message_calls"] == 0


def test_sent_tokens_counts_cached_tokens_once():
    usage = {"input_tokens": 21042, "cache_creation_input_tokens": 13, "cache_read_input_tokens": 21025}
    assert ce.sent_tokens(usage) == 21042
    assert ce.sent_tokens({"input_tokens": 7}) == 7
    assert ce.sent_tokens(None) == 0


def test_sent_tokens_refuses_usage_that_left_cached_tokens_out():
    with pytest.raises(ValueError, match="older AIMU"):
        ce.sent_tokens({"input_tokens": 4, "cache_creation_input_tokens": 13, "cache_read_input_tokens": 21025})


def test_save_json_round_trips(tmp_path):
    ce.save_json({"a": [1, 2]}, tmp_path / "x" / "r.json")
    assert ce.load_json(tmp_path / "x" / "r.json") == {"a": [1, 2]}


# --- Task 4: strategies and cost simulation ------------------------------------------------------

from aimu.context import count_tokens  # noqa: E402


def _history(rounds: int, size: int = 1200, *, tools: bool = True) -> list[dict]:
    """A system prompt, a task, then rounds of tool call, tool result and assistant reply."""
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "the task"}]
    for i in range(rounds):
        if tools:
            messages.append(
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
                }
            )
            messages.append(
                {"role": "tool", "tool_call_id": f"c{i}", "name": "get_web_content", "content": f"{i} " + "x" * size}
            )
        messages.append({"role": "assistant", "content": f"reply {i} " + "y" * (size // 4)})
        messages.append({"role": "user", "content": f"question {i + 1}"})
    return messages


def _recording(messages: list[dict]) -> dict:
    indices = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
    return {
        "messages": messages,
        "requests": [{"index": i, "usage": None, "error": None} for i in indices],
        "turn_ends": [i + 2 for i, m in enumerate(messages) if m["role"] == "assistant" and not m.get("tool_calls")],
    }


class FakeSummarizer:
    def __init__(self, text=lambda n: f"SUMMARY-{n}"):
        self.text, self.prompts, self.last_usage = text, [], None

    def generate(self, prompt, **kwargs):
        self.prompts.append(prompt)
        self.last_usage = {"input_tokens": len(prompt) // 4, "output_tokens": 7}
        return self.text(len(self.prompts))


def test_none_reuses_everything_but_the_new_tail():
    cost, _ = ce.simulate(_recording(_history(4)), ce.strategy("none", 0), tool_tokens=100)
    rows = cost["rows"]
    assert rows[0]["reusable"] == 0
    assert all(rows[j]["reusable"] == rows[j - 1]["sent"] for j in range(1, len(rows)))
    assert cost["invalidating_requests"] == 0
    assert cost["non_reusable"] == cost["sent"] - cost["reusable"]


def test_tool_tokens_count_as_sent_and_reusable():
    history = _history(2)
    cost, _ = ce.simulate(_recording(history), ce.strategy("none", 0), tool_tokens=100)
    first = cost["rows"][0]
    assert first["sent"] == count_tokens(history[: first["index"]]) + 100
    assert cost["rows"][1]["reusable"] >= 100


def test_moving_trim_invalidates_once_per_round_over_budget():
    # A round is a tool call and the reply after its result; the second request often still fits
    # without dropping more, so the cut moves once per round, on every other request.
    cost, _ = ce.simulate(_recording(_history(30)), ce.strategy("trim", 3000), tool_tokens=0)
    over = [r for r in cost["rows"] if count_tokens(_history(30)[: r["index"]]) > 3000]
    assert cost["invalidating_requests"] >= len(over) // 2


def test_in_steps_moves_the_cut_rarely():
    history = _history(40, size=1000)
    steps, _ = ce.simulate(_recording(history), ce.strategy("mask+trim-steps", 8000), tool_tokens=0)
    moving, _ = ce.simulate(_recording(history), ce.strategy("mask+trim", 8000), tool_tokens=0)
    assert steps["invalidating_requests"] * 3 <= moving["invalidating_requests"]
    assert all(r["sent"] <= 8000 for r in steps["rows"])


def test_reusable_ignores_timestamps_and_thinking():
    history = _history(3)
    stamped = [
        dict(m, timestamp=str(i), thinking="t") if m["role"] == "assistant" else m for i, m in enumerate(history)
    ]

    def restamp(messages):  # a compaction that rewrites inert keys on every request
        return [dict(m, timestamp="now") if "timestamp" in m else m for m in messages]

    cost, _ = ce.simulate(_recording(stamped), restamp, tool_tokens=0)
    assert cost["invalidating_requests"] == 0


def test_sticky_summary_fires_once_then_sticks():
    summarizer = FakeSummarizer()
    sticky = ce.StickySummary(4000, summarizer)
    history = _history(12)
    first_over = next(n for n in range(2, len(history)) if count_tokens(history[:n]) > 4000)
    sticky(history[: first_over - 1])
    assert summarizer.prompts == []
    sticky(history[:first_over])
    assert len(sticky.calls) == 1
    sticky(history[: first_over + 1])
    assert len(sticky.calls) == 1


def test_sticky_summary_folds_the_old_summary_into_the_next():
    summarizer = FakeSummarizer()
    sticky = ce.StickySummary(4000, summarizer)
    history = _history(30)
    results = [sticky(history[:n]) for n in range(2, len(history) + 1)]
    assert len(sticky.calls) >= 2
    assert "SUMMARY-1" in summarizer.prompts[1]
    last = results[-1]
    assert sum("Summary of earlier conversation" in str(m["content"]) for m in last) == 1
    assert last[0]["content"] == "sys" and any(m["content"] == "the task" for m in last)


def test_sticky_summary_floors_with_trim_when_summary_does_not_fit():
    sticky = ce.StickySummary(4000, FakeSummarizer(text=lambda n: "z" * 40000))
    history = _history(12)
    result = sticky(history)
    assert sticky.floors == 1 and count_tokens(result) <= 4000


def test_snapshot_is_independent():
    sticky = ce.StickySummary(4000, FakeSummarizer())
    history = _history(12)
    sticky(history)
    copy_ = ce.snapshot(sticky)
    copy_(history + _history(12)[2:])
    assert len(sticky.calls) == 1 and len(copy_.calls) == 2
    stateless = ce.strategy("trim", 4000)
    assert ce.snapshot(stateless) is stateless


def test_simulate_snapshots_state_at_turn_ends():
    recording = _recording(_history(12))
    point = recording["turn_ends"][5]
    cost, snaps = ce.simulate(recording, ce.StickySummary(4000, FakeSummarizer()), tool_tokens=0, snapshot_at=[point])
    assert set(snaps) == {point}
    replay = ce.StickySummary(4000, FakeSummarizer())
    for r in recording["requests"]:
        if r["index"] < point:
            replay(recording["messages"][: r["index"]])
    assert len(snaps[point].calls) == len(replay.calls)
    assert cost["summarizer"]["calls"] > len(snaps[point].calls)


@pytest.mark.parametrize("name", [n for n in ce.STRATEGIES if n != "none"])
def test_every_strategy_stays_within_budget(name):
    history = _history(30, size=800)
    cost, _ = ce.simulate(_recording(history), ce.strategy(name, 5000, summarizer=FakeSummarizer()), tool_tokens=0)
    assert all(r["sent"] <= 5000 for r in cost["rows"]), name


def test_calibrate_compares_estimate_with_recorded_usage():
    recording = _recording(_history(3))
    for r in recording["requests"]:
        r["usage"] = {"input_tokens": 2 * count_tokens(recording["messages"][: r["index"]])}
    assert ce.calibrate(recording, tool_tokens=0)["median"] == pytest.approx(2.0, rel=0.01)


def test_tool_token_count_reads_the_specs(corpus):
    tools = ce.web_tools(corpus)
    assert ce.tool_token_count(tools) > 100


# --- Task 5: probes, judge, results store, decision rule -----------------------------------------

import copy  # noqa: E402
from unittest.mock import MagicMock  # noqa: E402


class RaisingMock(MockModelClient):
    def _chat(self, *args, **kwargs):
        raise RuntimeError("boom")


def _probe_history():
    return [
        {"role": "system", "content": ce.SYSTEM_PROMPT},
        {"role": "user", "content": "the task"},
        {"role": "assistant", "content": "done"},
    ]


def test_ask_probe_answers_on_a_copy_of_history(corpus):
    history = _probe_history()
    before = copy.deepcopy(history)
    clients = []

    def make_client():
        clients.append(MockModelClient(["42"]))
        return clients[-1]

    out = ce.ask_probe(make_client, history, "Q?", ce.strategy("none", 0), corpus)
    assert out["answer"] == "42" and out["error"] is None
    assert history == before
    assert clients[0].sent[0][0]["content"] == ce.SYSTEM_PROMPT  # the system prompt is sent
    assert clients[0].sent[0][-1]["content"] == "Q?"


def test_ask_probe_applies_the_compaction(corpus):
    clients = []

    def make_client():
        clients.append(MockModelClient(["42"]))
        return clients[-1]

    history = _probe_history() + [{"role": "user", "content": "x" * 40000}, {"role": "assistant", "content": "ok"}]
    ce.ask_probe(make_client, history, "Q?", ce.strategy("trim", 2000), corpus)
    assert count_tokens(clients[0].sent[0]) <= 2000


def test_a_probe_that_raises_is_recorded_with_its_error(corpus):
    out = ce.ask_probe(lambda: RaisingMock([]), _probe_history(), "Q?", ce.strategy("none", 0), corpus)
    assert out["answer"] == "" and "boom" in out["error"]


class UnreachableMock(MockModelClient):
    def __init__(self, error):
        super().__init__([])
        self.error = error

    def _chat(self, *args, **kwargs):
        raise self.error


@pytest.mark.parametrize(
    "error",
    [
        ConnectionError("Failed to connect to Ollama"),
        ModelConnectionError("server unreachable"),
        httpx.ReadTimeout("timed out"),
    ],
)
def test_ask_probe_raises_when_the_server_is_unreachable(corpus, error):
    # A lost server says nothing about the strategy; stored, it would be graded wrong and never asked again.
    with pytest.raises(type(error)):
        ce.ask_probe(lambda: UnreachableMock(error), _probe_history(), "Q?", ce.strategy("none", 0), corpus)


def test_ask_probe_reports_tool_calls(corpus):
    responses = [{"tool": "web_search", "arguments": {"query": "R21"}}, "answer"]
    out = ce.ask_probe(lambda: MockModelClient(responses), _probe_history(), "Q?", ce.strategy("none", 0), corpus)
    assert out["tool_calls"] == [{"name": "web_search", "arguments": {"query": "R21"}}]
    assert out["get_message_calls"] == 0


def test_result_store_resumes_and_keeps_failures(tmp_path):
    store = ce.ResultStore(tmp_path / "r.json")
    key = store.key(probe="p1", repeat=0)
    store.add({"key": key, "correct": False, "error": "boom"})
    again = ce.ResultStore(tmp_path / "r.json")
    assert again.has(key) and again.records()[0]["error"] == "boom"
    assert not again.has(again.key(probe="p1", repeat=1))


def test_accuracy_counts_failed_runs_as_wrong():
    records = [
        {"strategy": "trim", "correct": True, "error": None},
        {"strategy": "trim", "correct": False, "error": "boom"},
        {"strategy": "none", "correct": True, "error": None},
    ]
    rows = {r["strategy"]: r for r in ce.accuracy(records, by=("strategy",))}
    assert rows["trim"] == {"strategy": "trim", "correct": 1, "total": 2, "percent": 50.0}
    assert rows["none"]["percent"] == 100.0


class FakeJudge:
    def __init__(self, verdict):
        self.verdict, self.prompts = verdict, []

    def generate(self, prompt, schema=None, **kwargs):
        self.prompts.append(prompt)
        assert schema is ce.Verdict
        return self.verdict


def test_judge_parses_schema():
    judge = FakeJudge(ce.Verdict(correct=True, reason="states 77%"))
    verdict = ce.judge(judge, "Efficacy?", "77%", "It was 77 percent.")
    assert verdict.correct and "77%" in judge.prompts[0] and "It was 77 percent." in judge.prompts[0]


def test_judge_marks_an_empty_answer_wrong_without_asking():
    judge = FakeJudge(ce.Verdict(correct=True, reason=""))
    assert not ce.judge(judge, "Q?", "key", "").correct and judge.prompts == []


def _summary(**pairs):
    """model -> {(strategy, budget): {...}} with `none` at budget None."""

    def entry(overall, categories, weighted, sent):
        return {
            "overall": overall,
            "categories": dict(enumerate(categories, 1)),
            "weighted": weighted,
            "sent": sent,
        }

    return {model: {key: entry(*value) for key, value in table.items()} for model, table in pairs.items()}


BASE = {("none", None): (90, [90, 90], 1000, 1000)}


def test_decide_passes_within_thresholds():
    summary = _summary(
        a={**BASE, ("trim", 16000): (86, [81, 92], 300, 400)}, b={**BASE, ("trim", 16000): (88, [85, 90], 300, 400)}
    )
    result = ce.decide(summary)
    assert result["recommended"] == ("trim", 16000) and result["met_rule"]


def test_decide_fails_on_one_category_drop():
    summary = _summary(
        a={**BASE, ("trim", 16000): (88, [79, 97], 300, 400)}, b={**BASE, ("trim", 16000): (90, [90, 90], 300, 400)}
    )
    assert ("trim", 16000) not in ce.decide(summary)["passes"]["a"]


def test_decide_requires_both_models():
    summary = _summary(
        a={**BASE, ("trim", 16000): (90, [90, 90], 300, 400)}, b={**BASE, ("trim", 16000): (70, [70, 70], 300, 400)}
    )
    result = ce.decide(summary)
    assert result["recommended"] is None and not result["met_rule"]


def test_decide_ranks_by_weighted_cost_then_sent():
    pairs = {
        ("trim", 16000): (90, [90, 90], 300, 500),
        ("mask", 16000): (90, [90, 90], 300, 400),
        ("mask", 32000): (90, [90, 90], 200, 900),
        ("trim", 32000): (90, [90, 90], 600, 700),
    }
    summary = _summary(a={**BASE, **pairs}, b={**BASE, **pairs})
    result = ce.decide(summary)
    assert result["recommended"] == ("mask", 32000)
    assert result["finalists"]["a"] == [("mask", 32000), ("mask", 16000), ("trim", 16000)]


def test_decide_falls_back_when_nothing_passes():
    summary = _summary(
        a={**BASE, ("trim", 16000): (70, [70, 70], 300, 400), ("mask", 16000): (80, [80, 80], 300, 400)},
        b={**BASE, ("trim", 16000): (75, [75, 75], 300, 400), ("mask", 16000): (60, [60, 60], 300, 400)},
    )
    result = ce.decide(summary)
    assert not result["met_rule"]
    assert result["finalists"] == {"a": [("mask", 16000)], "b": [("trim", 16000)]}


# --- Task 7: notebook helpers --------------------------------------------------------------------


def _two_turn_recording(two_turns, corpus):
    return ce.record(MockModelClient(["a1", "a2"]), two_turns, corpus)


def test_probes_for_keeps_shared_keys_and_this_models_own(scenario):
    scenario["probes"].append(
        {
            "id": "p3",
            "category": 5,
            "checkpoint": 4,
            "question": "q",
            "key": "k",
            "evidence": None,
            "drafted_by": "m",
            "model": "a",
        }
    )
    scenario["probes"].append(
        {
            "id": "p4",
            "category": 6,
            "checkpoint": 4,
            "question": "q",
            "key": "k",
            "evidence": None,
            "drafted_by": "m",
            "model": "b",
        }
    )
    assert [p["id"] for p in ce.probes_for(scenario, "a")] == ["p1", "p2", "p3"]


def test_checkpoint_history_ends_at_the_turn(two_turns, corpus):
    rec = _two_turn_recording(two_turns, corpus)
    assert ce.checkpoint_history(rec, 1) == rec["messages"][: rec["turn_ends"][0]]


def test_replay_asks_each_probe_per_repeat_and_resumes(two_turns, corpus, tmp_path):
    rec = _two_turn_recording(two_turns, corpus)
    two_turns["probes"] = [dict(two_turns["probes"][1], checkpoint=2)]
    store = ce.ResultStore(tmp_path / "r.json")
    asked = []

    def make_client():
        asked.append(1)
        return MockModelClient(["district nurses"])

    snapshots = {("none", None): {pos: ce.no_compaction for pos in rec["turn_ends"]}}
    judge_client = FakeJudge(ce.Verdict(correct=True, reason="ok"))
    ce.replay(
        store,
        model="m",
        recording=rec,
        scenario=two_turns,
        corpus=corpus,
        snapshots=snapshots,
        make_client=make_client,
        judge_client=judge_client,
        repeats=2,
    )
    assert len(asked) == 2 and len(store.records()) == 2
    record = store.records()[0]
    assert record["strategy"] == "none" and record["budget"] is None and record["correct"] is True
    assert record["category"] == 3 and record["checkpoint"] == 2
    ce.replay(
        store,
        model="m",
        recording=rec,
        scenario=two_turns,
        corpus=corpus,
        snapshots=snapshots,
        make_client=make_client,
        judge_client=judge_client,
        repeats=2,
    )
    assert len(asked) == 2  # resumed: nothing asked twice


def test_replay_uses_a_fresh_copy_of_a_stateful_compaction(two_turns, corpus, tmp_path):
    rec = _two_turn_recording(two_turns, corpus)
    two_turns["probes"] = [dict(two_turns["probes"][1], checkpoint=2)]
    sticky = ce.StickySummary(10**9, FakeSummarizer())
    sticky.calls.append({"usage": None})
    snapshots = {("sticky-summary", 16000): {rec["turn_ends"][1]: sticky}}
    ce.replay(
        ce.ResultStore(tmp_path / "r.json"),
        model="m",
        recording=rec,
        scenario=two_turns,
        corpus=corpus,
        snapshots=snapshots,
        make_client=lambda: MockModelClient(["x"]),
        judge_client=FakeJudge(ce.Verdict(correct=False, reason="")),
        repeats=1,
    )
    assert len(sticky.calls) == 1


def test_draft_keys_tags_model_and_drafter(two_turns, corpus):
    from compaction_eval import DraftedProbe, DraftedProbes

    rec = _two_turn_recording(two_turns, corpus)
    reply = DraftedProbes(
        probes=[
            DraftedProbe(category=5, question="What did you first say?", key="a1"),
            DraftedProbe(category=6, question="Did you search?", key="no"),
        ]
    )
    drafter = FakeJudge(reply)
    drafter.verdict = reply

    def generate(prompt, schema=None, **kwargs):
        drafter.prompts.append(prompt)
        return reply

    drafter.generate = generate
    drafter.model = MagicMock(value="claude-sonnet-5-5")
    drafted = ce.draft_keys(drafter, rec, two_turns, model="m", drafter_id="anthropic:claude-sonnet-5-5")
    assert {p["category"] for p in drafted} == {5, 6}
    assert all(p["model"] == "m" and p["drafted_by"] == "anthropic:claude-sonnet-5-5" for p in drafted)
    assert all(p["checkpoint"] in two_turns["checkpoints"] and p["evidence"] is None for p in drafted)
    assert len({p["id"] for p in drafted}) == len(drafted)
    assert "a1" in drafter.prompts[0]  # the transcript includes the agent's own replies


def test_decision_summary_feeds_decide(tmp_path):
    records = [
        {"model": "a", "strategy": "none", "budget": None, "category": 1, "correct": True, "error": None},
        {"model": "a", "strategy": "trim", "budget": 16000, "category": 1, "correct": False, "error": None},
        {"model": "a", "strategy": "trim", "budget": 16000, "category": 1, "correct": True, "error": None},
    ]
    costs = {
        "a": {
            ("none", None): {"non_reusable": 100, "weighted": 150, "weighted_cold": 300, "sent": 200},
            ("trim", 16000): {"non_reusable": 50, "weighted": 70, "weighted_cold": 80, "sent": 90},
        }
    }
    summary = ce.decision_summary(records, costs)
    assert summary["a"][("trim", 16000)] == {
        "overall": 50.0,
        "categories": {1: 50.0},
        "non_reusable": 50,
        "weighted": 70,
        "weighted_cold": 80,
        "sent": 90,
    }
    assert summary["a"][("none", None)]["overall"] == 100.0


def test_live_run_probes_at_checkpoints_and_notes_whether_the_source_was_read(two_turns, corpus, tmp_path):
    two_turns["probes"] = [dict(two_turns["probes"][0], checkpoint=2), dict(two_turns["probes"][1], checkpoint=2)]
    responses = [{"tool": "get_web_content", "arguments": {"url": R21}}, "a1", "a2"]
    result = ce.live_run(
        MockModelClient(responses),
        two_turns,
        corpus,
        ce.strategy("none", 0),
        model="m",
        make_probe_client=lambda: MockModelClient(["75 percent"]),
        judge_client=FakeJudge(ce.Verdict(correct=True, reason="")),
        categories=(1, 2, 3, 4),
    )
    by_id = {r["probe"]: r for r in result["probes"]}
    assert by_id["p1"]["had_read_source"] is True
    assert by_id["p2"]["had_read_source"] is None  # a script fact has no page to read
    assert result["recording"]["turn_ends"]


class CountingClient:
    def __init__(self):
        self.calls, self.last_usage = 0, None

    def generate(self, prompt, schema=None, **kwargs):
        self.calls += 1
        self.last_usage = {"input_tokens": 3, "output_tokens": 1}
        return ce.Verdict(correct=True, reason=prompt) if schema else f"text for {prompt}"


def test_cached_client_replays_a_seen_prompt_from_disk(tmp_path):
    inner = CountingClient()
    cached = ce.CachedClient(inner, tmp_path / "cache.json")
    assert cached.generate("p") == "text for p" and cached.last_usage["input_tokens"] == 3
    again = ce.CachedClient(inner, tmp_path / "cache.json")
    assert again.generate("p") == "text for p" and inner.calls == 1
    assert again.last_usage == {"input_tokens": 3, "output_tokens": 1}  # the recorded cost, not zero


def test_cached_client_rebuilds_a_structured_reply(tmp_path):
    from compaction_review import ReviewPlan, Span

    class PlanClient(CountingClient):
        def generate(self, prompt, schema=None, **kwargs):
            self.calls += 1
            return ReviewPlan(spans=[Span(first=2, last=4, summary="s")])

    inner = PlanClient()
    ce.CachedClient(inner, tmp_path / "c.json").generate("p", schema=ReviewPlan)
    reply = ce.CachedClient(inner, tmp_path / "c.json").generate("p", schema=ReviewPlan)
    assert isinstance(reply.spans[0], Span) and inner.calls == 1
    verdict = ce.CachedClient(CountingClient(), tmp_path / "v.json")
    verdict.generate("q", schema=ce.Verdict)
    assert ce.CachedClient(CountingClient(), tmp_path / "v.json").generate("q", schema=ce.Verdict).correct


def test_restore_pages_rebuilds_the_handles_a_recording_names(two_turns, corpus, tmp_path):
    responses = [{"tool": "fetch_page", "arguments": {"url": R21, "question": "efficacy"}}, "a1", "a2"]
    rec = ce.record(MockModelClient(responses), two_turns, corpus, pages_directory=tmp_path / "first")
    handles = sorted(p.name for p in (tmp_path / "first").glob("page-*.md"))
    ce.restore_pages([rec], corpus, tmp_path / "second")
    assert sorted(p.name for p in (tmp_path / "second").glob("page-*.md")) == handles != []


def test_read_urls_counts_a_redirect_as_its_target(corpus):
    corpus["https://en.wikipedia.org/wiki/R21_vaccine"] = dict(corpus[R21], alias_of=R21)
    messages = [
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "c",
                    "type": "function",
                    "function": {
                        "name": "get_web_content",
                        "arguments": {"url": "https://en.wikipedia.org/wiki/R21_vaccine"},
                    },
                }
            ],
        }
    ]
    assert R21 in ce.read_urls(messages, corpus)


# --- Final review fixes ---------------------------------------------------------------------------


class FlakyJudge(FakeJudge):
    """Raises on its first *failures* calls, as an API error would."""

    def __init__(self, verdict, failures=1):
        super().__init__(verdict)
        self.failures = failures

    def generate(self, prompt, schema=None, **kwargs):
        if self.failures:
            self.failures -= 1
            raise RuntimeError("judge unavailable")
        return super().generate(prompt, schema=schema, **kwargs)


def _replay_once(store, rec, scenario, corpus, make_client, judge_client, **extra):
    snapshots = {("none", None): {pos: ce.no_compaction for pos in rec["turn_ends"]}}
    ce.replay(
        store,
        model="m",
        recording=rec,
        scenario=scenario,
        corpus=corpus,
        snapshots=snapshots,
        make_client=make_client,
        judge_client=judge_client,
        repeats=1,
        **extra,
    )


def test_replay_keeps_a_paid_answer_when_the_judge_fails(two_turns, corpus, tmp_path):
    rec = _two_turn_recording(two_turns, corpus)
    two_turns["probes"] = [dict(two_turns["probes"][1], checkpoint=2)]
    store = ce.ResultStore(tmp_path / "r.json")
    asked = []

    def make_client():
        asked.append(1)
        return MockModelClient(["district nurses"])

    with pytest.raises(RuntimeError, match="judge unavailable"):
        _replay_once(store, rec, two_turns, corpus, make_client, FlakyJudge(ce.Verdict(correct=True, reason="")))
    store = ce.ResultStore(tmp_path / "r.json")
    assert [r["answer"] for r in store.records()] == ["district nurses"]
    _replay_once(store, rec, two_turns, corpus, make_client, FakeJudge(ce.Verdict(correct=True, reason="ok")))
    assert len(asked) == 1
    assert [r["correct"] for r in ce.ResultStore(tmp_path / "r.json").records()] == [True]


def test_replay_checks_the_review_gate_itself(two_turns, corpus, tmp_path):
    rec = _two_turn_recording(two_turns, corpus)
    two_turns["keys_reviewed"] = False
    with pytest.raises(RuntimeError, match="keys_reviewed"):
        _replay_once(ce.ResultStore(tmp_path / "r.json"), rec, two_turns, corpus, lambda: MockModelClient([]), None)


def test_replay_records_carry_their_configuration(two_turns, corpus, tmp_path):
    rec = _two_turn_recording(two_turns, corpus)
    two_turns["probes"] = [dict(two_turns["probes"][1], checkpoint=2)]
    store = ce.ResultStore(tmp_path / "r.json")
    _replay_once(
        store,
        rec,
        two_turns,
        corpus,
        lambda: MockModelClient(["x"]),
        FakeJudge(ce.Verdict(correct=True, reason="")),
        config={"judge": "j"},
    )
    assert store.records()[0]["config"] == {"judge": "j"}


def test_replay_asks_probes_checkpoint_by_checkpoint(two_turns, corpus, tmp_path):
    rec = _two_turn_recording(two_turns, corpus)
    p = two_turns["probes"][1]
    two_turns["probes"] = [dict(p, id="a", checkpoint=2), dict(p, id="b", checkpoint=1), dict(p, id="c", checkpoint=2)]
    store = ce.ResultStore(tmp_path / "r.json")
    _replay_once(
        store, rec, two_turns, corpus, lambda: MockModelClient(["x"]), FakeJudge(ce.Verdict(correct=True, reason=""))
    )
    assert [r["checkpoint"] for r in store.records()] == [1, 2, 2]


def test_adding_drafts_reopens_the_review_gate(scenario):
    drafted = [{"id": "d1", "category": 5, "checkpoint": 4, "question": "q", "key": "k", "evidence": None}]
    ce.add_drafts(scenario, drafted)
    assert scenario["probes"][-1]["id"] == "d1" and scenario["keys_reviewed"] is False
    ce.add_drafts(scenario, [])
    assert scenario["keys_reviewed"] is False


def test_record_resumes_after_a_failed_turn(two_turns, corpus, tmp_path):
    checkpoint = tmp_path / "partial.json"
    with pytest.raises(IndexError):
        ce.record(
            MockModelClient([{"tool": "web_search", "arguments": {"query": "R21"}}, "a1"]),
            two_turns,
            corpus,
            checkpoint=checkpoint,
        )
    second = MockModelClient(["a2"])
    rec = ce.record(second, two_turns, corpus, checkpoint=checkpoint)
    assert second._call_count == 1
    assert len(rec["turn_ends"]) == 2 and len(rec["requests"]) == 3
    assert [m["content"] for m in rec["messages"] if m["role"] == "user"] == two_turns["turns"]
    assert rec["messages"][-1]["content"] == "a2"
    assert rec["requests"][-1]["index"] == len(rec["messages"]) - 1


def test_a_recording_that_failed_mid_turn_resumes_at_the_turn_start(two_turns, corpus, tmp_path):
    checkpoint = tmp_path / "partial.json"
    with pytest.raises(IndexError):
        ce.record(
            MockModelClient(["a1", {"tool": "web_search", "arguments": {"query": "x"}}]),
            two_turns,
            corpus,
            checkpoint=checkpoint,
        )
    rec = ce.record(MockModelClient(["a2"]), two_turns, corpus, checkpoint=checkpoint)
    assert sum(m["role"] == "user" for m in rec["messages"]) == 2 and len(rec["requests"]) == 2


def test_live_run_keeps_fetched_pages_for_its_probes(two_turns, corpus, tmp_path, monkeypatch):
    two_turns["probes"] = [dict(two_turns["probes"][0], checkpoint=2)]
    seen = []
    real = ce.ask_probe

    def spy(*args, **kwargs):
        seen.append(kwargs.get("pages_directory"))
        return real(*args, **kwargs)

    monkeypatch.setattr(ce, "ask_probe", spy)
    responses = [{"tool": "fetch_page", "arguments": {"url": R21, "question": "efficacy"}}, "a1", "a2"]
    ce.live_run(
        MockModelClient(responses),
        two_turns,
        corpus,
        ce.strategy("none", 0),
        model="m",
        make_probe_client=lambda: MockModelClient(["75 percent"]),
        judge_client=FakeJudge(ce.Verdict(correct=True, reason="")),
        pages_directory=tmp_path / "pages",
    )
    assert list((tmp_path / "pages").glob("page-*.md")) and seen == [tmp_path / "pages"]


def test_live_run_resumes_without_recording_or_asking_again(two_turns, corpus, tmp_path):
    two_turns["probes"] = [dict(two_turns["probes"][1], checkpoint=2)]
    probe_clients = []

    def make_probe_client():
        probe_clients.append(1)
        return MockModelClient(["district nurses"])

    run = dict(
        model="m",
        make_probe_client=make_probe_client,
        checkpoint=tmp_path / "run",
        config={"judge": "j"},
    )
    with pytest.raises(RuntimeError):
        ce.live_run(
            MockModelClient(["a1", "a2"]),
            two_turns,
            corpus,
            ce.strategy("none", 0),
            judge_client=FlakyJudge(ce.Verdict(correct=True, reason="")),
            **run,
        )
    result = ce.live_run(
        MockModelClient([]),
        two_turns,
        corpus,
        ce.strategy("none", 0),
        judge_client=FakeJudge(ce.Verdict(correct=True, reason="")),
        **run,
    )
    assert len(probe_clients) == 1
    assert [p["correct"] for p in result["probes"]] == [True] and result["probes"][0]["config"] == {"judge": "j"}


def test_truncation_suspects_flags_requests_near_the_window():
    rec = {
        "requests": [
            {"index": 1, "usage": {"input_tokens": 1000}},
            {"index": 3, "usage": {"input_tokens": 125_000}},
            {"index": 5, "usage": None},
        ]
    }
    assert ce.truncation_suspects(rec, context_length=131_072) == [3]


def test_sticky_summary_keeps_the_newest_message_even_when_it_is_huge():
    summarizer = FakeSummarizer()
    sticky = ce.StickySummary(4000, summarizer)
    history = _history(6) + [{"role": "user", "content": "z" * 12000}]
    sticky(history)
    assert sticky.calls and "z" * 12000 not in summarizer.prompts[0]


def test_weighted_cost_prices_writes_reads_and_summarizer_calls():
    summarizer = FakeSummarizer()
    cost, _ = ce.simulate(_recording(_history(12)), ce.StickySummary(4000, summarizer), tool_tokens=100)
    s = cost["summarizer"]
    expected = (
        ce.CACHE_WRITE_WEIGHT * cost["non_reusable"]
        + ce.CACHE_READ_WEIGHT * cost["reusable"]
        + s["input"]
        + ce.OUTPUT_WEIGHT * s["output"]
    )
    assert s["calls"] and cost["weighted"] == pytest.approx(expected)
    assert (ce.CACHE_WRITE_WEIGHT, ce.CACHE_READ_WEIGHT, ce.OUTPUT_WEIGHT) == (1.25, 0.1, 5)


def test_cold_cost_rewrites_the_whole_request_at_each_user_turn():
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "the task " + "x" * 4000},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "next"},
        {"role": "assistant", "content": "a2"},
    ]
    rec = {
        "messages": messages,
        "requests": [{"index": 2, "usage": None}, {"index": 4, "usage": None}],
        "turn_ends": [3, 5],
    }
    cost, _ = ce.simulate(rec, ce.no_compaction, tool_tokens=0)
    reused = cost["rows"][1]["reusable"]
    assert reused > 0
    assert cost["weighted_cold"] == pytest.approx(
        cost["weighted"] + (ce.CACHE_WRITE_WEIGHT - ce.CACHE_READ_WEIGHT) * reused
    )


def test_decide_ranks_by_the_measure_it_is_given():
    pairs = {("trim", 16000): (90, [90, 90], 300, 400), ("mask", 16000): (90, [90, 90], 500, 400)}
    summary = _summary(a={**BASE, **pairs}, b={**BASE, **pairs})
    for table in summary.values():
        for pair, entry in table.items():
            entry["weighted_cold"] = {("none", None): 1000, ("trim", 16000): 800, ("mask", 16000): 200}[pair]
    assert ce.decide(summary)["recommended"] == ("trim", 16000)
    assert ce.decide(summary, measure="weighted_cold")["recommended"] == ("mask", 16000)


def test_summarizer_price_scales_the_summarizer_calls_only():
    # A reviewer on a cheaper model than the agent's: its tokens count at its own price, relative to the agent's.
    recording = _recording(_history(12))
    full, _ = ce.simulate(recording, ce.StickySummary(4000, FakeSummarizer()), tool_tokens=100)
    cheap, _ = ce.simulate(recording, ce.StickySummary(4000, FakeSummarizer()), tool_tokens=100, summarizer_price=0.025)
    s = full["summarizer"]
    summarizer_part = s["input"] + ce.OUTPUT_WEIGHT * s["output"]
    assert s["calls"]
    assert cheap["weighted"] == pytest.approx(full["weighted"] - summarizer_part * (1 - 0.025))
    assert cheap["weighted_cold"] == pytest.approx(full["weighted_cold"] - summarizer_part * (1 - 0.025))
