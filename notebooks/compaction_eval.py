"""The harness behind notebooks 32 and 33: evaluating context compaction on a long research chat.

Plain functions over ``list[dict]`` histories, readable top to bottom, so a notebook can print what
each one sent and got back. In order:

- the frozen web: a snapshot of Wikipedia pages that the real fetch tools read, plus a BM25
  ``web_search`` over it;
- the scenario file and its checks;
- recording a scripted conversation;
- compaction strategies and the offline cost of each;
- probes, the judge, a resumable results store, and the decision rule.

Nothing here is part of AIMU's public API, and nothing in it changes the library. The one reach
into a private name is the snapshot swap of ``aimu.tools.builtin._fetch_document``, which is how
the real ``get_web_content`` and page tools read the snapshot instead of the network.
"""

from __future__ import annotations

import contextlib
import datetime
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Callable
from urllib.parse import unquote, urlsplit

import aimu
from aimu.rag import bm25_scores
from aimu.tools import builtin
from aimu.tools._pages import PageStore
from aimu.tools.builtin import _FetchRefused, make_page_tools

# --- The frozen web ------------------------------------------------------------------------------

Corpus = dict[str, dict]
"""Normalized URL -> ``{"title", "text", "license", "retrieved", "alias_of"}``.

``alias_of`` names the page a redirect led to (``None`` otherwise): both URLs fetch the same text,
and search lists the page once.
"""

CORPUS_INDEX = "corpus.json"
CORPUS_PAGES = "corpus"
LICENSE = "CC BY-SA 4.0"
SNIPPET_CHARS = 300

# Copied verbatim from Kokua's web toolset (kokua/src/kokua/toolsets/web.py, GUIDANCE), so the
# agent under test is told what Kokua's entry agent is told about these tools.
WEB_GUIDANCE = (
    " Your own knowledge has a training cutoff. When an answer could have changed since then, or the "
    "user could check it against a source (news, prices, releases, published figures, who holds a role, "
    "what a page says today), look it up with the web tools rather than recalling it, and say where the "
    "answer came from. To read a page, prefer `fetch_page` with the question you are trying to answer: it "
    "returns the passages that match, verbatim and with their offsets, instead of the whole page. It ranks "
    "by shared words, so it can miss an answer worded differently: if the passages do not answer the "
    "question, search with `find_in_page` or read on with `read_page` before concluding the page does not "
    "say it. Use `get_web_content` when you need the whole page."
)


def normalize_url(url: str) -> str:
    """One spelling per page: https, lowercase host, no mobile host, decoded path, no fragment, query or trailing slash."""
    parts = urlsplit(url.strip())
    host = parts.netloc.lower().replace(".m.wikipedia.org", ".wikipedia.org")
    path = unquote(parts.path).rstrip("/")
    return f"https://{host}{path}"


def _title_from_url(url: str) -> str:
    path = urlsplit(url).path
    return path.split("/wiki/", 1)[-1].replace("_", " ")


def _slug(url: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", _title_from_url(url).lower()).strip("-")


def _write_atomically(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    with os.fdopen(handle, "w", encoding="utf-8") as file:
        file.write(text)
    os.replace(temporary, path)


_RETRIEVED_FROM = re.compile(r'Retrieved from "<https?://([^/]+)/w/index\.php\?title=([^&>#]+)')


def _redirect_target(url: str, text: str) -> str | None:
    """The page a Wikipedia redirect led to, or None when *url* is that page itself."""
    match = _RETRIEVED_FROM.search(text)
    if not match:
        return None
    target = normalize_url(f"https://{match.group(1)}/wiki/{match.group(2)}")
    return None if target == url else target


def build_corpus(urls: list[str], directory: Path) -> None:
    """Fetch each URL not already in the corpus with the real fetch and store it.

    The stored text is exactly what ``get_web_content`` would return for the page, since it comes
    from the same converter. A page already present is not fetched again. A Wikipedia redirect
    keeps its own text (the real tool returns the target page with a "Redirected from" banner) and
    is recorded as an alias of its target, read from the page's "Retrieved from" line.
    """
    directory = Path(directory)
    index_path = directory / CORPUS_INDEX
    index = json.loads(index_path.read_text()) if index_path.exists() else {}
    for url in urls:
        key = normalize_url(url)
        if key in index:
            continue
        text = builtin._fetch_document(key)
        file = f"{_slug(key)}.md"
        _write_atomically(directory / CORPUS_PAGES / file, text)
        target = _redirect_target(key, text)
        index[key] = {
            "title": _title_from_url(key),
            "file": file,
            "license": LICENSE,
            "retrieved": datetime.date.today().isoformat(),
            "alias_of": target if target in index else None,
        }
        _write_atomically(index_path, json.dumps(index, indent=2, ensure_ascii=False))


def load_corpus(directory: Path) -> Corpus:
    directory = Path(directory)
    index = json.loads((directory / CORPUS_INDEX).read_text())
    return {
        url: {
            "title": entry["title"],
            "text": (directory / CORPUS_PAGES / entry["file"]).read_text(encoding="utf-8"),
            "license": entry["license"],
            "retrieved": entry["retrieved"],
            "alias_of": entry.get("alias_of"),
        }
        for url, entry in index.items()
    }


def _paragraphs(text: str) -> list[str]:
    return [p.strip() for p in text.split("\n\n") if p.strip() and not p.lstrip().startswith("#")]


def make_search_tool(corpus: Corpus) -> Callable:
    """A ``web_search`` over the corpus, ranked by BM25, in the shape the real tool returns."""
    urls = [u for u, page in corpus.items() if not page.get("alias_of")]
    documents = [f"{corpus[u]['title']}\n{corpus[u]['text']}" for u in urls]

    @aimu.tool
    def web_search(query: str, num_results: int = 5) -> str:
        """Search the web and return the top results, each with its title, URL and a snippet.

        Args:
            query: The search query string.
            num_results: Number of results to return (default 5).
        """
        scores = bm25_scores(query, documents)
        ranked = sorted((s, i) for i, s in enumerate(scores) if s > 0)[::-1][:num_results]
        if not ranked:
            return "No results found."
        lines = []
        for rank, (_, i) in enumerate(ranked, 1):
            page = corpus[urls[i]]
            paragraphs = _paragraphs(page["text"]) or [page["text"]]
            best = max(zip(bm25_scores(query, paragraphs), range(len(paragraphs))))[1]
            snippet = paragraphs[best][:SNIPPET_CHARS].replace("\n", " ")
            lines.append(f"{rank}. {page['title']}\n   {urls[i]}\n   {snippet}")
        return "\n\n".join(lines)

    return web_search


@contextlib.contextmanager
def frozen_web(corpus: Corpus):
    """Serve every fetch from the corpus; a URL outside it reads like a dead link."""

    def fetch(url: str) -> str:
        page = corpus.get(normalize_url(url))
        if page is None:
            raise builtin._FetchRefused(f"Error fetching page: 404 Client Error: Not Found for url: {url}")
        return page["text"]

    real = builtin._fetch_document
    builtin._fetch_document = fetch
    try:
        yield
    finally:
        builtin._fetch_document = real


def web_tools(corpus: Corpus, pages_directory: Path | None = None) -> list[Callable]:
    """The web tools Kokua's entry agent holds, minus the ones that would reach the network."""
    return [make_search_tool(corpus), builtin.get_web_content, *make_page_tools(directory=pages_directory)]


# --- The scenario --------------------------------------------------------------------------------

CATEGORIES = {
    1: "early page fact",
    2: "recent page fact",
    3: "user-stated detail",
    4: "superseded detail",
    5: "the agent's own earlier statement",
    6: "trajectory",
}
SOURCED_CATEGORIES = {1, 2, 3, 4}


def load_scenario(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_scenario(scenario: dict, path: Path) -> None:
    _write_atomically(Path(path), json.dumps(scenario, indent=2, ensure_ascii=False) + "\n")


_CITATION = re.compile(r"\[\[[^\]]*\]\]\([^)]*\)")
_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")


def _squash(text: str) -> str:
    """The visible text, lowercase with whitespace collapsed: links read as their words, citations drop out."""
    text = _LINK.sub(r"\1", _CITATION.sub("", text))
    return " ".join(text.lower().split())


def _evidence_problem(probe: dict, scenario: dict, corpus: Corpus) -> str | None:
    source, quote = probe["evidence"]["source"], probe["evidence"]["quote"]
    if source.startswith("turn:"):
        number = int(source.removeprefix("turn:"))
        if not 1 <= number <= len(scenario["turns"]):
            return f"probe {probe['id']}: {source} is not a turn of the script"
        text = scenario["turns"][number - 1]
    else:
        page = corpus.get(normalize_url(source))
        if page is None:
            return f"probe {probe['id']}: source {source} is not in the corpus"
        text = page["text"]
    if _squash(quote) not in _squash(text):
        return f"probe {probe['id']}: quote {quote!r} is not in {source}"
    return None


def check_scenario(scenario: dict, corpus: Corpus) -> list[str]:
    """Everything wrong with the scenario, one sentence each. An empty list means it can be used."""
    problems = []
    checkpoints = scenario["checkpoints"]
    if not checkpoints or checkpoints[-1] != len(scenario["turns"]):
        problems.append(f"the last checkpoint must be the last turn ({len(scenario['turns'])}), not {checkpoints[-1:]}")
    seen = set()
    for probe in scenario["probes"]:
        pid = probe["id"]
        if pid in seen:
            problems.append(f"probe {pid}: duplicate id")
        seen.add(pid)
        if probe["category"] not in CATEGORIES:
            problems.append(f"probe {pid}: category {probe['category']} is not one of {sorted(CATEGORIES)}")
        if probe["checkpoint"] not in checkpoints:
            problems.append(f"probe {pid}: checkpoint {probe['checkpoint']} is not one of {checkpoints}")
        if probe["category"] in SOURCED_CATEGORIES:
            if "model" in probe:
                problems.append(
                    f"probe {pid}: a category {probe['category']} key holds for every model, so it takes no model"
                )
            if not probe.get("evidence"):
                problems.append(
                    f"probe {pid}: category {probe['category']} needs evidence quoted from the corpus or script"
                )
                continue
            problem = _evidence_problem(probe, scenario, corpus)
            if problem:
                problems.append(problem)
    return problems


def require_reviewed(scenario: dict) -> None:
    if not scenario.get("keys_reviewed"):
        raise RuntimeError(
            "The drafted answer keys have not been reviewed. Check the probes in scenario.json, "
            "then set keys_reviewed to true."
        )


def add_drafts(scenario: dict, drafted: list[dict]) -> None:
    """Add drafted probes, and reopen the review gate when there are any: new keys are unreviewed."""
    if drafted:
        scenario["probes"] += drafted
        scenario["keys_reviewed"] = False


# --- Recording -----------------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are a research assistant helping a user prepare a briefing. Answer from the sources you have "
    "read, and say which page each fact came from." + WEB_GUIDANCE
)


def save_json(obj, path: Path) -> None:
    _write_atomically(Path(path), json.dumps(obj, indent=1, ensure_ascii=False, default=str) + "\n")


def load_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sent_tokens(usage: dict | None) -> int:
    """Every input token a request carried, cached or not: the cache fields break ``input_tokens`` down.

    Usage saved before AIMU counted cached tokens in ``input_tokens`` shows less input than its own cache
    fields add up to. It raises, since reading it as current would report a fraction of the request.
    """
    if not usage:
        return 0
    sent = usage.get("input_tokens") or 0
    cached = (usage.get("cache_creation_input_tokens") or 0) + (usage.get("cache_read_input_tokens") or 0)
    if cached > sent:
        raise ValueError(f"usage counts {cached} cached tokens in only {sent} of input: saved by an older AIMU?")
    return sent


def truncation_suspects(recording: dict, *, context_length: int, share: float = 0.95) -> list[int]:
    """Requests that came within *share* of the model's window, by reported or estimated size.

    A local server that runs out of window drops the start of the conversation without an error, so
    a recording that reached it is not a fair baseline. The estimate is checked too, because Ollama
    can report only the tokens it did not have cached.
    """
    messages = recording.get("messages")
    suspects = []
    for request in recording["requests"]:
        estimated = count_tokens(messages[: request["index"]]) if messages else 0
        if max(sent_tokens(request["usage"]), estimated) >= share * context_length:
            suspects.append(request["index"])
    return suspects


def _model_id(client) -> str:
    return str(getattr(client.model, "value", client.model))


def record(
    client,
    scenario: dict,
    corpus: Corpus,
    *,
    compaction=None,
    max_iterations: int = 40,
    pages_directory: Path | None = None,
    on_turn: Callable[[int], None] | None = None,
    checkpoint: Path | None = None,
) -> dict:
    """Run every scripted turn through an agent holding the web tools, and keep what happened.

    The client carries the system prompt rather than the agent, so the agent never resets the
    conversation between turns. Each entry of ``requests`` is one model call, pointing at the
    assistant message it produced, with the provider's usage for it. ``on_turn`` is called with
    each turn's number (from 1) once that turn has finished.

    With *checkpoint*, the run so far is saved after every turn, and a run that finds one picks up
    after its last finished turn: a turn that failed part way is run again from its start. A
    stateful *compaction* is brought to where it stood by running it over the saved requests again,
    which repeats its model calls, so give it a cached client.
    """
    from aimu.agents import Agent
    from aimu.events import ContextCompacted, ModelTurnFinished, ToolCalled

    requests, counts = [], {"compacted": 0, "get_message_calls": 0}

    def sink(event):
        if isinstance(event, ModelTurnFinished):
            error = None if event.error is None else f"{type(event.error).__name__}: {event.error}"
            requests.append({"index": len(client.messages) - 1, "usage": event.usage, "error": error})
        elif isinstance(event, ContextCompacted):
            counts["compacted"] += 1
        elif isinstance(event, ToolCalled) and event.name == "get_message":
            counts["get_message_calls"] += 1

    client.system_message = SYSTEM_PROMPT
    turn_ends: list[int] = []
    if checkpoint is not None and Path(checkpoint).exists():
        saved = load_json(checkpoint)
        client.messages = saved["messages"]
        turn_ends, requests[:] = saved["turn_ends"], saved["requests"]
        counts.update(saved["counts"])
        if compaction is not None:
            for request in requests:
                compaction(saved["messages"][: request["index"]])
    agent = Agent(
        client,
        tools=web_tools(corpus, pages_directory),
        max_iterations=max_iterations,
        compaction=compaction,
        events=sink,
    )
    with frozen_web(corpus):
        for number, turn in enumerate(scenario["turns"], 1):
            if number <= len(turn_ends):
                continue
            agent.run(turn)
            turn_ends.append(len(client.messages))
            if checkpoint is not None:
                messages = json.loads(json.dumps(client.messages, default=str))
                save_json(
                    {"messages": messages, "turn_ends": turn_ends, "requests": requests, "counts": counts}, checkpoint
                )
            if on_turn:
                on_turn(number)
    return {
        "model": _model_id(client),
        "messages": json.loads(json.dumps(client.messages, default=str)),
        "turn_ends": turn_ends,
        "requests": requests,
        **counts,
    }


# --- Strategies and their cost -------------------------------------------------------------------

from aimu.context import count_tokens  # noqa: E402
from aimu.context.compaction import chain, mask, summarize_messages, trim  # noqa: E402

STRATEGIES = ("none", "trim", "mask", "mask+trim", "mask+trim-steps", "sticky-summary")
_INERT = ("timestamp", "thinking", "provenance")


def no_compaction(messages: list[dict]) -> list[dict]:
    """The baseline: every request sends the whole history."""
    return messages


class InSteps:
    """``chain(mask, trim)`` that leaves out more than it must, in whole steps, so the cut moves rarely.

    The cache-friendly variant from docs/explanation/context-management.md: while the history
    grows within one step, the same oldest content is left out and the request's start holds.
    """

    def __init__(self, budget: int, step: int | None = None):
        self.budget, self.step = budget, step or budget // 4
        self.__name__ = f"in_steps({budget})"

    def __call__(self, messages: list[dict]) -> list[dict]:
        total = count_tokens(messages)
        if total <= self.budget:
            return messages
        over = -(-(total - self.budget) // self.step) * self.step
        return chain(mask(total - over), trim(total - over))(messages)


class StickySummary:
    """Summarize the first time a request goes over budget, and keep that summary until the next overflow.

    The permanent edit the docs recommend, simulated: later requests build on the summary, and the
    next overflow folds the old summary together with everything since into a new one. The
    summarizer keeps the most recent messages it can within half the budget. When the summary and
    the kept messages still do not fit, the request is trimmed to the budget and ``floors`` counts it.
    """

    def __init__(self, budget: int, client):
        self.budget, self.client = budget, client
        self.summary: dict | None = None
        self.covered = 0
        self.calls: list[dict] = []
        self.floors = 0
        self.__name__ = f"sticky_summary({budget})"

    def copy(self) -> "StickySummary":
        twin = StickySummary(self.budget, self.client)
        twin.summary, twin.covered, twin.calls, twin.floors = self.summary, self.covered, list(self.calls), self.floors
        return twin

    @staticmethod
    def _split(messages: list[dict]) -> tuple[list[dict], dict | None, list[dict]]:
        system = [m for m in messages if m["role"] == "system"]
        rest = [m for m in messages if m["role"] != "system"]
        return system, (rest[0] if rest else None), rest[1:]

    def _request(self, system, head, rest) -> list[dict]:
        if self.summary is None:
            return [*system, *([head] if head else []), *rest]
        return [*system, self.summary, head, *rest[self.covered :]]

    def __call__(self, messages: list[dict]) -> list[dict]:
        system, head, rest = self._split(messages)
        request = self._request(system, head, rest)
        if count_tokens(request) <= self.budget or head is None:
            return request
        unsummarized = rest[self.covered :] if self.summary else rest
        keep_last = 0
        while keep_last < len(unsummarized) and count_tokens(unsummarized[-(keep_last + 1) :]) <= self.budget // 2:
            keep_last += 1
        keep_last = max(1, keep_last)  # the newest message is never summarized, however large
        earlier = []
        if self.summary is not None:
            earlier = [{"role": "user", "content": "Earlier summary:\n" + self.summary["content"]}]
        result = summarize_messages(
            self.client, [*system, head, *earlier, *unsummarized], keep_first=1, keep_last=keep_last
        )
        summaries = [m for m in result[len(system) :] if m["role"] == "system"]
        if summaries:
            self.calls.append({"usage": getattr(self.client, "last_usage", None)})
            self.summary = summaries[0]
            tail = len(result) - len(system) - 2
            self.covered = len(rest) - tail
            request = self._request(system, head, rest)
        if count_tokens(request) > self.budget:
            self.floors += 1
            request = trim(self.budget)(request)
            if self.summary is not None and count_tokens(request) > self.budget:
                request = self._cut_summary(request)
        return request

    def _cut_summary(self, request: list[dict]) -> list[dict]:
        """Shorten the summary to whatever room is left: trimming never drops a system message."""
        position = next(i for i, m in enumerate(request) if m.get("content") == self.summary["content"])
        others = request[:position] + request[position + 1 :]
        room = max(0, self.budget - count_tokens(others) - 20) * 4
        marker = " [summary cut to fit the budget]"
        cut = {**self.summary, "content": self.summary["content"][: max(0, room - len(marker))] + marker}
        return request[:position] + [cut] + request[position + 1 :]


def strategy(name: str, budget: int, *, summarizer=None):
    """A compaction by name, at a budget in estimated tokens."""
    if name == "none":
        return no_compaction
    if name == "trim":
        return trim(budget)
    if name == "mask":
        return mask(budget)
    if name == "mask+trim":
        return chain(mask(budget), trim(budget))
    if name == "mask+trim-steps":
        return InSteps(budget)
    if name == "sticky-summary":
        if summarizer is None:
            raise ValueError("sticky-summary needs a summarizer client")
        return StickySummary(budget, summarizer)
    raise ValueError(f"unknown strategy {name!r}; choose from {STRATEGIES}")


def snapshot(compaction):
    """An independent copy of a stateful compaction; a stateless one is returned as is."""
    return compaction.copy() if hasattr(compaction, "copy") else compaction


def _identity(message: dict) -> str:
    return json.dumps({k: v for k, v in message.items() if k not in _INERT}, sort_keys=True, default=str)


def tool_token_count(tools: list[Callable]) -> int:
    """An estimate of the tool definitions every request carries, by the same rule as count_tokens."""
    return len(json.dumps([t.__tool_spec__ for t in tools])) // 4


# What ranks strategies: input-token equivalents at Anthropic's prices. A cache write costs 1.25 times
# an input token and a cache read 0.1 times, and output costs 5 times input. Without the read price,
# appending to an unchanged history would always look cheapest, since a cache reuses all of it.
CACHE_WRITE_WEIGHT = 1.25
CACHE_READ_WEIGHT = 0.1
OUTPUT_WEIGHT = 5


def simulate(
    recording: dict, compaction, *, tool_tokens: int, snapshot_at=(), summarizer_price: float = 1.0
) -> tuple[dict, dict]:
    """Rebuild every recorded request as *compaction* would have sent it, and count what it costs.

    Request j holds the messages before the assistant message it produced, compacted. Its
    reusable part is the tool definitions plus the longest run of leading messages identical to the
    previous request's: what a prefix cache, on any provider, would not process again.

    *summarizer_price* is the summarizing model's price relative to the agent's, for a summarizer on a
    different model: 0.025 for Haiku 5.5 reviewing for Opus 5.5. Its calls count at that fraction.
    """
    messages = recording["messages"]
    pending = sorted(snapshot_at)
    snapshots: dict = {}
    rows, previous = [], None
    for req in recording["requests"]:
        while pending and req["index"] >= pending[0]:
            snapshots[pending.pop(0)] = snapshot(compaction)
        sent_messages = compaction(messages[: req["index"]])
        keys = [_identity(m) for m in sent_messages]
        shared = 0
        if previous is not None:
            while shared < min(len(keys), len(previous)) and keys[shared] == previous[shared]:
                shared += 1
        sent = count_tokens(sent_messages) + tool_tokens
        reusable = 0 if previous is None else count_tokens(sent_messages[:shared]) + tool_tokens
        rows.append(
            {
                "index": req["index"],
                "sent": sent,
                "reusable": reusable,
                "invalidates": previous is not None and shared < len(previous),
            }
        )
        previous = keys
    for point in pending:
        snapshots[point] = snapshot(compaction)
    calls = getattr(compaction, "calls", [])
    cost = {
        "rows": rows,
        "sent": sum(r["sent"] for r in rows),
        "reusable": sum(r["reusable"] for r in rows),
        "invalidating_requests": sum(r["invalidates"] for r in rows),
        "summarizer": {
            "calls": len(calls),
            "input": sum(sent_tokens(c["usage"]) for c in calls),
            "output": sum((c["usage"] or {}).get("output_tokens") or 0 for c in calls),
        },
        "floors": getattr(compaction, "floors", 0),
    }
    cost["non_reusable"] = cost["sent"] - cost["reusable"]
    cost["weighted"] = (
        CACHE_WRITE_WEIGHT * cost["non_reusable"]
        + CACHE_READ_WEIGHT * cost["reusable"]
        + summarizer_price * (cost["summarizer"]["input"] + OUTPUT_WEIGHT * cost["summarizer"]["output"])
    )
    # The same, with the cache gone cold at every user turn, as it is when the user takes longer to
    # reply than the provider keeps a cache (five minutes on Anthropic): the first request of each
    # turn writes everything it sends.
    starts = [0, *recording.get("turn_ends", [])[:-1]]
    firsts = {next((i for i, r in enumerate(rows) if r["index"] >= start), None) for start in starts}
    cost["weighted_cold"] = cost["weighted"] + sum(
        (CACHE_WRITE_WEIGHT - CACHE_READ_WEIGHT) * rows[i]["reusable"] for i in firsts if i is not None
    )
    return cost, snapshots


def calibrate(recording: dict, *, tool_tokens: int) -> dict:
    """How the token estimate compares with what the provider reported, request by request."""
    ratios = []
    for req in recording["requests"]:
        if req["usage"]:
            estimate = count_tokens(recording["messages"][: req["index"]]) + tool_tokens
            ratios.append(sent_tokens(req["usage"]) / estimate)
    ratios.sort()
    median = ratios[len(ratios) // 2] if ratios else None
    return {"ratios": ratios, "median": median}


# --- Probes, the judge, results, and the decision rule -------------------------------------------

import copy  # noqa: E402
from dataclasses import dataclass  # noqa: E402


def _unreachable_errors() -> tuple[type[BaseException], ...]:
    """The errors that mean the model's server could not be reached, on every provider the notebooks use.

    ``httpx.TransportError`` covers a request that timed out: Ollama's client raises it as-is.
    """
    import httpx

    from aimu.models import ModelConnectionError

    errors: list[type[BaseException]] = [ConnectionError, ModelConnectionError, httpx.TransportError]
    with contextlib.suppress(ImportError):
        import anthropic

        errors.append(anthropic.APIConnectionError)
    return tuple(errors)


UNREACHABLE = _unreachable_errors()


def ask_probe(
    make_client: Callable[[], object],
    history: list[dict],
    question: str,
    compaction,
    corpus: Corpus,
    *,
    max_iterations: int = 15,
    pages_directory: Path | None = None,
) -> dict:
    """Ask one probe on a fresh copy of *history*, through an agent holding the compaction under test.

    The copy is set as the client's messages directly. ``Agent.restore`` would strip its system
    message, and a client seeds its system prompt only into an empty history. A run that raises is
    returned with its error and an empty answer, so it is graded wrong rather than dropped, except
    when the server cannot be reached, which raises: that failure belongs to the machine, not the strategy.
    """
    from aimu.agents import Agent
    from aimu.events import ModelTurnFinished, ToolCalled

    client = make_client()
    client.system_message = SYSTEM_PROMPT
    client.messages = copy.deepcopy(history)
    usage = {"sent": 0, "output": 0}
    tool_calls: list[dict] = []

    def sink(event):
        if isinstance(event, ModelTurnFinished):
            usage["sent"] += sent_tokens(event.usage)
            usage["output"] += (event.usage or {}).get("output_tokens") or 0
        elif isinstance(event, ToolCalled):
            tool_calls.append({"name": event.name, "arguments": event.arguments})

    agent = Agent(
        client,
        tools=web_tools(corpus, pages_directory),
        compaction=None if compaction is no_compaction else compaction,
        max_iterations=max_iterations,
        events=sink,
    )
    answer, error = "", None
    try:
        with frozen_web(corpus):
            answer = agent.run(question) or ""
    except UNREACHABLE:
        raise  # a lost server says nothing about the strategy: stop the run rather than grade it wrong
    except Exception as exc:  # a failed run is a result: it is graded wrong and listed
        error = f"{type(exc).__name__}: {exc}"
    return {
        "answer": answer,
        "error": error,
        "usage": usage,
        "tool_calls": tool_calls,
        "get_message_calls": sum(c["name"] == "get_message" for c in tool_calls),
    }


@dataclass
class Verdict:
    correct: bool
    reason: str


JUDGE_PROMPT = """You are grading one answer against an answer key. Decide only whether the answer states the fact in the key.
Ignore style, length, and any extra information, unless the extra information contradicts the key.
An answer that hedges between the key and another value, or says it does not know, is not correct.

Question: {question}
Answer key: {key}
Answer: {answer}"""


def judge(client, question: str, key: str, answer: str) -> Verdict:
    """Is *answer* correct against *key*? An empty answer is wrong without a model call."""
    if not answer.strip():
        return Verdict(correct=False, reason="no answer")
    return client.generate(JUDGE_PROMPT.format(question=question, key=key, answer=answer), schema=Verdict)


class ResultStore:
    """A list of result records in one JSON file, saved after every record so a stage can resume."""

    def __init__(self, path: Path | None):
        self.path = None if path is None else Path(path)
        self._records = load_json(self.path) if self.path and self.path.exists() else []
        self._keys = {r["key"] for r in self._records}

    @staticmethod
    def key(**fields) -> str:
        return json.dumps(fields, sort_keys=True, default=str)

    def has(self, key: str) -> bool:
        return key in self._keys

    def add(self, record: dict) -> None:
        self._records.append(record)
        self._keys.add(record["key"])
        self._save()

    def update(self, key: str, **fields) -> None:
        next(r for r in self._records if r["key"] == key).update(fields)
        self._save()

    def _save(self) -> None:
        if self.path is not None:
            save_json(self._records, self.path)

    def grade(self, judge_client) -> None:
        """Grade every stored answer not yet graded. An answer is stored before it is graded, so a
        judge that fails costs a judge call on the next run, not the answer again."""
        for record in [r for r in self._records if r["correct"] is None]:
            verdict = judge(judge_client, record["question"], record["answer_key"], record["answer"])
            self.update(record["key"], correct=verdict.correct and not record["error"], reason=verdict.reason)

    def records(self) -> list[dict]:
        return list(self._records)


def accuracy(records: list[dict], by: tuple[str, ...]) -> list[dict]:
    """Correct, total and percent per group. A record with an error counts as wrong."""
    groups: dict[tuple, list[dict]] = {}
    for record in records:
        groups.setdefault(tuple(record[f] for f in by), []).append(record)
    rows = []
    for values, group in groups.items():
        correct = sum(bool(r.get("correct")) and not r.get("error") for r in group)
        rows.append(
            {**dict(zip(by, values)), "correct": correct, "total": len(group), "percent": 100 * correct / len(group)}
        )
    return rows


BASELINE = ("none", None)


def decide(summary: dict, *, overall_drop: float = 5, category_drop: float = 10, measure: str = "weighted") -> dict:
    """Apply the decision rule.

    A pair passes on a model when its overall accuracy is within *overall_drop* points of ``none``
    and no category is more than *category_drop* points lower. Among pairs passing on every model,
    the recommendation has the lowest weighted cost (see ``CACHE_WRITE_WEIGHT``), measured as a
    share of each model's own ``none`` and averaged across models, so neither recording's length
    outweighs the other. *measure* names the cost to rank by: ``"weighted"`` assumes the cache stays
    warm, ``"weighted_cold"`` that it goes cold at every user turn.
    Ties go to fewer tokens sent. If nothing passes everywhere, each model's most accurate
    compacting pair is its finalist and ``met_rule`` is False.
    """
    passes = {}
    for model, table in summary.items():
        base = table[BASELINE]
        passes[model] = [
            pair
            for pair, entry in table.items()
            if pair != BASELINE
            and entry["overall"] >= base["overall"] - overall_drop
            and all(entry["categories"].get(c, 0) >= pct - category_drop for c, pct in base["categories"].items())
        ]
    everywhere = set.intersection(*(set(p) for p in passes.values())) if passes else set()

    def share(pair, field):
        return sum(t[pair][field] / t[BASELINE][field] for t in summary.values()) / len(summary)

    ranked = sorted(everywhere, key=lambda pair: (share(pair, measure), share(pair, "sent")))
    if ranked:
        finalists = {model: ranked[:3] for model in summary}
        return {"passes": passes, "recommended": ranked[0], "finalists": finalists, "met_rule": True}
    finalists = {
        model: [max((p for p in table if p != BASELINE), key=lambda p: table[p]["overall"])]
        for model, table in summary.items()
    }
    return {"passes": passes, "recommended": None, "finalists": finalists, "met_rule": False}


# --- Running the stages ----------------------------------------------------------------------------

from pydantic import BaseModel  # noqa: E402


def probes_for(scenario: dict, model: str) -> list[dict]:
    """The probes asked of *model*: every shared key, plus the keys drafted from its own recording."""
    return [p for p in scenario["probes"] if p.get("model") in (None, model)]


def checkpoint_history(recording: dict, checkpoint: int) -> list[dict]:
    """The conversation as it stood once turn *checkpoint* had finished."""
    return recording["messages"][: recording["turn_ends"][checkpoint - 1]]


def replay(
    store: ResultStore,
    *,
    model: str,
    recording: dict,
    scenario: dict,
    corpus: Corpus,
    snapshots: dict,
    make_client: Callable[[], object],
    judge_client,
    repeats: int,
    pages_directory: Path | None = None,
    config: dict | None = None,
) -> None:
    """Ask every probe at its checkpoint under every (strategy, budget), *repeats* times, and grade it.

    *snapshots* maps ``(strategy, budget)`` to ``{turn_end: compaction}`` from :func:`simulate`.
    Each ask gets its own copy of a stateful compaction. An answer is stored before it is graded,
    and a key already in *store* is skipped, so a stage that stops part way, in the agent or in the
    judge, resumes without asking anything twice. Probes are asked checkpoint by checkpoint, so a
    provider's prompt cache stays warm on the shared history.
    """
    require_reviewed(scenario)
    store.grade(judge_client)
    probes = sorted(probes_for(scenario, model), key=lambda p: p["checkpoint"])
    for (name, budget), states in snapshots.items():
        for probe in probes:
            position = recording["turn_ends"][probe["checkpoint"] - 1]
            history = checkpoint_history(recording, probe["checkpoint"])
            for repeat in range(repeats):
                key = store.key(model=model, strategy=name, budget=budget, probe=probe["id"], repeat=repeat)
                if store.has(key):
                    continue
                answer = ask_probe(
                    make_client,
                    history,
                    probe["question"],
                    snapshot(states[position]),
                    corpus,
                    pages_directory=pages_directory,
                )
                store.add(
                    {
                        "key": key,
                        "model": model,
                        "strategy": name,
                        "budget": budget,
                        "probe": probe["id"],
                        "repeat": repeat,
                        "category": probe["category"],
                        "checkpoint": probe["checkpoint"],
                        "question": probe["question"],
                        "answer_key": probe["key"],
                        **answer,
                        "correct": None,
                        "reason": None,
                        "config": config,
                    }
                )
                store.grade(judge_client)


class DraftedProbe(BaseModel):
    category: int
    question: str
    key: str


class DraftedProbes(BaseModel):
    probes: list[DraftedProbe]


DRAFT_PROMPT = """Below is a research conversation between a user and an assistant, up to the end of user turn {checkpoint}.
Write two probe questions that could be put to the assistant at this point, each with a short answer key taken from
the conversation itself:
- category 5: about something the assistant itself said earlier (a recommendation, a figure it reported, a claim);
- category 6: about the course of the research (which pages it read or searched for, or whether it consulted a
  particular source).
Each key must be checkable against this transcript alone, short, and unambiguous.

Transcript:
{transcript}"""


def _transcript(messages: list[dict]) -> str:
    """User and assistant text in full, tool calls by name and arguments; tool results left out for length."""
    lines, turn = [], 0
    for message in messages:
        if message["role"] == "user":
            turn += 1
            lines.append(f"[user turn {turn}] {message['content']}")
        elif message["role"] == "assistant":
            for call in message.get("tool_calls") or []:
                lines.append(
                    f"[assistant calls] {call['function']['name']}({json.dumps(call['function']['arguments'])})"
                )
            if message.get("content"):
                lines.append(f"[assistant] {message['content']}")
    return "\n".join(lines)


def draft_keys(client, recording: dict, scenario: dict, *, model: str, drafter_id: str) -> list[dict]:
    """Draft category 5 and 6 probes from *model*'s recording, at every checkpoint after the first, for review."""
    drafted = []
    for checkpoint in scenario["checkpoints"][1:]:
        transcript = _transcript(checkpoint_history(recording, checkpoint))
        reply = client.generate(DRAFT_PROMPT.format(checkpoint=checkpoint, transcript=transcript), schema=DraftedProbes)
        for n, item in enumerate(reply.probes):
            if item.category not in (5, 6):
                continue
            drafted.append(
                {
                    "id": f"{_slug('/wiki/' + model)}-c{checkpoint}-{n}",
                    "category": item.category,
                    "checkpoint": checkpoint,
                    "question": item.question,
                    "key": item.key,
                    "evidence": None,
                    "drafted_by": drafter_id,
                    "model": model,
                }
            )
    return drafted


def decision_summary(records: list[dict], costs: dict) -> dict:
    """The table :func:`decide` reads: accuracy overall and per category, with each pair's cost, per model."""
    summary: dict = {}
    for model, pairs in costs.items():
        summary[model] = {}
        for pair, cost in pairs.items():
            mine = [r for r in records if r["model"] == model and (r["strategy"], r["budget"]) == pair]
            if not mine:
                continue
            overall = accuracy(mine, by=("model",))[0]["percent"]
            categories = {row["category"]: row["percent"] for row in accuracy(mine, by=("category",))}
            summary[model][pair] = {
                "overall": overall,
                "categories": categories,
                "non_reusable": cost["non_reusable"],
                "weighted": cost["weighted"],
                "weighted_cold": cost.get("weighted_cold"),
                "sent": cost["sent"],
            }
    return summary


def read_urls(messages: list[dict], corpus: Corpus) -> set[str]:
    """Every page the agent fetched, by normalized URL, with a redirect counted as its target too."""
    urls = set()
    for message in messages:
        for call in message.get("tool_calls") or []:
            arguments = call["function"]["arguments"]
            if isinstance(arguments, str):
                arguments = json.loads(arguments or "{}")
            if call["function"]["name"] in ("get_web_content", "fetch_page") and arguments.get("url"):
                url = normalize_url(arguments["url"])
                urls.add(url)
                if corpus.get(url, {}).get("alias_of"):
                    urls.add(corpus[url]["alias_of"])
    return urls


def restore_pages(recordings: list[dict], corpus: Corpus, directory: Path) -> None:
    """Rebuild the page store the recordings' ``fetch_page`` handles name, from the frozen corpus.

    A handle is a digest of the URL and the page text, so fetching the same URL from the same
    corpus gives the same handle; the store need not be kept with the recordings.
    """
    store = PageStore(Path(directory))
    with frozen_web(corpus):
        for recording in recordings:
            for message in recording["messages"]:
                for call in message.get("tool_calls") or []:
                    if call["function"]["name"] != "fetch_page":
                        continue
                    arguments = call["function"]["arguments"]
                    if isinstance(arguments, str):
                        arguments = json.loads(arguments or "{}")
                    try:
                        text = builtin._fetch_document(arguments["url"])
                    except KeyError, _FetchRefused:
                        continue
                    store.put(arguments["url"], text)


def live_run(
    client,
    scenario: dict,
    corpus: Corpus,
    compaction,
    *,
    model: str,
    make_probe_client: Callable[[], object],
    judge_client,
    categories=(1, 2, 3, 4),
    max_iterations: int = 40,
    pages_directory: Path | None = None,
    checkpoint: Path | None = None,
    config: dict | None = None,
) -> dict:
    """Run the whole script live under *compaction*, then probe each checkpoint as the run stood there.

    Only categories whose keys come from the corpus or the script are scored, since they hold for
    any trajectory. A category 1 or 2 probe also records whether this run had read the page that
    holds its answer: an answer the agent had to look up tests research rather than memory.

    *compaction* must be fresh. The run uses a copy of it, and its state at each checkpoint is then
    found by running the original over the recorded requests, the same calls in the same order, so
    a run resumed from *checkpoint* (a directory holding the recording and the answers so far)
    probes the same states as one that never stopped. A stateful compaction should therefore use
    a cached client. *pages_directory* keeps ``fetch_page``'s pages, so a probe can read a handle
    its history names.
    """
    directory = None if checkpoint is None else Path(checkpoint)
    if directory is not None:
        directory.mkdir(parents=True, exist_ok=True)
    recording = record(
        client,
        scenario,
        corpus,
        compaction=None if compaction is no_compaction else snapshot(compaction),
        max_iterations=max_iterations,
        pages_directory=pages_directory,
        checkpoint=None if directory is None else directory / "recording.json",
    )
    positions = [recording["turn_ends"][c - 1] for c in scenario["checkpoints"]]
    _, states = simulate(recording, compaction, tool_tokens=0, snapshot_at=positions)
    store = ResultStore(None if directory is None else directory / "probes.json")
    store.grade(judge_client)
    for probe in sorted(probes_for(scenario, model), key=lambda p: p["checkpoint"]):
        if probe["category"] not in categories or store.has(probe["id"]):
            continue
        history = checkpoint_history(recording, probe["checkpoint"])
        source = (probe.get("evidence") or {}).get("source", "")
        had_read = (
            None if source.startswith("turn:") or not source else normalize_url(source) in read_urls(history, corpus)
        )
        position = recording["turn_ends"][probe["checkpoint"] - 1]
        answer = ask_probe(
            make_probe_client,
            history,
            probe["question"],
            snapshot(states[position]),
            corpus,
            pages_directory=pages_directory,
        )
        store.add(
            {
                "key": probe["id"],
                "probe": probe["id"],
                "category": probe["category"],
                "checkpoint": probe["checkpoint"],
                "question": probe["question"],
                "answer_key": probe["key"],
                "had_read_source": had_read,
                **answer,
                "correct": None,
                "reason": None,
                "config": config,
            }
        )
        store.grade(judge_client)
    return {"recording": recording, "probes": store.records()}


class CachedClient:
    """A client whose ``generate`` replies are kept on disk by prompt, with the usage each one cost.

    The summarizing and reviewing strategies call a model while their cost is simulated. Caching
    the replies makes a rerun of the notebook reproduce the same summaries without paying for them
    again, while ``last_usage`` still reports what the original call cost, so the cost table is
    unchanged by a rerun.
    """

    def __init__(self, client, path: Path):
        self.client, self.path = client, Path(path)
        self._cache = load_json(self.path) if self.path.exists() else {}
        self.last_usage = None

    def generate(self, prompt: str, schema=None, **kwargs):
        key = json.dumps([prompt, getattr(schema, "__name__", None)])
        if key not in self._cache:
            reply = (
                self.client.generate(prompt, schema=schema, **kwargs)
                if schema
                else self.client.generate(prompt, **kwargs)
            )
            if hasattr(reply, "model_dump"):
                stored = reply.model_dump()
            elif schema is not None:
                stored = dict(vars(reply))
            else:
                stored = reply
            self._cache[key] = {"reply": stored, "usage": getattr(self.client, "last_usage", None)}
            save_json(self._cache, self.path)
        entry = self._cache[key]
        self.last_usage = entry["usage"]
        if schema is None:
            return entry["reply"]
        return schema.model_validate(entry["reply"]) if hasattr(schema, "model_validate") else schema(**entry["reply"])
