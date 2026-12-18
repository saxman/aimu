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
from aimu.tools.builtin import make_page_tools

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
    """Every input token a request carried. ``input_tokens`` alone leaves out the cached part."""
    if not usage:
        return 0
    return sum(usage.get(k) or 0 for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))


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
) -> dict:
    """Run every scripted turn through an agent holding the web tools, and keep what happened.

    The client carries the system prompt rather than the agent, so the agent never resets the
    conversation between turns. Each entry of ``requests`` is one model call, pointing at the
    assistant message it produced, with the provider's usage for it.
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
    agent = Agent(
        client,
        tools=web_tools(corpus, pages_directory),
        max_iterations=max_iterations,
        compaction=compaction,
        events=sink,
    )
    turn_ends = []
    with frozen_web(corpus):
        for turn in scenario["turns"]:
            agent.run(turn)
            turn_ends.append(len(client.messages))
    return {
        "model": _model_id(client),
        "messages": json.loads(json.dumps(client.messages, default=str)),
        "turn_ends": turn_ends,
        "requests": requests,
        **counts,
    }
