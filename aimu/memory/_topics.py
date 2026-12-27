"""aimu.memory._topics: the Markdown file format behind topic memory.

One file per topic, one section per remembered entry, headed by the day the entry was last written::

    # travel

    ## 2026-01-02
    Prefers trains to flights for trips under five hours.

An entry is a section, not a bullet, because the passage index splits documents at headings: each entry is
then a passage of its own, and a search returns that entry with its topic and date and nothing beside it. A
search also reads the headings, so the topic and the day help find an entry, but it does not read file names, and
an entry still has to name its subject ("Prefers trains", not "Prefers them") to make sense where it is returned.

These are files a person edits too. Anything outside an entry is theirs: it is kept, and never edited here.

The functions take and return text and touch no file, so a caller can run them inside
:meth:`~aimu.memory.DocumentStore.rewrite`, which makes the read and the write one step.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Iterator
from typing import NamedTuple, Optional

from aimu.memory._index import _FENCE, _HEADING
from aimu.memory.document_store import DocumentStore

MAX_TOPIC_LENGTH = 40
UNDATED = "Undated"

_ENTRY_TITLE = re.compile(rf"\d{{4}}-\d{{2}}-\d{{2}}|{UNDATED}")
# What would make a one-line fact something other than a paragraph: a heading marker or a code fence.
_LEADING_MARKUP = re.compile(r"(?:#{1,6}\s+|(?:`{3,}|~{3,})\s*)+")


class _Heading(NamedTuple):
    level: int
    title: str
    start: int
    end: int


class _Entry(NamedTuple):
    """Offsets into the file: the heading at ``start``, the body from ``body`` up to ``end``."""

    start: int
    body: int
    end: int


def _headings(text: str) -> Iterator[_Heading]:
    """Every heading the passage index would split *text* at."""
    in_fence = False
    position = 0
    for line in text.splitlines(keepends=True):
        start, position = position, position + len(line)
        if line.lstrip().startswith(_FENCE):
            in_fence = not in_fence
        match = None if in_fence else _HEADING.match(line.rstrip("\r\n"))
        if match:
            yield _Heading(len(match.group(1)), match.group(2), start, position)


def _entries(text: str) -> list[_Entry]:
    # A deeper heading (###) is part of the entry it sits in.
    boundaries = [heading for heading in _headings(text) if heading.level <= 2]
    ends = [heading.start for heading in boundaries[1:]] + [len(text)]
    return [
        _Entry(heading.start, heading.end, end)
        for heading, end in zip(boundaries, ends)
        if heading.level == 2 and _ENTRY_TITLE.fullmatch(heading.title)
    ]


def _one_line(text: str) -> str:
    return " ".join(text.split())


def _fact_line(fact: str) -> str:
    return _LEADING_MARKUP.sub("", _one_line(fact), count=1).strip()


def normalize_topic(name: str) -> str:
    """*name* as a topic name: ``"Home network"`` becomes ``"home-network"``.

    Raises:
        ValueError: If nothing usable is left, or it is longer than ``MAX_TOPIC_LENGTH``.
    """
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    topic = re.sub(r"[^a-z0-9]+", "-", ascii_name.lower()).strip("-")
    if not topic or len(topic) > MAX_TOPIC_LENGTH:
        raise ValueError(
            f"{name!r} cannot be a topic name. Use lowercase letters, digits, and hyphens, "
            f"at most {MAX_TOPIC_LENGTH} characters."
        )
    return topic


def add_entry(text: Optional[str], topic: str, fact: str, date: str) -> Optional[str]:
    """*text* with *fact* added as a new entry, or None if an entry already says it.

    Args:
        text: The topic file's current text, or None to start one.
        topic: The title a new file gets.
        fact: Stored as one line, so nothing in it can start another entry.
        date: The entry's heading: an ISO day, or ``"Undated"``.

    Raises:
        ValueError: If *fact* is empty, or the file ends inside an unclosed code block.
    """
    line = _fact_line(fact)
    if not line:
        raise ValueError("The fact is empty, so nothing was stored.")
    text = text if text and text.strip() else f"# {topic}\n"
    if any(_one_line(text[entry.body : entry.end]) == line for entry in _entries(text)):
        return None
    before = len(_entries(text))
    added = f"{text.rstrip()}\n\n## {date}\n{line}\n"
    if len(_entries(added)) != before + 1:
        raise ValueError(f"The {topic} file ends inside an unclosed code block, so nothing was stored. Close it first.")
    return added


def edit_entry(text: str, old_text: str, new_text: str, date: str) -> Optional[str]:
    """*text* with one occurrence of *old_text* replaced and its entry headed *date*.

    An *old_text* that is the whole of one entry means that entry, even where a longer one also holds it. An
    entry left empty is removed, and so is any other entry the edited one now repeats: two that say the same
    could never be told apart by a later edit. Returns None when nothing but the file's title is left.

    Raises:
        ValueError: If *old_text* does not occur exactly once, wholly inside one entry's text, or the edit
            would add, remove, or hide a heading, which would change where entries begin and end.
    """
    if not old_text.strip():
        raise ValueError("old_text is empty, so nothing was changed.")
    entries = _entries(text)
    whole = [entry for entry in entries if text[entry.body : entry.end].strip() == old_text.strip()]
    if whole:
        entry, old_text = whole[0], old_text.strip()
        start = text.index(old_text, entry.body)
    else:
        occurrences = text.count(old_text)
        if occurrences != 1:
            raise ValueError(
                f"old_text appears {occurrences} times in this topic and must appear exactly once, so nothing was "
                "changed. Copy it exactly, with enough surrounding text to make it unique."
            )
        start = text.index(old_text)
        inside = [entry for entry in entries if entry.body <= start and start + len(old_text) <= entry.end]
        if not inside:
            raise ValueError(
                "old_text must lie inside one entry's text, not a heading, several entries, or the user's own notes "
                "outside the entries. Nothing was changed."
            )
        entry = inside[0]
    end = start + len(old_text)
    if [h[:2] for h in _headings(text[:start] + new_text + text[end:])] != [h[:2] for h in _headings(text)]:
        raise ValueError("The edit would add, remove, or hide a heading, so nothing was changed.")
    body = text[entry.body : start] + new_text + text[end : entry.end]
    repeats = {_one_line(body)} - {""}
    if whole:
        repeats.add(_one_line(old_text))
    result = text
    for other in reversed(entries):
        if other == entry:
            result = result[: other.start] + (f"## {date}\n{body}" if body.strip() else "") + result[other.end :]
        elif _one_line(text[other.body : other.end]) in repeats:
            result = result[: other.start] + result[other.end :]
    result = f"{result.rstrip()}\n"
    headings = list(_headings(result))
    title = headings[0] if len(headings) == 1 and headings[0].level == 1 else None
    only_title = title is not None and not (result[: title.start] + result[title.end :]).strip()
    return None if only_title or not result.strip() else result


def render_topic(topic: str, facts: Iterable[str], date: str = UNDATED) -> str:
    """A new topic file holding *facts*, one entry each, for bringing memories in from elsewhere.

    Repeated and empty facts are left out.
    """
    text = f"# {topic}\n"
    for fact in facts:
        if _fact_line(fact):
            text = add_entry(text, topic, fact, date) or text
    return text


def list_topics(store: DocumentStore) -> list[str]:
    """The topics *store* holds, sorted. Reads no file.

    Only valid topic names, so the result is safe to put in a system message: a file somebody named by hand
    ("Travel Plans.md", or a sentence) is left out, as is anything in a subfolder.
    """
    stems = (path[1:-3] for path in store.listing().paths if path.endswith(".md"))
    return sorted(stem for stem in stems if _is_topic(stem))


def _is_topic(name: str) -> bool:
    try:
        return normalize_topic(name) == name
    except ValueError:
        return False
