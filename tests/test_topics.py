"""The topic file format behind make_topic_memory_tools: plain text in, plain text out."""

from __future__ import annotations

import pytest

from aimu.memory import DocumentStore, list_topics, render_topic
from aimu.memory._index import chunk_document
from aimu.memory._topics import add_entry, edit_entry, normalize_topic

DAY, LATER = "2026-01-02", "2026-03-04"
TWO = "# travel\n\n## 2026-01-02\nLikes trains.\n\n## 2026-01-02\nAvoids red-eye flights.\n"
WITH_PROSE = TWO.replace("# travel\n", "# travel\n\nMy own notes.\n")


def test_the_first_entry_creates_the_titled_file():
    assert add_entry(None, "travel", "Likes trains.", DAY) == "# travel\n\n## 2026-01-02\nLikes trains.\n"


def test_a_later_entry_is_appended():
    first = add_entry(None, "travel", "Likes trains.", DAY)
    assert add_entry(first, "travel", "Avoids red-eye flights.", DAY) == TWO


def test_a_duplicate_is_not_added_whatever_its_date():
    assert add_entry(TWO, "travel", "Likes   trains.", LATER) is None


def test_a_fact_with_headings_and_newlines_stays_one_entry():
    text = add_entry(None, "travel", "## Trains\n## 2020-01-01\nare good", DAY)
    assert text == "# travel\n\n## 2026-01-02\nTrains ## 2020-01-01 are good\n"


@pytest.mark.parametrize("fact", ["", "  \n ", "```"])
def test_an_empty_fact_is_refused(fact):
    with pytest.raises(ValueError, match="empty"):
        add_entry(TWO, "travel", fact, DAY)


def test_adding_keeps_the_users_own_text():
    assert add_entry("My own notes.", "travel", "Likes trains.", DAY).startswith("My own notes.\n\n## 2026-01-02\n")


def test_adding_after_an_unclosed_code_block_is_refused():
    """The new heading would sit inside the block, so the entry would be neither dated nor its own passage."""
    with pytest.raises(ValueError, match="code block"):
        add_entry("# travel\n\n```\nunclosed", "travel", "Likes trains.", DAY)


def test_an_edit_restamps_only_its_entry():
    text = edit_entry(TWO, "Likes trains", "Loves trains", LATER)
    assert text == "# travel\n\n## 2026-03-04\nLoves trains.\n\n## 2026-01-02\nAvoids red-eye flights.\n"


def test_an_undated_entry_gains_a_date_when_edited():
    text = edit_entry(render_topic("imported", ["Likes trains."]), "Likes", "Loves", LATER)
    assert text == "# imported\n\n## 2026-03-04\nLoves trains.\n"


def test_emptying_an_entry_removes_it_and_emptying_the_last_returns_none():
    one = edit_entry(TWO, "Likes trains.", "", LATER)
    assert one == "# travel\n\n## 2026-01-02\nAvoids red-eye flights.\n"
    assert edit_entry(one, "Avoids red-eye flights.", "", LATER) is None


def test_prose_outside_entries_survives_and_keeps_the_file():
    one = edit_entry(WITH_PROSE, "Likes trains.", "", LATER)
    assert edit_entry(one, "Avoids red-eye flights.", "", LATER) == "# travel\n\nMy own notes.\n"


@pytest.mark.parametrize(
    "old, new, says",
    [
        ("no such text", "x", "0 times"),
        ("i", "x", "times"),
        ("", "x", "empty"),
        ("My own", "x", "inside one entry"),
        ("trains.\n\n## 2026-01-02\nAvoids", "x", "inside one entry"),
        ("Likes", "a\n## 2020-01-01\nb", "heading"),
        ("Likes", "```", "heading"),
    ],
)
def test_a_refused_edit_says_why(old, new, says):
    with pytest.raises(ValueError, match=says):
        edit_entry(WITH_PROSE, old, new, LATER)


@pytest.mark.parametrize(
    "given, name", [("Home network", "home-network"), (" Café / food ", "cafe-food"), ("travel", "travel")]
)
def test_normalize_topic(given, name):
    assert normalize_topic(given) == name


@pytest.mark.parametrize("given", ["", "../..", "日本", "x" * 41])
def test_normalize_topic_refuses(given):
    with pytest.raises(ValueError, match="letters, digits, and hyphens"):
        normalize_topic(given)


def test_each_entry_is_its_own_passage():
    assert [text for _, text in chunk_document("/travel.md", TWO)] == ["Likes trains.", "Avoids red-eye flights."]


def test_render_topic_dates_every_entry_alike():
    assert render_topic("imported", ["a", "b"]) == "# imported\n\n## Undated\na\n\n## Undated\nb\n"


def test_list_topics_names_only_valid_top_level_topics(tmp_path):
    (tmp_path / "sub").mkdir()
    for name in ("travel.md", "home-network.md", "Travel Plans.md", "sub/x.md", "notes.txt"):
        (tmp_path / name).write_text("x")
    assert list_topics(DocumentStore(persist_path=str(tmp_path))) == ["home-network", "travel"]


def test_render_topic_leaves_out_facts_that_come_to_nothing():
    """One unusable memory must not stop the rest from being brought in."""
    assert render_topic("imported", ["", "```", "a", "a"]) == "# imported\n\n## Undated\na\n"


@pytest.mark.parametrize("above", ["My own notes.\n\n", "---\ntags: [trips]\n---\n\n"])
def test_removing_the_last_entry_keeps_text_above_the_title(above):
    left = edit_entry(f"{above}# travel\n\n## 2026-01-02\nLikes trains.\n", "Likes trains.", "", LATER)
    assert left == f"{above}# travel\n"


@pytest.mark.parametrize(
    ("fact", "stored"),
    [
        ("```\n## Router reset\nHold the button.\n```", "Router reset Hold the button. ```"),
        ("```\n```\nx", "x"),
        ("```\n## 2020-01-01", "2020-01-01"),
    ],
)
def test_markup_after_a_leading_fence_cannot_start_a_section(fact, stored):
    text = add_entry(None, "home", fact, DAY)
    assert text == f"# home\n\n## {DAY}\n{stored}\n"
    assert add_entry(text, "home", fact, LATER) is None
    assert add_entry(text, "home", "Has a cat.", LATER).count("\n## ") == 2


def test_an_edit_that_repeats_another_entry_leaves_one_with_the_new_date():
    text = render_topic("home", ["Lives in Oslo.", "Has a cat.", "Lives in Bergen."], DAY)
    assert edit_entry(text, "Oslo", "Bergen", LATER) == (
        f"# home\n\n## {LATER}\nLives in Bergen.\n\n## {DAY}\nHas a cat.\n"
    )


def test_old_text_that_is_one_whole_entry_wins_over_a_longer_entry_holding_it():
    text = render_topic("family", ["The user's sister Ana is a nurse.", "Ana is a nurse."], DAY)
    assert edit_entry(text, "Ana is a nurse.", "Ana is a doctor.", LATER) == (
        f"# family\n\n## {DAY}\nThe user's sister Ana is a nurse.\n\n## {LATER}\nAna is a doctor.\n"
    )


def test_identical_entries_typed_by_hand_are_edited_as_one():
    text = f"# home\n\n## {DAY}\nLives in Bergen.\n\n## {LATER}\nLives in Bergen.\n"
    assert edit_entry(text, "Lives in Bergen.", "Lives in Lund.", LATER) == f"# home\n\n## {LATER}\nLives in Lund.\n"
    assert edit_entry(text, "Lives in Bergen.", "", LATER) is None
