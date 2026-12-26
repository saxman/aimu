"""make_topic_memory_tools: memory an agent keeps in Markdown topic files."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date

import pytest

from aimu.memory import DocumentStore
from aimu.tools.builtin import make_document_tools, make_memory_tools, make_topic_memory_tools

TODAY = date.today().isoformat()


def _by_name(store):
    return {fn.__name__: fn for fn in make_topic_memory_tools(store)}


@pytest.fixture
def store():
    return DocumentStore()


@pytest.fixture
def tools(store):
    return _by_name(store)


def test_names_are_distinct_from_the_other_memory_tools(tools):
    class Semantic:
        def update(self, identifier, content): ...

    others = {fn.__name__ for fn in make_memory_tools(Semantic(), allow_changes=True)}
    others |= {fn.__name__ for fn in make_document_tools(DocumentStore())}
    assert list(tools) == ["remember", "search_topics", "read_topic", "edit_topic"]
    assert not others & set(tools)


def test_re_exported_for_async():
    from aimu.aio.tools import builtin as aio_builtin

    assert aio_builtin.make_topic_memory_tools is make_topic_memory_tools


def test_remember_dates_the_entry_and_creates_the_topic(store, tools):
    reply = tools["remember"]("Home network", "The router is in the hall.")
    assert store.read("/home-network.md") == f"# home-network\n\n## {TODAY}\nThe router is in the hall.\n"
    assert "home-network" in reply


def test_remember_shows_close_entries_so_one_can_be_corrected(tools):
    tools["remember"]("home", "The user lives in Oslo.")
    reply = tools["remember"]("home", "The user lives in Bergen.")
    assert "Oslo" in reply and "edit_topic" in reply


def test_remembering_the_same_fact_twice_says_so_and_keeps_the_topic(store, tools):
    tools["remember"]("home", "The user lives in Oslo.")
    assert "Already" in tools["remember"]("home", "The user lives in Oslo.")
    assert store.read("/home.md").count("Oslo") == 1


def test_a_new_topic_lists_the_others(tools):
    tools["remember"]("travel", "Likes trains.")
    assert "travel" in tools["remember"]("trips", "Went to Bergen.")


@pytest.mark.parametrize("name", ["Travel", "travel.md", "/travel"])
def test_other_spellings_of_a_name_reach_one_file(store, tools, name):
    tools["remember"]("travel", "Likes trains.")
    tools["remember"](name, "Avoids red-eye flights.")
    assert store.list_paths() == ["/travel.md"]


def test_a_failing_search_does_not_stop_a_fact_being_stored(store, tools, monkeypatch):
    tools["remember"]("home", "The user lives in Oslo.")

    def broken(*args):
        raise OSError("index is locked")

    monkeypatch.setattr(store, "search_passages", broken)
    assert "Remembered" in tools["remember"]("home", "The user has a cat.")
    assert "cat" in store.read("/home.md")
    assert "index is locked" in tools["search_topics"]("cat")


def test_concurrent_remembers_all_land(tmp_path):
    tools = _by_name(DocumentStore(persist_path=str(tmp_path)))
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda n: tools["remember"]("log", f"Fact number {n}."), range(24)))
    assert (tmp_path / "log.md").read_text().count("Fact number") == 24


def test_search_names_topic_and_date(tools):
    tools["remember"]("travel", "Likes trains.")
    assert f"[travel, {TODAY}] Likes trains." in tools["search_topics"]("trains")


def test_search_with_no_match_says_so(tools):
    assert "No remembered" in tools["search_topics"]("zebras")


def test_a_hand_named_file_is_read_by_its_own_name(store, tools):
    store.write("/Travel Plans.md", "Bergen in May.")
    assert "Bergen in May." in tools["read_topic"]("Travel Plans")


def test_an_unknown_topic_lists_every_file(store, tools):
    store.write("/Travel Plans.md", "x")
    tools["remember"]("home", "The user lives in Oslo.")
    reply = tools["read_topic"]("nope")
    assert "home" in reply and "Travel Plans" in reply


def test_read_topic_windows_a_long_file_and_names_the_next_offset(store, tools):
    store.write("/log.md", "\n".join(f"line {n}" for n in range(1, 2501)))
    reply = tools["read_topic"]("log")
    assert "line 2000" in reply and "line 2001\n" not in reply
    assert "offset=2001" in reply
    assert "line 2500" in tools["read_topic"]("log", offset=2001)
    assert "past the end" in tools["read_topic"]("log", offset=9999)


def test_edit_corrects_in_place_and_search_stops_finding_the_old_text(tools):
    tools["remember"]("home", "The user lives in Oslo.")
    tools["edit_topic"]("home", "Oslo", "Bergen")
    found = tools["search_topics"]("where the user lives")
    assert "Bergen" in found and "Oslo" not in found


def test_a_hand_edit_made_after_a_read_is_kept(tmp_path):
    tools = _by_name(DocumentStore(persist_path=str(tmp_path)))
    tools["remember"]("home", "The user lives in Oslo.")
    tools["read_topic"]("home")
    path = tmp_path / "home.md"
    path.write_text(path.read_text() + "\nMy own note.\n")
    tools["edit_topic"]("home", "Oslo", "Bergen")
    assert "Bergen" in path.read_text() and "My own note." in path.read_text()


def test_emptying_the_last_entry_removes_the_topic(store, tools):
    tools["remember"]("home", "The user lives in Oslo.")
    assert "removed" in tools["edit_topic"]("home", "The user lives in Oslo.", "")
    assert store.list_paths() == []


def test_misses_are_messages(tools):
    assert "letters, digits, and hyphens" in tools["remember"]("日本", "x")
    assert "empty" in tools["remember"]("home", " ")
    assert "n_results must be 1 or greater" in tools["search_topics"]("x", n_results=0)
    assert "nope" in tools["edit_topic"]("nope", "a", "b")
    tools["remember"]("home", "The user lives in Oslo.")
    assert "0 times" in tools["edit_topic"]("home", "Paris", "Rome")


def test_an_unreadable_topic_is_named_and_left_alone(tmp_path):
    bad = b"\xff\xfe\x00bad"
    (tmp_path / "home.md").write_bytes(bad)
    tools = _by_name(DocumentStore(persist_path=str(tmp_path)))
    for reply in (
        tools["read_topic"]("home"),
        tools["remember"]("home", "The user lives in Oslo."),
        tools["edit_topic"]("home", "a", "b"),
    ):
        assert "home" in reply and "cannot be read" in reply
    assert (tmp_path / "home.md").read_bytes() == bad


def test_a_hand_named_file_is_reached_by_its_topic_name(store, tools):
    store.write("/Travel Plans.md", "# Trips\n\n## 2026-01-02\nLikes trains.\n")
    assert "Likes trains." in tools["read_topic"]("travel-plans")
    assert tools["remember"]("travel plans", "The user avoids red-eye flights.").startswith(
        "Remembered in Travel Plans."
    )
    assert tools["edit_topic"]("Travel plans", "trains", "ferries") == "Edited Travel Plans."
    assert store.list_paths() == ["/Travel Plans.md"]


def test_a_name_two_hand_named_files_share_is_not_guessed(store, tools):
    store.write("/Home Network.md", "a")
    store.write("/home_network.md", "b")
    for reply in (
        tools["read_topic"]("home-network"),
        tools["remember"]("home-network", "The router is in the hall."),
        tools["edit_topic"]("home-network", "a", "c"),
    ):
        assert "Home Network, home_network" in reply
    assert tools["read_topic"]("Home Network") == "a"
    assert len(store.list_paths()) == 2
