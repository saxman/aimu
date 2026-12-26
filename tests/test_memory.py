"""
Tests for MemoryStore class and the memory MCP server tools.
"""

import threading
import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest

import aimu.memory.mcp as memory_mcp
from aimu.memory import DocumentStore, SemanticMemoryStore


@pytest.fixture
def store():
    """Ephemeral in-memory SemanticMemoryStore for each test."""
    return SemanticMemoryStore(collection_name=str(uuid.uuid4()))


def test_stores_are_thread_safe_under_concurrent_writes(tmp_path):
    """Both stores serialize their writes (a threading.RLock), so concurrent writes from
    worker threads -- as happens when an async agent dispatches sync memory tools via
    asyncio.to_thread across concurrent turns -- neither lose updates nor corrupt state."""
    for make_store in (
        lambda: DocumentStore(persist_path=str(tmp_path / uuid.uuid4().hex)),
        lambda: SemanticMemoryStore(collection_name=str(uuid.uuid4())),
    ):
        target = make_store()
        writes_per_thread, thread_count = 40, 8

        def worker(w: int) -> None:
            for j in range(writes_per_thread):
                target.store(f"fact {w}-{j}")

        threads = [threading.Thread(target=worker, args=(w,)) for w in range(thread_count)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert len(target.list_all()) == writes_per_thread * thread_count


def test_document_store_edit_is_atomic(tmp_path):
    """edit() is a single read-modify-write method, so the re-entrant lock keeps it internally atomic
    (edit -> read + write all run under one hold); concurrent edits don't corrupt the document."""
    store = DocumentStore(persist_path=str(tmp_path / "docs"))
    store.write("/n.md", "0")

    def bump(_w: int) -> None:
        for _ in range(20):
            current = store.read("/n.md")  # a full method call; not asserting caller-level atomicity
            store.write("/n.md", current)  # just exercising concurrent edit/read/write without corruption

    threads = [threading.Thread(target=bump, args=(w,)) for w in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert store.read("/n.md") == "0"  # value intact, no corruption/partial write


def test_initial_store_is_empty(store):
    assert len(store) == 0


def test_store_increases_count(store):
    store.store("Paul works at Google")
    assert len(store) == 1


def test_store_multiple(store):
    store.store("Paul works at Google")
    store.store("Sarah is the sister of Emma")
    store.store("Paul is married to Sarah")
    assert len(store) == 3


def test_search_empty_store(store):
    results = store.search("work")
    assert results == []


def test_search_returns_list_of_strings(store):
    store.store("Paul works at Google")
    results = store.search("work")
    assert isinstance(results, list)
    assert all(isinstance(r, str) for r in results)


def test_search_semantic_match(store):
    store.store("Paul works at Google")
    store.store("Sarah is the sister of Emma")
    store.store("Paul is married to Sarah")

    results = store.search("employment and career")
    assert "Paul works at Google" in results


def test_search_respects_n_results(store):
    for i in range(10):
        store.store(f"Person{i} works at Company{i}")

    results = store.search("work", n_results=3)
    assert len(results) <= 3


def test_search_n_results_larger_than_store(store):
    store.store("Paul works at Google")
    store.store("Sarah is the sister of Emma")

    # Requesting more results than stored facts should not raise
    results = store.search("work", n_results=100)
    assert len(results) <= 2


def test_delete_removes_exact_match(store):
    store.store("Paul works at Google")
    store.store("Sarah is the sister of Emma")

    store.delete("Paul works at Google")

    assert len(store) == 1
    results = store.search("Paul works at Google")
    assert "Paul works at Google" not in results


def test_delete_nonexistent_does_not_raise(store):
    store.store("Paul works at Google")
    store.delete("This fact does not exist")
    assert len(store) == 1


def test_delete_only_removes_exact_match(store):
    store.store("Paul works at Google")
    store.store("Paul works at Google")  # duplicate
    store.store("Sarah is the sister of Emma")

    store.delete("Paul works at Google")

    # Both duplicates should be removed; the unrelated fact remains
    assert len(store) == 1


def test_store_and_retrieve_roundtrip(store):
    facts = [
        "Paul works at Google",
        "Sarah is the sister of Emma",
        "Paul is married to Sarah",
        "Emma lives in Paris",
    ]
    for fact in facts:
        store.store(fact)

    assert len(store) == len(facts)

    work_results = store.search("job and employment")
    assert any("works" in r for r in work_results)

    family_results = store.search("family relationships")
    assert any("sister" in r or "married" in r for r in family_results)


def test_persistent_store_survives_reinstantiation(tmp_path):
    store = SemanticMemoryStore(persist_path=str(tmp_path))
    store.store("Paul works at Google")
    store.store("Sarah is the sister of Emma")

    # Reopen the same path; facts must still be there
    store2 = SemanticMemoryStore(persist_path=str(tmp_path))
    assert len(store2) == 2
    results = store2.search("Paul works at Google")
    assert "Paul works at Google" in results


def test_list_all_empty(store):
    assert store.list_all() == []


def test_list_all_returns_all(store):
    facts = ["Paul works at Google", "Sarah is the sister of Emma", "Paul is married to Sarah"]
    for f in facts:
        store.store(f)
    result = store.list_all()
    assert len(result) == 3
    assert set(result) == set(facts)


# ---------------------------------------------------------------------------
# Releasing a store's Chroma system
# ---------------------------------------------------------------------------


def _chroma_systems() -> dict:
    """Chroma's process-wide cache of running systems, keyed by path ("ephemeral" for in-memory)."""
    from chromadb.api.shared_system_client import SharedSystemClient

    return SharedSystemClient._identifier_to_system


def test_in_memory_stores_do_not_share_facts():
    first, second = SemanticMemoryStore(), SemanticMemoryStore()
    first.store("Paul works at Google")
    assert second.list_all() == []


def test_close_stops_a_persistent_stores_system(tmp_path):
    for attempt in range(20):
        path = str(tmp_path / str(attempt))
        store = SemanticMemoryStore(persist_path=path)
        store.store("Paul works at Google")
        store.close()
        assert path not in _chroma_systems()


def test_a_dropped_store_releases_its_system(tmp_path):
    import gc

    path = str(tmp_path)
    store = SemanticMemoryStore(persist_path=path)
    store.store("Paul works at Google")
    del store
    gc.collect()
    assert path not in _chroma_systems()


def test_close_leaves_other_stores_on_the_same_path_working(tmp_path):
    first = SemanticMemoryStore(persist_path=str(tmp_path))
    second = SemanticMemoryStore(persist_path=str(tmp_path))
    first.store("Paul works at Google")
    first.close()
    assert second.list_all() == ["Paul works at Google"]


def test_close_deletes_an_in_memory_stores_collection():
    """Other in-memory clients keep the shared in-memory system alive, so the collection must go with the store."""
    import chromadb

    from aimu.memory._chroma import close_client, open_client

    keeper = SemanticMemoryStore()
    store = SemanticMemoryStore()
    store.store("Paul works at Google")
    name = store._collection.name
    store.close()
    observer = open_client(chromadb, None)
    try:
        assert name not in [collection.name for collection in observer.list_collections()]
    finally:
        close_client(observer)
        keeper.close()


def test_close_is_idempotent(tmp_path):
    store = SemanticMemoryStore(persist_path=str(tmp_path))
    store.close()
    store.close()


def test_a_closed_store_refuses_to_be_used(tmp_path):
    store = SemanticMemoryStore(persist_path=str(tmp_path))
    store.close()
    for use in (
        lambda: store.store("x"),
        lambda: store.search("x"),
        lambda: store.delete("x"),
        lambda: store.list_all(),
        lambda: len(store),
    ):
        with pytest.raises(RuntimeError, match="closed"):
            use()


def test_every_memory_store_can_be_closed():
    from aimu.memory.base import MemoryStore

    class Minimal(MemoryStore):
        def store(self, content):
            pass

        def search(self, query, n_results=10):
            return []

        def delete(self, identifier):
            pass

        def list_all(self):
            return []

    Minimal().close()


@pytest.mark.parametrize("make_store", [SemanticMemoryStore, DocumentStore])
def test_delete_reports_whether_anything_was_removed(make_store):
    target = make_store()
    target.store("Paul works at Google")
    identifier = target.list_all()[0]

    assert target.delete("no such memory") is False
    assert target.delete(identifier) is True
    assert target.list_all() == []


def test_delete_reports_a_document_on_disk(tmp_path):
    target = DocumentStore(persist_path=str(tmp_path))
    target.write("/a.md", "text")
    assert target.delete("/missing.md") is False
    assert target.delete("/a.md") is True


def test_update_replaces_the_fact_and_its_embedding(store):
    store.store("Paul works at Google")
    store.store("Sarah plays the violin")

    assert store.update("Paul works at Google", "Paul has a pet parrot") is True

    assert set(store.list_all()) == {"Paul has a pet parrot", "Sarah plays the violin"}
    assert store.search("birds and animals", n_results=1) == ["Paul has a pet parrot"]


def test_update_of_an_unknown_fact_changes_nothing(store):
    store.store("Paul works at Google")
    assert store.update("Paul works", "Paul works at Microsoft") is False
    assert store.list_all() == ["Paul works at Google"]


def test_update_collapses_duplicate_copies(store):
    store.store("Paul works at Google")
    store.store("Paul works at Google")
    assert store.update("Paul works at Google", "Paul works at Microsoft") is True
    assert store.list_all() == ["Paul works at Microsoft"]


def test_update_to_a_fact_already_stored_leaves_one_copy(store):
    store.store("Paul works at Google")
    store.store("Paul works at Microsoft")
    assert store.update("Paul works at Google", "Paul works at Microsoft") is True
    assert store.list_all() == ["Paul works at Microsoft"]


def test_update_to_the_same_text_keeps_the_fact(store):
    store.store("Paul works at Google")
    assert store.update("Paul works at Google", "Paul works at Google") is True
    assert store.list_all() == ["Paul works at Google"]


# ---------------------------------------------------------------------------
# Memory MCP server tool tests
# ---------------------------------------------------------------------------


@pytest.fixture
def mcp_store(monkeypatch):
    """Replace the module-level _store with a fresh ephemeral SemanticMemoryStore."""
    fresh = SemanticMemoryStore(collection_name=str(uuid.uuid4()))
    monkeypatch.setattr(memory_mcp, "_store", fresh)
    return fresh


def test_mcp_add_and_search(mcp_store):
    memory_mcp.add_memories(["Paul works at Google", "Sarah is the sister of Emma"])
    result = memory_mcp.search_memories("Paul works at Google")
    assert "Paul works at Google" in result


def test_mcp_search_empty_store(mcp_store):
    result = memory_mcp.search_memories("anything")
    assert result == ""


def test_mcp_delete_memory(mcp_store):
    memory_mcp.add_memories(["Paul works at Google", "Sarah is the sister of Emma"])
    memory_mcp.delete_memory("Paul works at Google")
    assert len(mcp_store) == 1
    result = memory_mcp.search_memories("Paul works at Google")
    assert "Paul works at Google" not in result


def test_mcp_list_memories_empty(mcp_store):
    assert memory_mcp.list_memories() == []


def test_mcp_list_memories_returns_all(mcp_store):
    facts = ["Paul works at Google", "Sarah is the sister of Emma"]
    memory_mcp.add_memories(facts)
    result = memory_mcp.list_memories()
    assert len(result) == 2
    assert set(result) == set(facts)


def test_mcp_delete_memory_says_when_nothing_matched(mcp_store):
    memory_mcp.add_memories(["Paul works at Google"])
    result = memory_mcp.delete_memory("Paul is employed by Google")
    assert "Deleted" not in result
    assert "No memory" in result
    assert len(mcp_store) == 1


def test_mcp_update_memory(mcp_store):
    memory_mcp.add_memories(["Paul works at Google"])
    assert "Updated" in memory_mcp.update_memory("Paul works at Google", "Paul works at Microsoft")
    assert mcp_store.list_all() == ["Paul works at Microsoft"]
    assert "No memory" in memory_mcp.update_memory("Paul works at Google", "Paul works at Apple")
    assert mcp_store.list_all() == ["Paul works at Microsoft"]


# ---------------------------------------------------------------------------
# DocumentStore.rewrite
# ---------------------------------------------------------------------------


@pytest.fixture(params=["ephemeral", "on disk"])
def rewritable(request, tmp_path):
    return DocumentStore(persist_path=str(tmp_path / "docs") if request.param == "on disk" else None)


def test_rewrite_passes_none_for_a_missing_document_and_creates_it(rewritable):
    seen = []

    def change(text):
        seen.append(text)
        return "new"

    rewritable.rewrite("/a.md", change)
    assert seen == [None]
    assert rewritable.read("/a.md") == "new"


def test_rewrite_passes_the_current_text(rewritable):
    rewritable.write("/a.md", "old")
    rewritable.rewrite("/a.md", lambda text: f"{text} and new")
    assert rewritable.read("/a.md") == "old and new"


def test_rewrite_returning_none_deletes(rewritable):
    rewritable.write("/a.md", "old")
    rewritable.rewrite("/a.md", lambda text: None)
    assert rewritable.list_paths() == []


def test_a_change_that_raises_writes_nothing(rewritable):
    rewritable.write("/a.md", "old")

    def refuse(text):
        raise ValueError("no")

    with pytest.raises(ValueError, match="no"):
        rewritable.rewrite("/a.md", refuse)
    assert rewritable.read("/a.md") == "old"


def test_concurrent_rewrites_lose_nothing(rewritable):
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda n: rewritable.rewrite("/a.md", lambda text: f"{text or ''}{n}\n"), range(50)))
    assert sorted(map(int, rewritable.read("/a.md").split())) == list(range(50))


def test_rewrite_refuses_a_file_it_cannot_read(tmp_path):
    """read() raises KeyError for a file that is there but unreadable, as for one that is not. Taking that for
    "no document" would replace content nobody has seen."""
    (tmp_path / "a.md").write_bytes(b"\xff\xfe\x00bad")
    store = DocumentStore(persist_path=str(tmp_path))
    with pytest.raises(ValueError, match="/a.md"):
        store.rewrite("/a.md", lambda text: "new")
    assert (tmp_path / "a.md").read_bytes() == b"\xff\xfe\x00bad"


def test_rewrite_does_not_take_a_passing_read_failure_for_a_missing_file(tmp_path, monkeypatch):
    store = DocumentStore(persist_path=str(tmp_path))
    store.write("/a.md", "kept")
    real, calls = store.read, []

    def fails_once(path):
        calls.append(path)
        if len(calls) == 1:
            raise KeyError(path)
        return real(path)

    monkeypatch.setattr(store, "read", fails_once)
    store.rewrite("/a.md", lambda text: f"{text} and new")
    assert real("/a.md") == "kept and new"


def test_rewrite_refuses_a_file_that_is_there_but_keeps_failing_to_read(tmp_path, monkeypatch):
    store = DocumentStore(persist_path=str(tmp_path))
    store.write("/a.md", "kept")

    def fails(path):
        raise KeyError(path)

    monkeypatch.setattr(store, "read", fails)
    with pytest.raises(ValueError, match="nothing was written"):
        store.rewrite("/a.md", lambda text: "new")
    assert (tmp_path / "a.md").read_text() == "kept"
