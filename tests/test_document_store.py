"""
Tests for DocumentStore and the document_mcp server tools.
"""

import pytest

import aimu.memory.document_mcp as document_mcp
from aimu.memory import DocumentStore
from tests.test_documents import _blank_pdf, _encrypted_pdf, minimal_pdf


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def store():
    """Ephemeral in-memory DocumentStore for each test."""
    return DocumentStore()


@pytest.fixture
def mcp_store(monkeypatch):
    """Replace the module-level _store with a fresh ephemeral DocumentStore."""
    fresh = DocumentStore()
    monkeypatch.setattr(document_mcp, "_store", fresh)
    return fresh


# ---------------------------------------------------------------------------
# DocumentStore: rich path-based API
# ---------------------------------------------------------------------------


def test_initial_store_is_empty(store):
    assert len(store) == 0
    assert store.list_paths() == []


def test_write_increases_count(store):
    store.write("/note.md", "Hello")
    assert len(store) == 1


def test_write_and_read_roundtrip(store):
    store.write("/prefs.md", "Use concise responses.")
    assert store.read("/prefs.md") == "Use concise responses."


def test_write_overwrites_existing(store):
    store.write("/note.md", "first")
    store.write("/note.md", "second")
    assert store.read("/note.md") == "second"
    assert len(store) == 1


def test_read_missing_path_raises(store):
    with pytest.raises(KeyError):
        store.read("/does-not-exist.md")


def test_edit_replaces_a_unique_occurrence(store):
    store.write("/doc.md", "foo bar")
    store.edit("/doc.md", "foo", "baz")
    assert store.read("/doc.md") == "baz bar"


def test_edit_refuses_an_ambiguous_match_and_writes_nothing(store):
    # This replaced the first of several until v0.31, which answered a question the caller
    # did not ask, silently, in the file. The count is in the message because "not unique"
    # without it gives the caller nothing to aim at.
    store.write("/doc.md", "foo foo bar")

    with pytest.raises(ValueError) as excinfo:
        store.edit("/doc.md", "foo", "baz")

    assert "appears 2 times" in str(excinfo.value)
    assert store.read("/doc.md") == "foo foo bar"


def test_edit_ambiguity_raises_the_same_type_as_a_missing_match(store):
    # The new failure keeps the old exception type on purpose: a caller already writing
    # `except ValueError` around edit() stays correct across this change.
    store.write("/doc.md", "foo foo")

    for old in ("foo", "nope"):
        with pytest.raises(ValueError):
            store.edit("/doc.md", old, "baz")


def test_edit_missing_path_raises(store):
    with pytest.raises(KeyError):
        store.edit("/missing.md", "old", "new")


def test_edit_missing_string_raises(store):
    store.write("/doc.md", "hello world")
    with pytest.raises(ValueError):
        store.edit("/doc.md", "not-here", "replacement")


def test_list_paths_returns_sorted(store):
    store.write("/b.md", "B")
    store.write("/a.md", "A")
    store.write("/c.md", "C")
    assert store.list_paths() == ["/a.md", "/b.md", "/c.md"]


def test_list_paths_with_prefix(store):
    store.write("/notes/todo.md", "task")
    store.write("/notes/done.md", "finished")
    store.write("/prefs.md", "settings")
    filtered = store.list_paths(prefix="/notes/")
    assert set(filtered) == {"/notes/todo.md", "/notes/done.md"}
    assert "/prefs.md" not in filtered


def test_search_full_text_matches_content(store):
    store.write("/a.md", "Paul works at Google")
    store.write("/b.md", "Sarah is the sister of Emma")
    results = store.search_full_text("Google")
    assert len(results) == 1
    assert results[0]["path"] == "/a.md"
    assert results[0]["content"] == "Paul works at Google"


def test_search_full_text_matches_path(store):
    store.write("/project-notes.md", "some content")
    results = store.search_full_text("project")
    assert any(r["path"] == "/project-notes.md" for r in results)


def test_search_full_text_case_insensitive(store):
    store.write("/doc.md", "UPPERCASE content")
    results = store.search_full_text("uppercase")
    assert len(results) == 1


def test_search_full_text_respects_n_results(store):
    for i in range(10):
        store.write(f"/doc{i}.md", "keyword")
    results = store.search_full_text("keyword", n_results=3)
    assert len(results) == 3


def test_search_full_text_empty_store(store):
    assert store.search_full_text("anything") == []


def test_delete_removes_document(store):
    store.write("/a.md", "content a")
    store.write("/b.md", "content b")
    store.delete("/a.md")
    assert len(store) == 1
    with pytest.raises(KeyError):
        store.read("/a.md")


def test_trash_moves_the_file_and_forgets_the_document(tmp_path):
    store = DocumentStore(persist_path=str(tmp_path))
    store.write("/notes/a.md", "zebra")
    assert [p.path for p in store.search_passages("zebra")] == ["/notes/a.md"]

    assert store.trash("notes/a.md") == "/.trash/notes/a.md"

    assert (tmp_path / ".trash/notes/a.md").read_text() == "zebra"
    assert not (tmp_path / "notes/a.md").exists()
    assert store.list_paths() == []
    assert store.search_passages("zebra") == []


def test_trash_never_replaces_an_earlier_trashed_file(tmp_path):
    store = DocumentStore(persist_path=str(tmp_path))
    trashed = []
    for text in ("first", "second", "third"):
        store.write("/a.md", text)
        trashed.append(store.trash("/a.md"))

    assert trashed == ["/.trash/a.md", "/.trash/a (2).md", "/.trash/a (3).md"]
    assert [(tmp_path / path.lstrip("/")).read_text() for path in trashed] == ["first", "second", "third"]


def test_trash_takes_files_the_store_cannot_read(tmp_path):
    (tmp_path / "scan.pdf").write_bytes(b"not a pdf")
    store = DocumentStore(persist_path=str(tmp_path))
    assert "/scan.pdf" in store.unreadable()

    store.trash("/scan.pdf")

    assert store.unreadable() == {}
    assert (tmp_path / ".trash/scan.pdf").read_bytes() == b"not a pdf"


@pytest.mark.parametrize("path", ["/missing.md", "/folder", "/.hidden.md", "/.trash/old.md", "/photo.png", "/"])
def test_trash_refuses_what_is_not_a_document(tmp_path, path):
    (tmp_path / "folder").mkdir()
    (tmp_path / ".trash").mkdir()
    for name in (".hidden.md", ".trash/old.md", "photo.png"):
        (tmp_path / name).write_text("kept")
    store = DocumentStore(persist_path=str(tmp_path), extensions=[".md"])

    with pytest.raises(KeyError):
        store.trash(path)

    assert (tmp_path / "folder").is_dir()
    for name in (".hidden.md", ".trash/old.md", "photo.png"):
        assert (tmp_path / name).read_text() == "kept"


def test_trash_stays_inside_the_folder(tmp_path):
    root, outside = tmp_path / "root", tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    (outside / "a.md").write_text("theirs")
    (root / "link").symlink_to(outside)
    store = DocumentStore(persist_path=str(root))
    with pytest.raises((KeyError, ValueError)):
        store.trash("/link/a.md")
    assert (outside / "a.md").read_text() == "theirs"

    (root / ".trash").symlink_to(outside)
    store.write("/mine.md", "mine")
    with pytest.raises(ValueError, match="outside"):
        store.trash("/mine.md")
    assert store.read("/mine.md") == "mine"
    assert sorted(p.name for p in outside.iterdir()) == ["a.md"]


def test_trash_needs_a_folder(store):
    store.write("/a.md", "content")
    with pytest.raises(ValueError, match="in memory"):
        store.trash("/a.md")
    assert store.read("/a.md") == "content"


def test_delete_nonexistent_is_noop(store):
    store.write("/a.md", "content")
    store.delete("/does-not-exist.md")
    assert len(store) == 1


def test_persistent_store_survives_reinstantiation(tmp_path):
    s1 = DocumentStore(persist_path=str(tmp_path))
    s1.write("/prefs.md", "Use bullet points.")
    s1.write("/context.md", "Project: AIMU")

    s2 = DocumentStore(persist_path=str(tmp_path))
    assert len(s2) == 2
    assert s2.read("/prefs.md") == "Use bullet points."
    assert s2.read("/context.md") == "Project: AIMU"


def test_persistent_edit_survives_reinstantiation(tmp_path):
    s1 = DocumentStore(persist_path=str(tmp_path))
    s1.write("/doc.md", "version one")
    s1.edit("/doc.md", "one", "two")

    s2 = DocumentStore(persist_path=str(tmp_path))
    assert s2.read("/doc.md") == "version two"


# ---------------------------------------------------------------------------
# Path normalization: "/foo.md" and "foo.md" address the same document, and a
# leading slash added by the disk reload never desyncs from the write-time key.
# ---------------------------------------------------------------------------


def test_read_tolerates_missing_leading_slash(store):
    store.write("/prefs.md", "hi")
    assert store.read("prefs.md") == "hi"  # no leading slash still resolves


def test_write_without_leading_slash_is_same_document(store):
    store.write("note.md", "first")
    store.write("/note.md", "second")  # same doc, not a second entry
    assert store.read("note.md") == "second"
    assert len(store) == 1
    assert store.list_paths() == ["/note.md"]


def test_persistent_read_without_leading_slash_after_reload(tmp_path):
    # The regression: a doc written without a leading slash became unreadable by its
    # original key after reload, because _load_from_disk re-keyed it with a slash.
    s1 = DocumentStore(persist_path=str(tmp_path))
    s1.write("notes/todo.md", "buy milk")
    assert s1.read("/notes/todo.md") == "buy milk"

    s2 = DocumentStore(persist_path=str(tmp_path))
    assert s2.read("notes/todo.md") == "buy milk"
    assert s2.read("/notes/todo.md") == "buy milk"


def test_delete_and_prefix_tolerate_missing_leading_slash(store):
    store.write("/notes/a.md", "a")
    store.write("/notes/b.md", "b")
    assert store.list_paths(prefix="notes") == ["/notes/a.md", "/notes/b.md"]
    store.delete("notes/a.md")  # no leading slash
    assert store.list_paths() == ["/notes/b.md"]


def test_load_skips_non_utf8_files(tmp_path):
    # A binary file sharing the persist dir must not abort the load of the text documents.
    s1 = DocumentStore(persist_path=str(tmp_path))
    s1.write("/notes.md", "keep me")
    (tmp_path / "report.pdf").write_bytes(b"%PDF-1.4\n\xe9\xff\x00binary")

    s2 = DocumentStore(persist_path=str(tmp_path))  # must not raise UnicodeDecodeError
    assert s2.read("/notes.md") == "keep me"
    assert "/report.pdf" not in s2.list_paths()


# ---------------------------------------------------------------------------
# MemoryStore abstract interface on DocumentStore
# ---------------------------------------------------------------------------


def test_store_auto_assigns_path(store):
    store.store("some content")
    assert len(store) == 1
    path = store.list_all()[0]
    assert path.startswith("/note-")
    assert path.endswith(".md")


def test_store_multiple_items(store):
    store.store("first")
    store.store("second")
    assert len(store) == 2


def test_search_abstract_returns_content_strings(store):
    store.write("/doc.md", "needle in a haystack")
    results = store.search("needle")
    assert isinstance(results, list)
    assert all(isinstance(r, str) for r in results)
    assert any("needle" in r for r in results)


def test_search_abstract_empty_store(store):
    assert store.search("anything") == []


def test_delete_abstract_removes_by_path(store):
    store.write("/to-remove.md", "content")
    store.delete("/to-remove.md")
    assert len(store) == 0


def test_list_all_returns_paths(store):
    store.write("/x.md", "X")
    store.write("/y.md", "Y")
    paths = store.list_all()
    assert set(paths) == {"/x.md", "/y.md"}


def test_len_matches_list_all(store):
    store.write("/a.md", "A")
    store.write("/b.md", "B")
    assert len(store) == len(store.list_all())


# ---------------------------------------------------------------------------
# document_mcp server tool tests
# ---------------------------------------------------------------------------


def test_mcp_memory_write_and_read(mcp_store):
    document_mcp.memory_write("/prefs.md", "Use concise responses.")
    content = document_mcp.memory_read("/prefs.md")
    assert content == "Use concise responses."


def test_mcp_memory_read_windows_a_long_memory(mcp_store):
    # The store is a directory a user can drop files into, so a memory can be paper-sized.
    # Returning one whole is how a single read spends the context window the task needs.
    document_mcp.memory_write("/paper.md", "\n".join(f"line {i}" for i in range(3000)))

    out = document_mcp.memory_read("/paper.md", max_lines=10)

    assert out.startswith("line 0")
    assert "truncated: showing lines 1-10 of 3000" in out
    assert "call memory_read with offset=11 to continue" in out


def test_mcp_memory_read_pages_a_memory_larger_than_one_window(mcp_store):
    body = [f"line {i}" for i in range(2500)]
    document_mcp.memory_write("/paper.md", "\n".join(body))

    seen, offset = [], 1
    while True:
        lines = document_mcp.memory_read("/paper.md", max_lines=1000, offset=offset).splitlines()
        truncated = bool(lines) and lines[-1].startswith("... (truncated")
        seen.extend(lines[:-1] if truncated else lines)
        if not truncated:
            break
        offset += 1000

    assert seen == body


def test_mcp_memory_read_offset_past_the_end_says_how_long_it_is(mcp_store):
    document_mcp.memory_write("/a.md", "one\ntwo\nthree")
    out = document_mcp.memory_read("/a.md", offset=99)
    assert "past the end" in out and "3 lines" in out


def test_mcp_memory_read_rejects_a_non_positive_offset(mcp_store):
    document_mcp.memory_write("/a.md", "one")
    assert "1-indexed" in document_mcp.memory_read("/a.md", offset=0)


def test_mcp_memory_read_still_raises_on_a_missing_path(mcp_store):
    # This server's documented contract, unlike the read_document tool's "not found" string.
    with pytest.raises(KeyError):
        document_mcp.memory_read("/nope.md")


def test_mcp_memory_write_returns_metadata(mcp_store):
    result = document_mcp.memory_write("/doc.md", "hello")
    assert result["path"] == "/doc.md"
    assert result["size"] == len("hello")


def test_mcp_memory_list_empty(mcp_store):
    assert document_mcp.memory_list() == []


def test_mcp_memory_list_returns_all(mcp_store):
    document_mcp.memory_write("/a.md", "A")
    document_mcp.memory_write("/b.md", "BB")
    items = document_mcp.memory_list()
    paths = {i["path"] for i in items}
    assert paths == {"/a.md", "/b.md"}


def test_mcp_memory_list_with_prefix(mcp_store):
    document_mcp.memory_write("/notes/todo.md", "task")
    document_mcp.memory_write("/prefs.md", "settings")
    items = document_mcp.memory_list(path_prefix="/notes/")
    assert len(items) == 1
    assert items[0]["path"] == "/notes/todo.md"


def test_mcp_memory_search(mcp_store):
    document_mcp.memory_write("/doc.md", "Paul works at Google")
    document_mcp.memory_write("/other.md", "Sarah lives in Paris")
    results = document_mcp.memory_search("Google")
    assert len(results) == 1
    assert results[0]["path"] == "/doc.md"


def test_mcp_memory_search_empty(mcp_store):
    assert document_mcp.memory_search("anything") == []


def test_mcp_memory_edit_refuses_an_ambiguous_match(mcp_store):
    # The model-facing path is where an ambiguous edit hurts most: the model cannot see
    # which occurrence changed without reading the memory back.
    document_mcp.memory_write("/doc.md", "timeout = 30\nretries = 3\ntimeout = 30\n")

    with pytest.raises(ValueError) as excinfo:
        document_mcp.memory_edit("/doc.md", "timeout = 30", "timeout = 60")

    assert "appears 2 times" in str(excinfo.value)
    assert document_mcp.memory_read("/doc.md") == "timeout = 30\nretries = 3\ntimeout = 30"


def test_mcp_memory_edit(mcp_store):
    document_mcp.memory_write("/doc.md", "old content")
    result = document_mcp.memory_edit("/doc.md", "old", "new")
    assert document_mcp.memory_read("/doc.md") == "new content"
    assert result["path"] == "/doc.md"


def test_mcp_memory_delete(mcp_store):
    document_mcp.memory_write("/a.md", "content")
    document_mcp.memory_write("/b.md", "content")
    document_mcp.memory_delete("/a.md")
    items = document_mcp.memory_list()
    assert len(items) == 1
    assert items[0]["path"] == "/b.md"


def test_mcp_memory_delete_nonexistent_is_noop(mcp_store):
    document_mcp.memory_write("/a.md", "content")
    document_mcp.memory_delete("/does-not-exist.md")
    assert len(document_mcp.memory_list()) == 1


# ---------------------------------------------------------------------------
# Read-through: with persist_path set, the directory *is* the store, so a file
# copied in (or removed) out-of-band by a user or another process is visible
# without reconstructing the store.
# ---------------------------------------------------------------------------


def test_list_paths_sees_file_copied_in_after_construction(tmp_path):
    store = DocumentStore(persist_path=str(tmp_path))
    (tmp_path / "handbook.md").write_text("The quarterly target is 40%.")

    assert store.list_paths() == ["/handbook.md"]


def test_read_sees_file_copied_in_after_construction(tmp_path):
    store = DocumentStore(persist_path=str(tmp_path))
    (tmp_path / "handbook.md").write_text("The quarterly target is 40%.")

    assert store.read("/handbook.md") == "The quarterly target is 40%."


def test_search_sees_file_copied_in_after_construction(tmp_path):
    store = DocumentStore(persist_path=str(tmp_path))
    (tmp_path / "handbook.md").write_text("The quarterly target is 40%.")

    assert store.search_full_text("quarterly") == [{"path": "/handbook.md", "content": "The quarterly target is 40%."}]


def test_read_sees_file_copied_into_subdirectory_after_construction(tmp_path):
    store = DocumentStore(persist_path=str(tmp_path))
    (tmp_path / "notes").mkdir()
    (tmp_path / "notes" / "todo.md").write_text("buy milk")

    assert store.list_paths() == ["/notes/todo.md"]
    assert store.read("notes/todo.md") == "buy milk"


def test_read_sees_content_edited_on_disk_after_construction(tmp_path):
    store = DocumentStore(persist_path=str(tmp_path))
    store.write("/doc.md", "version one")
    (tmp_path / "doc.md").write_text("version two")

    assert store.read("/doc.md") == "version two"


def test_list_paths_reflects_file_deleted_from_disk(tmp_path):
    store = DocumentStore(persist_path=str(tmp_path))
    store.write("/doc.md", "gone soon")
    (tmp_path / "doc.md").unlink()

    assert store.list_paths() == []
    assert len(store) == 0
    with pytest.raises(KeyError):
        store.read("/doc.md")


def test_ephemeral_store_is_unaffected_by_the_filesystem(tmp_path):
    # No persist_path: the in-memory dict stays the only source of truth.
    store = DocumentStore()
    (tmp_path / "stray.md").write_text("not mine")
    store.write("/doc.md", "mine")

    assert store.list_paths() == ["/doc.md"]


def test_unreadable_file_is_skipped_with_a_warning(tmp_path, caplog):
    store = DocumentStore(persist_path=str(tmp_path))
    store.write("/notes.md", "keep me")
    (tmp_path / "report.pdf").write_bytes(b"%PDF-1.4\n\xe9\xff\x00binary")

    with caplog.at_level("WARNING", logger="aimu.memory.document_store"):
        paths = store.list_paths()

    assert paths == ["/notes.md"]
    assert "report.pdf" in caplog.text


def test_dot_files_are_ignored_without_warning(tmp_path, caplog):
    # A .DS_Store / .gitkeep sharing the directory is not a document the user placed there,
    # so it must not be listed *or* reported as unreadable on every scan.
    store = DocumentStore(persist_path=str(tmp_path))
    store.write("/notes.md", "keep me")
    (tmp_path / ".DS_Store").write_bytes(b"\x00\x01binary")

    with caplog.at_level("WARNING", logger="aimu.memory.document_store"):
        paths = store.list_paths()

    assert paths == ["/notes.md"]
    assert caplog.text == ""


def test_dot_directories_are_ignored(tmp_path):
    store = DocumentStore(persist_path=str(tmp_path))
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "HEAD").write_text("ref: refs/heads/main")
    store.write("/notes.md", "keep me")

    assert store.list_paths() == ["/notes.md"]


def test_read_refuses_a_dot_file(tmp_path):
    store = DocumentStore(persist_path=str(tmp_path))
    (tmp_path / ".secret").write_text("not a document")

    with pytest.raises(KeyError):
        store.read("/.secret")


def test_unreadable_paths_reports_skipped_files(tmp_path):
    store = DocumentStore(persist_path=str(tmp_path))
    store.write("/notes.md", "keep me")
    (tmp_path / "paper.pdf").write_bytes(b"%PDF-1.4\n\xe9\xff\x00binary")

    assert store.unreadable_paths() == ["/paper.pdf"]


def test_unreadable_paths_excludes_dot_files(tmp_path):
    store = DocumentStore(persist_path=str(tmp_path))
    (tmp_path / ".DS_Store").write_bytes(b"\x00\x01binary")

    assert store.unreadable_paths() == []


def test_unreadable_paths_empty_for_ephemeral_store():
    assert DocumentStore().unreadable_paths() == []


def test_pdf_reads_as_extracted_text(tmp_path):
    (tmp_path / "paper.pdf").write_bytes(minimal_pdf(["Alpha results", "Beta methods"]))
    store = DocumentStore(persist_path=str(tmp_path))
    assert "/paper.pdf" in store.list_paths()
    text = store.read("/paper.pdf")
    assert "## Page 1" in text and "Alpha results" in text and "## Page 2" in text


def test_pdf_write_and_edit_refused(tmp_path):
    (tmp_path / "paper.pdf").write_bytes(minimal_pdf(["x"]))
    store = DocumentStore(persist_path=str(tmp_path))
    with pytest.raises(ValueError, match="PDFs are read-only"):
        store.write("/paper.pdf", "y")
    with pytest.raises(ValueError, match="PDFs are read-only"):
        store.edit("/Paper.PDF", "x", "y")
    with pytest.raises(ValueError, match="PDFs are read-only"):
        store.edit("/missing.pdf", "x", "y")


def test_scanned_and_encrypted_pdfs_are_unreadable_with_reason(tmp_path):
    (tmp_path / "scan.pdf").write_bytes(_blank_pdf())
    (tmp_path / "locked.pdf").write_bytes(_encrypted_pdf(minimal_pdf(["s"]), "u", "o"))
    store = DocumentStore(persist_path=str(tmp_path))
    reasons = store.unreadable()
    assert "OCR" in reasons["/scan.pdf"] and "password" in reasons["/locked.pdf"]
    assert store.unreadable_paths() == ["/locked.pdf", "/scan.pdf"]
    assert "/scan.pdf" not in store.list_paths()


def test_non_utf8_text_file_reason(tmp_path):
    (tmp_path / "notes.txt").write_bytes(b"\xe9\xff\x00")
    assert DocumentStore(persist_path=str(tmp_path)).unreadable() == {"/notes.txt": "not UTF-8 text"}
