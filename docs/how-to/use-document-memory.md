# Use document memory

`DocumentStore` is a path-based document store in the spirit of [Anthropic's memory tool](https://docs.claude.com/en/api/memory): documents addressed by path, stored as plain text, retrieved by lookup or full-text search. Its method names (`write`, `read`, `edit`, `list_paths`, `search_full_text`, `delete`) are AIMU's own; it is **not** a drop-in replacement for anything of Anthropic's, whose memory tool spells these `view`/`create`/`str_replace`/`insert`/`delete`/`rename` and whose Managed Agents memory stores are id-addressed and reached as a mounted filesystem.

## Basic usage

```python
from aimu.memory import DocumentStore

store = DocumentStore(persist_path="./doc_store")

store.write("/preferences.md", "Always use concise responses.")
store.write("/notes/2026/q1.md", "Focus on inference latency.")

store.read("/preferences.md")
# 'Always use concise responses.'

store.list_paths(prefix="/notes/")
# ['/notes/2026/q1.md']
```

Pass `persist_path=None` for ephemeral, in-memory use.

## The directory is the store

With `persist_path` set, that directory *is* the store: every `read`, `list_paths`, and
`search_full_text` call goes to the filesystem. So you can hand an agent a document by copying a
file into the directory, and it shows up on the next call, with no restart and no ingest step:

```python
store = DocumentStore(persist_path="./doc_store")
# ...copy handbook.md into ./doc_store from anywhere...
store.list_paths()
# ['/handbook.md']
```

These rules decide what counts as a document:

- **UTF-8 text and PDFs.** A PDF is converted to Markdown when read (one `## Page N` heading per page), so
  it can be read and searched like any document, but it is read-only: `write` and `edit` on a `.pdf` path
  raise `ValueError`. Any other non-text file, and a PDF with no text layer (scanned) or a password, is
  skipped and logged at `WARNING` naming the file, so you can see why a document never appears.
  `store.unreadable()` returns `{path: reason}` for each, and `list_documents` shows the agent the
  same. For a non-text file, convert it to text (or Markdown) first; a scanned PDF needs OCR.
- **Dot-files and dot-directories are ignored**, silently: `.DS_Store`, `.git/`, `.gitkeep` are
  not documents anyone placed there.

For a *read-only* folder of reference material, consider `builtin.fs` (`list_directory` +
`read_file`) instead: no store object, and no write surface once you scope the group with
`builtin.select(builtin.fs, exclude=builtin.unscoped)`, since `builtin.fs` itself now carries
`write_file` and `edit_file`. `DocumentStore` earns its keep when the
agent also writes back.

To search a folder by passage (which file, which heading or page) with optional vectors, see
[Search document folders](search-document-folders.md).

## Edit existing documents

```python
store.edit("/preferences.md", old_str="concise", new_str="detailed")
# Replaces the one occurrence of "concise" with "detailed"
# Raises ValueError if "concise" is absent, or appears more than once
```

`old_str` must match exactly once. Two matches raise and write nothing, rather than
changing whichever came first: a partial edit is discovered later, by whoever reads the
document, which is the worst time to discover it. Include surrounding text to make the
match unique. If you do mean the first of several, say so where it can be seen:

```python
store.write(path, store.read(path).replace(old_str, new_str, 1))
```

## Search

`search_full_text(query, n_results=10)` returns a list of `{"path", "content"}` dicts, case-insensitive substring match:

```python
store.search_full_text("inference")
# [{"path": "/notes/2026/q1.md", "content": "Focus on inference latency."}]
```

## MemoryStore interface

`DocumentStore` also implements the abstract `MemoryStore` interface used by `SemanticMemoryStore`:

- `store(content)` auto-assigns `/note-{uuid}.md` and writes
- `search(query, n_results)` wraps `search_full_text()`
- `delete(identifier)` treats the identifier as a path. The file is removed for good; `trash(path)` moves it to a
  `.trash` folder inside the store's folder instead

This lets you swap the two stores in code that only needs the common interface.

## Use as in-process agent tools

`make_memory_tools(store)` wraps the store as three `@tool`-decorated functions (`store_memory`, `search_memories`, and `list_memories`) that an agent can call directly without a separate MCP server process:

```python
from aimu.memory import DocumentStore
from aimu.tools.builtin import make_memory_tools
from aimu.agents import Agent
import aimu

store = DocumentStore(persist_path="./doc_store")
agent = Agent(
    aimu.client("anthropic:claude-sonnet-4-6"),
    system_message="Use store_memory to save notes and search_memories to find them.",
    tools=make_memory_tools(store),
)

agent.run("Save a note: the API deadline is June 15.")
agent.run("When is the API deadline?")
```

`search_memories` on a `DocumentStore` does case-insensitive full-text search (the same as `search_full_text()`), while on a `SemanticMemoryStore` it does vector similarity search. The agent interface is identical for both.

Pass the result to `make_tools(..., memory_store=store)` to combine memory with the full built-in tool set.

### Path-based document tools

`make_memory_tools` exposes the generic `MemoryStore` interface (store / search / list). To give an agent the document store's richer path-based API, use `make_document_tools(store)`, which returns `save_document(path, content)`, `read_document(path, max_lines=2000, offset=1)`, `edit_document(path, old_str, new_str)`, `list_documents()`, and `search_documents(query)`:

```python
from aimu.tools.builtin import make_document_tools

agent.tools += make_document_tools(store)
```

Because these tool names are distinct from `make_memory_tools`' (`store_memory` etc.), one agent can carry both: a `SemanticMemoryStore` for facts and a `DocumentStore` for documents. These are the in-process counterpart to the `aimu.memory.document_mcp` server below.

**To change part of a document, use `edit_document`.**
`read_document` returns a *window* of a long document and `save_document` replaces the whole
thing, so the read-modify-save round-trip would delete everything outside the window. It is
refused: `save_document` will not replace a document whose current text it has not shown the
model in full, so an agent that read one window gets an error naming `edit_document` instead
of a quietly truncated document.

A full read grants permission to replace; a truncated read takes it back; creating a new
document needs no read at all; and a document changed out-of-band after the read no longer
matches, so the permission lapses. The tracking is per `make_document_tools(...)` call and
in-process, so two agents over one store each answer for what they have read. A programmatic
caller is unaffected: `store.write()` has no such guard, because the caller holds the
document and the tools exist to keep a *model* from discarding text it has never seen.

`save_document` also refuses to replace a file that is in the folder but cannot be read (not UTF-8,
over `max_file_bytes`, or one the process may not open), naming why: `read_document` cannot show it,
so a replacement would destroy it unseen. `store.unreadable_reason(path)` is what tells that file from
a path with nothing there, which `store.read` cannot, since it raises `KeyError` for both.

## Expose as MCP tools

```bash
DOCUMENT_STORE_PATH=./doc_store python -m aimu.memory.document_mcp
```

Registers `memory_list`, `memory_search`, `memory_read`, `memory_write`, `memory_edit`, `memory_delete`. These are AIMU's own names and parameters. They are **not** wire-compatible with Anthropic's memory tool (whose commands are `view` / `create` / `str_replace` / `insert` / `delete` / `rename`) or with its Managed Agents memory stores (id-addressed, and reached inside a session as a mounted filesystem). Unlike the in-process tools above, these raise rather than returning a message on a miss.

## When to pick this vs semantic memory

- Use **`DocumentStore`** when you want named locations (`/preferences.md`, `/projects/x/spec.md`) and substring search. Best for agent scratchpads, configuration, and structured notes.
- Use **`SemanticMemoryStore`** when you want fuzzy retrieval of small natural-language facts ("Paul lives in San Francisco" found by searching for "where is Paul"). Best for episodic memory.

## See also

- [`aimu.memory.DocumentStore`](../reference/api/memory.md)
- [Use semantic memory](use-semantic-memory.md)
- [Use topic memory](use-topic-memory.md): short facts kept in this store, one file per topic
