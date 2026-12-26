# Use semantic memory

`SemanticMemoryStore` stores natural-language facts and retrieves them by semantic similarity. Backed by [ChromaDB](https://www.trychroma.com/): cosine-similarity vector search, in-process, persisted to a directory.

Requires the `memory` extra: `pip install aimu[memory]`. Until `onnxruntime` (a ChromaDB dependency) publishes
Python 3.15 wheels, this extra installs only on Python 3.14.

## Basic usage

```python
from aimu.memory import SemanticMemoryStore

store = SemanticMemoryStore(persist_path="./memory_store")

store.store("Paul works at Google")
store.store("Paul lives in San Francisco")
store.store("Paul has two cats")

store.search("employment")     # → ["Paul works at Google"]
store.search("where is Paul")  # → ["Paul lives in San Francisco"]
store.search("Paul's pets")    # → ["Paul has two cats"]
```

Pass `persist_path=None` (or omit) for an in-memory store, useful for tests. Each in-memory store is private to its instance, whatever its `collection_name`, and its facts are lost when it closes.

## Close a store

A store holds a Chroma client open, and Chroma runs a system with its own threads for each path until the last client on that path is released. Call `close()` when you are done with a store:

```python
store.close()
store.close()        # a second call does nothing
store.search("x")    # RuntimeError: the store is closed
```

A closed store cannot be used again. A persistent store's facts stay on disk, so construct a new `SemanticMemoryStore` at the same `persist_path` to keep using them. A store that is garbage-collected without `close()` is released then, but a host that builds a store per connection or per test should close each one. `close()` is declared on `MemoryStore`, so a host can close any store without checking its type.

## Change the embedding model

Facts are embedded with ChromaDB's built-in model unless you pass `embedding_client=`. A persistent store records which model it was built with, because vectors from two models cannot be compared: a search across them returns the wrong facts, often with no error. Opening the store with another model raises `ValueError`.

To change models, pass `reembed=True`:

```python
store = SemanticMemoryStore(
    persist_path="./memory_store",
    embedding_client=aimu.embedding_client("ollama:nomic-embed-text"),
    reembed=True,
)
```

This embeds every stored fact again, then replaces the old vectors. If embedding fails partway, the store is unchanged. With a hosted model, every fact is sent to its provider. Once the recorded model matches, `reembed=True` does nothing, so it is safe to leave on. Close any other store on the same path first.

A `max_distance` chosen for one model will not suit another, so check yours after a change.

A store written before AIMU recorded the model is checked the first time you open it, by embedding one stored fact and comparing it with its saved vector. If you ever opened that store with two different models, pass `reembed=True` the first time: one fact cannot show a mixture.

## Distance cutoff

`max_distance` filters out matches below the cosine-similarity threshold. Distance ranges from `0` (identical) to `2` (maximally dissimilar); useful range is roughly 0.3–0.6:

```python
store.search("employment", max_distance=0.4)   # only close matches
store.search("employment", n_results=10)       # top 10 regardless of distance
```

`max_distance=None` (the default) returns the top `n_results` unconditionally.

## Manage entries

```python
store.list_all()              # every fact as a list of strings
len(store)                    # count
store.delete("Paul has two cats")   # exact-string match; returns False if not present
store.update("Paul works at Google", "Paul works at Microsoft")  # exact-string match; returns False if not present
```

## Use as in-process agent tools

`make_memory_tools(store)` wraps the store as three `@tool`-decorated functions (`store_memory`, `search_memories`, and `list_memories`) that an agent can call directly without a separate MCP server process:

```python
from aimu.memory import SemanticMemoryStore
from aimu.tools.builtin import make_memory_tools
from aimu.agents import Agent
import aimu

store = SemanticMemoryStore(persist_path="./memory_store")
agent = Agent(
    aimu.client("anthropic:claude-sonnet-4-6"),
    system_message="Use store_memory to save facts the user shares, and search_memories before answering questions about them.",
    tools=make_memory_tools(store),
)

agent.run("Remember that my preferred language is Python.")
agent.run("What do you know about my programming preferences?")
```

Pass the result to `make_tools(..., memory_store=store)` to combine memory with the full built-in tool set:

```python
from aimu.tools.builtin import make_tools

tools = make_tools(base_client, memory_store=store)
agent = Agent(base_client, tools=tools)
```

The store is always explicit (there is no env-var singleton) because `persist_path` and collection name are meaningful choices. For cross-process or multi-agent memory, use the MCP server instead.

### Let the agent update and delete memories

By default an agent can only add memories, so an outdated fact keeps coming back from search beside its replacement. Pass `allow_changes=True` to let it clean up:

```python
agent = Agent(
    client,
    system_message="Search memory before answering. When a fact changes, update or delete the old memory.",
    tools=make_memory_tools(store, allow_changes=True),
)
```

This adds `update_memory(memory, new_content)` and `delete_memory(memory)`. Both need the memory's exact text; when nothing matches, they change nothing and return the closest memories so the model can retry. It also changes `store_memory`, which skips an identical memory and otherwise answers with the three closest memories already stored:

```
Stored. The closest memories already stored are below; they may be unrelated. If the new memory makes one of them outdated or redundant, remove that one with delete_memory.
- Paul works at Google
- Paul lives in Seattle
- Paul is married to Sarah
```

The model decides what is outdated, and a deletion is permanent. To confirm each change first, [gate the two tools](gate-tool-calls.md) with `tool_approval`. With `make_tools`, the argument is `allow_memory_changes=True`.

`allow_changes=True` raises `ValueError` for a `DocumentStore`, which identifies documents by path; use [`make_document_tools`](use-document-memory.md#path-based-document-tools) there.

## Expose as MCP tools

Run the bundled memory MCP server:

```bash
MEMORY_STORE_PATH=./memory_store python -m aimu.memory.mcp
```

It registers `search_memories`, `add_memories`, `update_memory`, `delete_memory`, and `list_memories` tools. Attach it to any agent:

```python
from aimu.tools import MCPClient
from aimu.agents import Agent
mem = MCPClient({"mcpServers": {"memory": {"command": "python", "args": ["-m", "aimu.memory.mcp"]}}})
agent = Agent(client, tools=mem.as_tools())
```

## See also

- [Use document memory](use-document-memory.md): path-based document store
- [Use topic memory](use-topic-memory.md): facts in Markdown files, one per topic, that you can read and correct
- [`aimu.memory.SemanticMemoryStore`](../reference/api/memory.md)
- Notebook [12 - Memory](https://github.com/saxman/aimu/blob/main/notebooks/12-memory.qmd)
