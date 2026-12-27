# Use topic memory

`make_topic_memory_tools(store)` gives an agent memory it keeps in Markdown files, one per topic, in a folder you can open. A fact that changes is corrected in place, a whole topic is one read, and you can edit or delete anything the agent wrote.

## Basic usage

```python
import aimu
from aimu.agents import Agent
from aimu.memory import DocumentStore
from aimu.tools.builtin import make_topic_memory_tools

store = DocumentStore(persist_path="./memory", index_path="./memory-index", extensions=[".md"])
agent = Agent(
    aimu.client("anthropic:claude-sonnet-4-6"),
    system_message="Remember lasting facts about the user. Search what you remember before answering questions about them.",
    tools=make_topic_memory_tools(store),
)

agent.run("I'd rather take a train than fly if it's under five hours.")
```

That leaves `./memory/travel.md`:

```markdown
# travel

## 2026-12-25
The user prefers trains to flights for trips under five hours.
```

Each entry is a section headed by the day it was last written. A search returns entries, not whole files. The topic and the day help it find an entry, but each entry is returned on its own, so it has to name its subject: "The user prefers trains", not "Prefers them".

Give memory a store of its own. In a folder with longer documents, a few short facts are easily outranked.

## The tools

| Tool | What it does |
|---|---|
| `remember(topic, fact)` | Adds an entry dated today, and creates the topic if it is new. Skips a fact the topic already holds word for word. |
| `search_topics(query, n_results=5)` | Finds entries across every topic, each with its topic and date. |
| `read_topic(topic, max_lines=2000, offset=1)` | Reads a whole topic. An unknown name returns the list of topics. |
| `edit_topic(topic, old_text, new_text)` | Replaces text inside one entry and dates it today. An empty `new_text` removes the text, and an entry left empty is removed. If the entry now says the same as another, only the edited one is kept. |

The names differ from those of `make_memory_tools` and `make_document_tools`, so one agent can hold all three.

## Correct a fact that changed

`remember` only adds, and its reply shows the closest entries already stored:

```
Remembered in work. The closest entries already stored are below; they may be unrelated. If the new fact makes one outdated, correct or remove that one with edit_topic.
- [work, 2026-03-02] The user works at Calder and Voss.
```

The model decides what is outdated, so an old fact can still survive beside its replacement. The dates in search results let the model, or you, tell which is newer.

`edit_topic` can erase, and there is no undo. To confirm each change first, [gate it](gate-tool-calls.md) with `tool_approval`.

## Edit the files yourself

Open a topic in any editor. Your changes show up in the next search or read, with no restart.

- Text outside a dated section, such as a note under the title, is yours. The agent can read and search it, and `edit_topic` refuses to change it.
- A section headed `## Undated` is an entry too. `edit_topic` gives it a date when it changes it.
- Two programs saving the same file at the same moment can lose one of the changes, so avoid editing a topic while the agent is writing to it.

## Search by meaning

Without an embedding model, search matches words. Pass one to match meaning as well (needs `aimu[memory]`):

```python
store = DocumentStore(
    persist_path="./memory",
    index_path="./memory-index",
    extensions=[".md"],
    embedding_client=aimu.embedding_client("hf:BAAI/bge-base-en-v1.5"),
)
```

Entries are embedded in the background. After a topic changes, all of its entries are found by their words only until it has been embedded again, which usually takes moments. `store.index_status().complete` says whether anything is waiting.

## Tell the agent which topics exist

`list_topics(store)` returns the topic names without opening a file, short enough for a system message:

```python
from aimu.memory import list_topics

system_message = f"You remember things about these topics: {', '.join(list_topics(store))}."
```

It leaves out a file whose name is not a topic name (lowercase letters, digits, and hyphens). The tools still reach such a file: `Travel Plans.md` answers to `travel-plans`.

## Bring in facts from elsewhere

`render_topic(topic, facts)` returns the text of a new topic file, with one `Undated` entry per fact:

```python
from aimu.memory import render_topic

store.write("/travel.md", render_topic("travel", ["The user prefers trains.", "The user's passport expires in 2029."]))
```

`write` replaces a file that is already there.

## Topic files or semantic memory

- Use **topic files** when you want to read and correct what an agent remembers, when facts change, or when the agent benefits from reading everything about one subject at once.
- Use **[semantic memory](use-semantic-memory.md)** for many short, independent facts nobody will read as a file.

## See also

- [Use document memory](use-document-memory.md): the store underneath, and tools for whole documents
- [Search document folders](search-document-folders.md): how passages are indexed and ranked
- [`make_topic_memory_tools`](../reference/api/tools.md)
