# CLI

AIMU's CLI surface is a handful of `python -m` entry points: the bundled FastMCP tool/memory/prompt servers, plus an A2A agent server.

## Tools server

```bash
python -m aimu.tools.mcp
```

Runs a FastMCP server that registers every function in `aimu.tools.builtin.ALL_TOOLS` (weather, search, calculate, get_web_content, wikipedia, list_directory, read_file, echo, get_current_date_and_time, convert_time).

Connect from another process:

```python
from aimu.tools import MCPClient
mcp = MCPClient({"mcpServers": {"aimu": {"command": "python", "args": ["-m", "aimu.tools.mcp"]}}})
```

## A2A agent server

Requires the `a2a` extra (`pip install 'aimu[a2a]'`). Exposes a single AIMU `Agent` over the Agent2Agent protocol: the agent-level analog of the tools server above (which serves *tools*; this serves a whole *agent*).

```bash
python -m aimu.agents.a2a \
    --model anthropic:claude-sonnet-4-6 \
    --system "You are a helpful research assistant." \
    --port 9000
```

Flags: `--model` (defaults to `AIMU_LANGUAGE_MODEL` / a locally available model), `--system`, `--name`, `--host` (default `127.0.0.1`), `--port` (default `9000`).

Connect from another process:

```python
from aimu.agents import RemoteAgent
remote = RemoteAgent.connect("http://localhost:9000")
print(remote.run("Summarise the latest on small language models."))
```

This CLI serves only a plain `Agent`. To serve an arbitrary `Runner` (a workflow, a custom agent), call `aimu.agents.serve_a2a(runner, port=9000)` from your own script.

## Semantic memory server

```bash
MEMORY_STORE_PATH=./.aimu/memory python -m aimu.memory.mcp
```

Wraps `SemanticMemoryStore`. Tools registered:

- `search_memories(search_request)`
- `add_memories(memories)`
- `update_memory(memory, new_memory)`
- `delete_memory(memory)`
- `list_memories()`

Reads `MEMORY_STORE_PATH` (default: in-memory).

## Document memory server

```bash
DOCUMENT_STORE_PATH=./.aimu/docs python -m aimu.memory.document_mcp
```

Wraps `DocumentStore` with path-addressed memory tools (AIMU's own names and parameters, not wire-compatible with Anthropic's memory tool or its Managed Agents memory stores):

- `memory_list(path_prefix)`
- `memory_search(query)`
- `memory_read(path)`
- `memory_write(path, content)`
- `memory_edit(path, old_str, new_str)`: `old_str` must match exactly once; zero or many raises and writes nothing
- `memory_delete(path)`

Reads `DOCUMENT_STORE_PATH` (default: in-memory).

## Prompt catalog server

```bash
PROMPT_CATALOG_PATH=./.aimu/prompts.db python -m aimu.prompts.mcp
```

Wraps `PromptCatalog`. Tools registered:

- `get_prompt(name, model_id)`
- `list_prompts()`
- `store_prompt_version(name, model_id, prompt, metrics)`

Reads `PROMPT_CATALOG_PATH` (default: `prompts.db` in cwd).

## Web chat apps

Not strictly CLI but launched the same way (install the UI stack with `pip install aimu[web]`):

```bash
streamlit run examples/web/streamlit_chatbot.py     # Streamlit UI
python examples/web/gradio_chatbot_basic.py         # Gradio UI
```

Both demo a full-featured chat with streaming, tool calls, and persistent history.

The personal-assistant example also ships a WebSocket front end (a Starlette server + a `WebChannel`):

```bash
python examples/personal-assistant/web_assistant.py --model ollama:qwen3:8b --port 8000   # then open http://127.0.0.1:8000
```

## See also

- [Environment variables](env-vars.md): every var these commands read
- [How-to: use MCP tools](../how-to/use-mcp-tools.md): attaching MCP servers to a client
