"""
aimu.memory.mcp: MCP server exposing MemoryStore operations as tools.

The storage path is configured with the MEMORY_STORE_PATH environment
variable (defaults to ./memory_store).

Run as a standalone MCP server::

    python -m aimu.memory.mcp

Or connect programmatically::

    from aimu.memory.mcp import mcp
    client = MCPClient(server=mcp)
"""

from __future__ import annotations

import os

from fastmcp import FastMCP

from aimu.memory.semantic_store import SemanticMemoryStore

_DEFAULT_PERSIST_PATH = os.environ.get("MEMORY_STORE_PATH")  # None → ephemeral (in-memory)

mcp = FastMCP("AIMU Memory")
_store = SemanticMemoryStore(persist_path=_DEFAULT_PERSIST_PATH)


@mcp.tool()
def search_memories(search_request: str) -> str:
    """
    Search for memories about the user.

    Args:
        search_request: Information about the user that's relevant to the conversation.

    Returns:
        Information about the user that's relevant to the conversation.
    """
    facts = _store.search(search_request)
    return "\n".join(facts)


@mcp.tool()
def add_memories(memories: list[str]) -> None:
    """
    Add memories about the user.

    Args:
        memories: A list of memories, as strings, to save about the user.
    """
    for fact in memories:
        _store.store(fact)


@mcp.tool()
def delete_memory(memory: str) -> str:
    """
    Delete a specific stored memory (exact match).

    Args:
        memory: The exact memory string to remove.

    Returns:
        Whether the memory was found and deleted.
    """
    if not _store.delete(memory):
        return f"No memory has exactly this text, so nothing was deleted: {memory}"
    return f"Deleted: {memory}"


@mcp.tool()
def update_memory(memory: str, new_memory: str) -> str:
    """
    Replace a specific stored memory (exact match) with new text.

    Args:
        memory: The exact memory string to replace.
        new_memory: The memory to store in its place.

    Returns:
        Whether the memory was found and replaced.
    """
    if not _store.update(memory, new_memory):
        return f"No memory has exactly this text, so nothing was updated: {memory}"
    return f"Updated: {new_memory}"


@mcp.tool()
def list_memories() -> list[str]:
    """
    Return all stored memories.

    Returns:
        List of all stored memory strings.
    """
    return _store.list_all()


if __name__ == "__main__":
    mcp.run()
