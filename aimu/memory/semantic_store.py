"""
aimu.memory.store: Semantic fact storage using subject-predicate-object triples.

Facts like "Paul works at Google" are stored in ChromaDB and can be retrieved
by semantic topic (e.g. "work", "family life") or by exact subject.
"""

from __future__ import annotations

import threading
import uuid
import weakref
from typing import Any, Optional

try:
    import chromadb
except ImportError as exc:  # pragma: no cover - exercised via tests/test_optional_extras.py
    if exc.name != "chromadb":
        raise
    raise ImportError("SemanticMemoryStore requires the [memory] extra (chromadb): pip install 'aimu[memory]'") from exc

from aimu.memory._chroma import close_client, open_client
from aimu.memory.base import MemoryStore, synchronized


class _EmbeddingClientFunction(chromadb.EmbeddingFunction):
    """Adapt an AIMU embedding client to ChromaDB's ``EmbeddingFunction`` protocol.

    ChromaDB calls this with a list of documents and expects one vector per document;
    it delegates to the client's ``embed()`` (which returns ``list[list[float]]`` for a
    list input), marking stored facts ``input_type="document"`` and searches ``"query"``. Lets a caller pick the embedding model instead of ChromaDB's built-in
    default.
    """

    def __init__(self, client: Any):
        self._client = client

    def __call__(self, input: Any) -> Any:  # noqa: A002 - ChromaDB requires the param named `input`
        return self._client.embed(list(input), input_type="document")

    def embed_query(self, input: Any) -> Any:  # noqa: A002 - ChromaDB requires the param named `input`
        # ChromaDB calls this, not __call__, for query_texts, which is what lets an asymmetric
        # model embed a search differently from the facts it searches.
        return self._client.embed(list(input), input_type="query")

    @staticmethod
    def name() -> str:
        return "aimu_embedding_client"

    def get_config(self) -> Any:
        # The wrapped live client isn't serialisable. Returning the NotImplemented sentinel
        # is ChromaDB's signal to skip embedding-function config persistence (avoids a
        # per-call deprecation warning). Reopen a persistent store with the same
        # embedding_client= (documented on SemanticMemoryStore).
        return NotImplemented


def _release(client: Any, private_collection: Optional[str]) -> None:
    if private_collection is not None:
        client.delete_collection(private_collection)
    close_client(client)


class SemanticMemoryStore(MemoryStore):
    """
    Persistent store for factual memories backed by ChromaDB.

    Memories are natural-language strings in subject-predicate-object form,
    e.g. "Paul works at Google" or "Sarah is the sister of Emma". ChromaDB
    embeds each fact so that topic-based retrieval ("work", "family life")
    finds semantically relevant facts without exact-string matching.

    Thread-safe: every public method is serialized on a re-entrant per-instance
    lock, so one store can be shared across concurrent threads or turns (e.g. an
    async agent dispatching sync memory tools via ``asyncio.to_thread``).

    Holds a Chroma client open until :meth:`close`, or until the store is
    garbage-collected. Close a store you are done with rather than waiting for
    collection: Chroma runs one system (with its own threads) per path, and
    stops it only when the last client on it is released.

    Args:
        collection_name: ChromaDB collection name (default: "memories").
        persist_path: Directory path for persistent storage. If None, the facts
            are kept in memory, private to this instance, and lost on close.
        embedding_client: Optional AIMU embedding client (e.g. from
            ``aimu.embedding_client("openai:text-embedding-3-small")``) to embed facts.
            When ``None`` (default), ChromaDB's built-in default embedding model is used,
            preserving the original behaviour exactly. A custom embedding model is not
            persisted in the collection config, so reopen a persistent store with the same
            ``embedding_client=``.

    Examples:
        >>> store = SemanticMemoryStore()
        >>> store.store("Paul works at Google")
        >>> store.store("Paul is married to Sarah")
        >>> store.store("Sarah is the sister of Emma")
        >>> store.search("work")        # ["Paul works at Google"]
        >>> store.search("family life") # marriage / sibling facts

        >>> client = aimu.embedding_client("openai:text-embedding-3-small")
        >>> store = SemanticMemoryStore(embedding_client=client)
    """

    def __init__(
        self,
        collection_name: str = "memories",
        persist_path: Optional[str] = None,
        embedding_client: Optional[Any] = None,
    ):
        path = persist_path or None
        # Every in-memory client in a process shares one Chroma system, so under the caller's name alone every
        # in-memory store would read and write the same collection. A private name keeps each one its own.
        private_collection = None if path else f"{collection_name}-{uuid.uuid4().hex}"
        self._client = open_client(chromadb, path)

        collection_kwargs: dict[str, Any] = {
            "name": private_collection or collection_name,
            "metadata": {"hnsw:space": "cosine"},
        }
        if embedding_client is not None:
            collection_kwargs["embedding_function"] = _EmbeddingClientFunction(embedding_client)

        try:
            self._collection: Any = self._client.get_or_create_collection(**collection_kwargs)
        except BaseException:
            close_client(self._client)
            raise
        # Releases the client when the store is garbage-collected, so a store dropped without close() does not
        # keep its Chroma system running for the rest of the process. close() runs it early.
        self._closer = weakref.finalize(self, _release, self._client, private_collection)
        # Serializes the public methods so the store is safe when shared across concurrent turns
        # (which dispatch sync tools from worker threads). Re-entrant for uniformity with DocumentStore.
        self._lock = threading.RLock()

    @synchronized
    def close(self) -> None:
        """Release this store's share of its Chroma system. Calling it again does nothing.

        The store is not usable afterwards: its methods raise ``RuntimeError``. A persistent store's facts
        stay on disk for a new store at the same path; an in-memory store's collection is deleted with it.
        """
        self._collection = None
        self._closer()

    def _open_collection(self) -> Any:
        if self._collection is None:
            raise RuntimeError(
                "This SemanticMemoryStore is closed. Construct a new one to use the facts at its persist_path; "
                "an in-memory store's facts were deleted when it closed."
            )
        return self._collection

    # ------------------------------------------------------------------
    # MemoryStore abstract interface
    # ------------------------------------------------------------------

    @synchronized
    def store(self, content: str) -> None:
        """
        Store a fact string in the memory store.

        The fact should be a natural-language sentence in subject-predicate-object
        form, e.g. "Paul works at Google" or "Sarah is the sister of Emma".

        Args:
            content: The fact string to store.
        """
        self._open_collection().add(
            ids=[str(uuid.uuid4())],
            documents=[content],
        )

    @synchronized
    def search(self, query: str, n_results: int = 10, max_distance: float | None = None) -> list[str]:
        """
        Retrieve facts semantically related to a query.

        Uses ChromaDB's vector similarity search so broad topics like "work"
        or "family life" match relevant facts without exact-string matching.

        Note: ``max_distance`` is specific to this store and is **not** part of the
        :class:`~aimu.memory.base.MemoryStore` interface; code typed against the base
        ``MemoryStore`` (or a ``DocumentStore``, which has no distance notion) cannot pass
        it. Type the variable as ``SemanticMemoryStore`` to use it.

        Args:
            query:        Natural-language query (e.g. "work", "family").
            n_results:    Maximum number of facts to return.
            max_distance: Optional cosine-distance cutoff (0 = identical,
                          2 = maximally dissimilar). Facts with a distance
                          above this threshold are excluded. Typical useful
                          range: 0.3 (tight) – 0.6 (loose). Defaults to
                          None (no cutoff).

        Returns:
            List of fact strings ordered by relevance.
        """
        collection = self._open_collection()
        count = collection.count()
        if count == 0:
            return []

        results = collection.query(
            query_texts=[query],
            n_results=min(n_results, count),
        )
        documents = results["documents"][0]
        if max_distance is not None:
            distances = results["distances"][0]
            documents = [doc for doc, dist in zip(documents, distances) if dist <= max_distance]
        return documents

    @synchronized
    def delete(self, identifier: str) -> bool:
        """
        Remove all stored facts that exactly match the given string.

        Args:
            identifier: The exact fact string to remove.

        Returns:
            Whether any fact matched.
        """
        matching_ids = self._ids_of(identifier)
        if matching_ids:
            self._open_collection().delete(ids=matching_ids)
        return bool(matching_ids)

    @synchronized
    def update(self, identifier: str, content: str) -> bool:
        """
        Replace a stored fact, and its embedding, with new text.

        One copy of *content* remains afterwards, however many copies of either text were stored.

        Args:
            identifier: The exact fact string to replace.
            content: The fact string to store in its place.

        Returns:
            Whether *identifier* matched. When it did not, nothing changes and *content* is not stored.
        """
        matching_ids = self._ids_of(identifier)
        if not matching_ids:
            return False
        if content == identifier:
            return True
        collection = self._open_collection()
        if self._ids_of(content):
            collection.delete(ids=matching_ids)
            return True
        # Rewritten in place, so a failure to embed the new text leaves the old fact stored.
        collection.update(ids=matching_ids[:1], documents=[content])
        if matching_ids[1:]:
            collection.delete(ids=matching_ids[1:])
        return True

    def _ids_of(self, content: str) -> list[str]:
        results = self._open_collection().get(where_document={"$contains": content})
        return [doc_id for doc_id, document in zip(results["ids"], results["documents"]) if document == content]

    @synchronized
    def list_all(self) -> list[str]:
        """Return all stored fact strings."""
        result = self._open_collection().get()
        return result["documents"] or []
