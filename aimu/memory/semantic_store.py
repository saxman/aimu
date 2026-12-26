"""
aimu.memory.store: Semantic fact storage using subject-predicate-object triples.

Facts like "Paul works at Google" are stored in ChromaDB and can be retrieved
by semantic topic (e.g. "work", "family life") or by exact subject.
"""

from __future__ import annotations

import logging
import math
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

from aimu.memory._chroma import close_client, embedding_identity, open_client
from aimu.memory.base import MemoryStore, synchronized

logger = logging.getLogger(__name__)

# The collection metadata key naming the model a persistent store's vectors came from.
_MODEL_KEY = "aimu:embedding_model"
# The model behind Chroma's built-in embedding function, which is what embedding_client=None uses.
_DEFAULT_MODEL = "all-MiniLM-L6-v2 (Chroma's default)"
_REEMBED_BATCH_SIZE = 32
# One model embeds one text to nearly the same vector each time. Hosted models and different hardware vary in
# the last digits; another model lands nowhere near.
_SAME_MODEL_SIMILARITY = 0.99


def _cosine_similarity(first: Any, second: Any) -> float:
    if len(first) != len(second):
        return 0.0
    norms = math.sqrt(sum(float(x) ** 2 for x in first)) * math.sqrt(sum(float(x) ** 2 for x in second))
    return sum(float(x) * float(y) for x, y in zip(first, second)) / norms if norms else 0.0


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
        # per-call deprecation warning). SemanticMemoryStore records the model itself.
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
            preserving the original behaviour exactly. A persistent store records which model
            embedded its facts, since vectors from two models cannot be compared, and opening
            it with another raises ``ValueError``.
        reembed: Allow a persistent store to change models: embed every stored fact again with
            this one, then replace the old vectors. Off by default, because it sends every fact
            to the model, which may be a hosted one. Nothing is replaced until every fact has
            embedded, and it does nothing when the recorded model already matches. A store
            written before the model was recorded is always embedded again. Close every other
            store on the same path first.

    Raises:
        ValueError: The store at *persist_path* holds facts embedded by another model, and
            *reembed* is False.

    A store written by an earlier version has no model recorded. The first time it is opened, one
    stored fact is embedded and compared with its saved vector to tell whether the model is the same.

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
        reembed: bool = False,
    ):
        path = persist_path or None
        # Every in-memory client in a process shares one Chroma system, so under the caller's name alone every
        # in-memory store would read and write the same collection. A private name keeps each one its own.
        private_collection = None if path else f"{collection_name}-{uuid.uuid4().hex}"
        self._client = open_client(chromadb, path)

        self._embedding_function = _EmbeddingClientFunction(embedding_client) if embedding_client is not None else None
        try:
            if private_collection:
                self._collection: Any = self._create_collection(private_collection)
            else:
                model = _DEFAULT_MODEL if embedding_client is None else embedding_identity(embedding_client)
                self._collection = self._open_persistent(collection_name, model, reembed)
        except BaseException:
            close_client(self._client)
            raise
        # Releases the client when the store is garbage-collected, so a store dropped without close() does not
        # keep its Chroma system running for the rest of the process. close() runs it early.
        self._closer = weakref.finalize(self, _release, self._client, private_collection)
        # Serializes the public methods so the store is safe when shared across concurrent turns
        # (which dispatch sync tools from worker threads). Re-entrant for uniformity with DocumentStore.
        self._lock = threading.RLock()

    # ------------------------------------------------------------------
    # Opening a collection with the model its vectors came from
    # ------------------------------------------------------------------

    def _function_argument(self) -> dict[str, Any]:
        # Omitted when there is no client, since an explicit None would switch Chroma's default model off.
        return {} if self._embedding_function is None else {"embedding_function": self._embedding_function}

    def _create_collection(self, name: str, model: str | None = None) -> Any:
        metadata = {"hnsw:space": "cosine"}
        if model is not None:
            metadata[_MODEL_KEY] = model
        return self._client.get_or_create_collection(name, metadata=metadata, **self._function_argument())

    def _open_persistent(self, name: str, model: str, reembed: bool) -> Any:
        replacement = f"{name}-reembedding"
        names = {collection.name for collection in self._client.list_collections()}
        if name not in names:
            if replacement not in names:
                return self._create_collection(name, model)
            # A re-embedding stopped after deleting the old collection, which it does only once the new one is whole.
            self._client.get_collection(replacement, embedding_function=None).modify(name=name)

        # Opened without an embedding function first: Chroma refuses a custom one on a store its default model built.
        collection = self._client.get_collection(name, embedding_function=None)
        recorded = (collection.metadata or {}).get(_MODEL_KEY)
        if recorded is None and self._built_by_chroma_default(collection):
            recorded = _DEFAULT_MODEL
            self._record_model(collection, recorded)

        if recorded != model:
            if collection.count() == 0:
                self._client.delete_collection(name)
                return self._create_collection(name, model)
            if reembed:
                self._reembed(collection, replacement, model)
            elif self._may_be_same_model(recorded, model) and self._embedded_by_this_model(collection):
                self._record_model(collection, model)
            else:
                built_with = f"the embedding model {recorded!r}" if recorded else "another embedding model"
                raise ValueError(
                    f"The facts in this SemanticMemoryStore were embedded with {built_with}, and it was opened "
                    f"with {model!r}. Vectors from two models cannot be compared, so searches would return the "
                    "wrong facts. Open it with the model that built it, or pass reembed=True to embed every "
                    "stored fact again with the new one."
                )
        return self._client.get_collection(name, **self._function_argument())

    @staticmethod
    def _may_be_same_model(recorded: str | None, model: str) -> bool:
        # Unrecorded, or one model id with two widths: AIMU's catalogue may have learned the width since.
        return recorded is None or recorded.split(" (")[0] == model.split(" (")[0]

    @staticmethod
    def _built_by_chroma_default(collection: Any) -> bool:
        function = collection.configuration_json.get("embedding_function") or {}
        return function.get("name") == "default"

    @staticmethod
    def _record_model(collection: Any, model: str) -> None:
        # modify() replaces the metadata whole, and refuses hnsw:space, which the configuration also holds.
        kept = {key: value for key, value in (collection.metadata or {}).items() if key != "hnsw:space"}
        collection.modify(metadata={**kept, _MODEL_KEY: model})

    def _embed_facts(self, facts: list[str]) -> list[Any]:
        embed = self._embedding_function or chromadb.utils.embedding_functions.DefaultEmbeddingFunction()
        return list(embed(facts))

    def _embedded_by_this_model(self, collection: Any) -> bool:
        sample = collection.get(limit=1, include=["documents", "embeddings"])
        [vector] = self._embed_facts(sample["documents"])
        return _cosine_similarity(vector, sample["embeddings"][0]) >= _SAME_MODEL_SIMILARITY

    def _reembed(self, collection: Any, replacement: str, model: str) -> None:
        """Replace *collection* with a copy embedded by this store's model, under the same name."""
        name = collection.name
        stored = collection.get(include=["documents", "metadatas"])
        ids, facts, metadatas = stored["ids"], stored["documents"], stored["metadatas"]
        logger.info("Embedding %d stored facts again with %s.", len(ids), model)
        batches = [slice(start, start + _REEMBED_BATCH_SIZE) for start in range(0, len(ids), _REEMBED_BATCH_SIZE)]
        vectors = [self._embed_facts(facts[batch]) for batch in batches]

        if replacement in {existing.name for existing in self._client.list_collections()}:
            self._client.delete_collection(replacement)  # left by a re-embedding that stopped while copying
        copy = self._create_collection(replacement, model)
        for batch, embeddings in zip(batches, vectors):
            copy.add(ids=ids[batch], documents=facts[batch], metadatas=metadatas[batch], embeddings=embeddings)
        # In this order a stop between the two leaves the whole copy, which the next open renames.
        self._client.delete_collection(name)
        copy.modify(name=name)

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
