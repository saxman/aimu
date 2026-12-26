"""Which embedding model a persistent SemanticMemoryStore was built with, and changing it.

Vectors from two models cannot be compared, and when the widths happen to match nothing fails: the store
returns the wrong facts. These tests pin that a store refuses that, and that ``reembed=True`` is the way across.
"""

import hashlib
import re
import types

import pytest

from aimu.memory import SemanticMemoryStore

FACTS = ["Paul works at Google", "Sarah plays the violin", "Emma owns a red bicycle", "Tom bakes bread daily"]


class FakeEmbedder:
    """Bag-of-words vectors, laid out differently per model id."""

    def __init__(self, model_id, width=384, dimensions=None):
        self.spec = types.SimpleNamespace(id=model_id)
        self.dimensions = dimensions
        self.width = width
        self.embedded = []
        self.fail_on = None

    def embed(self, texts, input_type=None):
        if self.fail_on in texts:
            raise ConnectionError("the embedding server went away")
        self.embedded.extend(texts)
        return [self._vector(text) for text in texts]

    def _vector(self, text):
        vector = [0.01] * self.width
        for word in text.lower().split():
            vector[int(hashlib.md5((self.spec.id + word).encode()).hexdigest(), 16) % self.width] += 1
        return vector


def build(path, embedder, facts=FACTS):
    store = SemanticMemoryStore(persist_path=str(path), embedding_client=embedder)
    for fact in facts:
        store.store(fact)
    store.close()


def reopen(path, embedder, **kwargs):
    return SemanticMemoryStore(persist_path=str(path), embedding_client=embedder, **kwargs)


def forget_model(path, embedder=None):
    """Make the store look like one written before the model was recorded."""
    store = reopen(path, embedder)
    store._collection.modify(metadata={"written_by": "an older version"})
    store.close()


def collection_names(store):
    return [collection.name for collection in store._client.list_collections()]


def test_the_same_model_reopens_without_embedding_anything(tmp_path):
    build(tmp_path, FakeEmbedder("a"))
    embedder = FakeEmbedder("a")
    store = reopen(tmp_path, embedder)
    assert embedder.embedded == []
    assert store.search("violin", 1) == ["Sarah plays the violin"]


@pytest.mark.parametrize(
    "other", [FakeEmbedder("b"), FakeEmbedder("b", width=64), None], ids=["same-width", "width", "default"]
)
def test_another_model_is_refused_and_named(tmp_path, other):
    build(tmp_path, FakeEmbedder("a"))
    wanted = "b" if other else "all-MiniLM-L6-v2"
    with pytest.raises(ValueError, match=rf"'a'.*{re.escape(wanted)}.*reembed=True"):
        reopen(tmp_path, other)
    if other:
        assert other.embedded == []
    # Refusing changed nothing.
    assert reopen(tmp_path, FakeEmbedder("a")).search("violin", 1) == ["Sarah plays the violin"]


def test_another_width_of_the_same_model_is_refused(tmp_path):
    build(tmp_path, FakeEmbedder("a", width=64, dimensions=64))
    with pytest.raises(ValueError, match="64 dimensions.*32 dimensions"):
        reopen(tmp_path, FakeEmbedder("a", width=32, dimensions=32))


def test_a_store_built_with_the_default_model_refuses_a_custom_one(tmp_path):
    build(tmp_path, None)
    embedder = FakeEmbedder("a")
    with pytest.raises(ValueError, match="all-MiniLM-L6-v2.*'a'.*reembed=True"):
        reopen(tmp_path, embedder)
    assert embedder.embedded == []


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (FakeEmbedder("a"), FakeEmbedder("b")),
        (FakeEmbedder("a"), FakeEmbedder("b", width=64)),
        (None, FakeEmbedder("b", width=64)),
        (FakeEmbedder("a", width=64), None),
    ],
    ids=["same-width", "width", "from-default", "to-default"],
)
def test_reembed_moves_every_fact_to_the_new_model(tmp_path, first, second):
    build(tmp_path, first)
    store = reopen(tmp_path, second, reembed=True)
    assert sorted(store.list_all()) == sorted(FACTS)
    assert store.search("violin", 1) == ["Sarah plays the violin"]
    store.store("Zed likes tea")
    assert collection_names(store) == ["memories"]
    store.close()

    # The new model is the recorded one, and distances are still cosine.
    store = reopen(tmp_path, second)
    assert store.search("violin", 1) == ["Sarah plays the violin"]
    assert store._collection.configuration["hnsw"]["space"] == "cosine"


def test_reembed_left_on_does_nothing_once_the_model_matches(tmp_path):
    build(tmp_path, FakeEmbedder("a"))
    embedder = FakeEmbedder("a")
    reopen(tmp_path, embedder, reembed=True)
    assert embedder.embedded == []


def test_a_failed_reembed_leaves_the_store_as_it_was(tmp_path):
    build(tmp_path, FakeEmbedder("a"))
    failing = FakeEmbedder("b")
    failing.fail_on = FACTS[-1]
    with pytest.raises(ConnectionError):
        reopen(tmp_path, failing, reembed=True)
    store = reopen(tmp_path, FakeEmbedder("a"))
    assert store.search("violin", 1) == ["Sarah plays the violin"]
    assert collection_names(store) == ["memories"]


def test_a_reembed_interrupted_while_copying_can_be_run_again(tmp_path):
    build(tmp_path, FakeEmbedder("a"))
    store = reopen(tmp_path, FakeEmbedder("a"))
    store._client.create_collection("memories-reembedding").add(ids=["1"], documents=["half"], embeddings=[[1.0, 2.0]])
    store.close()
    store = reopen(tmp_path, FakeEmbedder("b"), reembed=True)
    assert sorted(store.list_all()) == sorted(FACTS)
    assert collection_names(store) == ["memories"]


def test_a_reembed_interrupted_between_delete_and_rename_is_finished_on_open(tmp_path):
    build(tmp_path, FakeEmbedder("a"))
    store = reopen(tmp_path, FakeEmbedder("a"))
    store._collection.modify(name="memories-reembedding")
    store.close()
    store = reopen(tmp_path, FakeEmbedder("a"))
    assert sorted(store.list_all()) == sorted(FACTS)
    assert collection_names(store) == ["memories"]


def test_more_facts_than_one_batch_are_all_reembedded(tmp_path, monkeypatch):
    monkeypatch.setattr("aimu.memory.semantic_store._REEMBED_BATCH_SIZE", 3)
    build(tmp_path, FakeEmbedder("a"), facts=[f"fact number {n}" for n in range(10)])
    store = reopen(tmp_path, FakeEmbedder("b"), reembed=True)
    assert store.list_all() == [f"fact number {n}" for n in range(10)]


@pytest.mark.parametrize("first", [FakeEmbedder("a"), None], ids=["custom", "default"])
def test_an_empty_store_takes_any_model(tmp_path, first):
    build(tmp_path, first, facts=[])
    store = reopen(tmp_path, FakeEmbedder("b", width=64))
    store.store(FACTS[1])
    store.close()
    with pytest.raises(ValueError, match="'b'"):
        reopen(tmp_path, FakeEmbedder("c"))


def test_an_unrecorded_store_is_checked_with_one_fact_then_recorded(tmp_path):
    build(tmp_path, FakeEmbedder("a"))
    forget_model(tmp_path, FakeEmbedder("a"))
    embedder = FakeEmbedder("a")
    store = reopen(tmp_path, embedder)
    assert len(embedder.embedded) == 1
    assert store._collection.metadata["written_by"] == "an older version"
    store.close()

    embedder = FakeEmbedder("a")
    reopen(tmp_path, embedder)
    assert embedder.embedded == []


@pytest.mark.parametrize(
    "other", [FakeEmbedder("b"), FakeEmbedder("b", width=64), None], ids=["same-width", "width", "default"]
)
def test_an_unrecorded_store_refuses_a_model_that_did_not_build_it(tmp_path, other):
    build(tmp_path, FakeEmbedder("a"))
    forget_model(tmp_path, FakeEmbedder("a"))
    with pytest.raises(ValueError, match="another embedding model.*reembed=True"):
        reopen(tmp_path, other)


def test_reembed_rebuilds_an_unrecorded_store_even_when_its_first_fact_matches(tmp_path):
    # A store opened with two models before the model was recorded holds vectors from both.
    build(tmp_path, FakeEmbedder("a"), facts=FACTS[:1])
    store = reopen(tmp_path, FakeEmbedder("a"))
    store._collection.add(ids=["mixed"], documents=[FACTS[1]], embeddings=FakeEmbedder("b").embed([FACTS[1]]))
    store.close()
    forget_model(tmp_path, FakeEmbedder("a"))
    store = reopen(tmp_path, FakeEmbedder("a"), reembed=True)
    assert store.search("violin", 1) == [FACTS[1]]


def test_an_unrecorded_default_store_is_recognized_without_embedding(tmp_path):
    build(tmp_path, None)
    forget_model(tmp_path)
    embedder = FakeEmbedder("a")
    with pytest.raises(ValueError, match="all-MiniLM-L6-v2"):
        reopen(tmp_path, embedder)
    assert embedder.embedded == []
    assert len(reopen(tmp_path, None)) == len(FACTS)


def test_an_in_memory_store_needs_no_record():
    store = SemanticMemoryStore(embedding_client=FakeEmbedder("a"), reembed=True)
    store.store(FACTS[0])
    assert store.search("Google") == [FACTS[0]]


def test_a_width_added_to_the_model_catalogue_later_is_not_another_model(tmp_path):
    build(tmp_path, FakeEmbedder("a", width=64))
    store = reopen(tmp_path, FakeEmbedder("a", width=64, dimensions=64))
    assert store.search("violin", 1) == ["Sarah plays the violin"]
    assert "64 dimensions" in store._collection.metadata["aimu:embedding_model"]
