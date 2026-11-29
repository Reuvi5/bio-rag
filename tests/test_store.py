"""Tests for the SQLite + numpy store."""

from __future__ import annotations

import numpy as np
import pytest

from app.chunking import chunk_document
from app.embeddings import HashEmbedder
from app.store import ChunkStore, DocumentRecord, StoreError


def make_doc(doc_id="d1", title="Doc one", text="alpha beta gamma delta epsilon zeta"):
    return DocumentRecord(doc_id=doc_id, title=title, source_url="u", text=text)


def add(store, embedder, record, target_words=3):
    _, chunks = chunk_document(
        record.text, doc_id=record.doc_id, title=record.title,
        source_url=record.source_url, mode="window",
        target_words=target_words, overlap_words=0,
    )
    vectors = embedder.embed_documents([c.text for c in chunks])
    return store.add_document(record, chunks, vectors), chunks


class TestSchemaAndLifecycle:
    def test_opening_creates_the_file_and_tables(self, settings):
        with ChunkStore(settings.index_path) as store:
            assert store.count_documents() == 0
            assert store.count_chunks() == 0
        assert settings.index_path.is_file()

    def test_creates_missing_parent_directories(self, tmp_path):
        path = tmp_path / "deep" / "nested" / "index.sqlite3"
        with ChunkStore(path):
            pass
        assert path.is_file()

    def test_in_memory_store_works(self):
        with ChunkStore(":memory:") as store:
            assert store.count_chunks() == 0

    def test_reopening_sees_previously_written_data(self, settings, embedder):
        with ChunkStore(settings.index_path) as store:
            store.bind_embedder(embedder)
            add(store, embedder, make_doc())
        with ChunkStore(settings.index_path) as store:
            assert store.count_documents() == 1
            assert store.count_chunks() >= 2


class TestWrites:
    def test_add_document_returns_chunk_count(self, empty_store, embedder):
        empty_store.bind_embedder(embedder)
        written, chunks = add(empty_store, embedder, make_doc())
        assert written == len(chunks)
        assert empty_store.count_chunks() == written

    def test_reingesting_replaces_rather_than_duplicates(self, empty_store, embedder):
        empty_store.bind_embedder(embedder)
        add(empty_store, embedder, make_doc())
        first = empty_store.count_chunks()
        add(empty_store, embedder, make_doc())
        assert empty_store.count_chunks() == first
        assert empty_store.count_documents() == 1

    def test_mismatched_chunk_and_embedding_counts_are_rejected(self, empty_store, embedder):
        empty_store.bind_embedder(embedder)
        record = make_doc()
        _, chunks = chunk_document(
            record.text, doc_id=record.doc_id, mode="window",
            target_words=3, overlap_words=0,
        )
        with pytest.raises(StoreError, match="embeddings for"):
            empty_store.add_document(record, chunks, np.zeros((1, embedder.dim), dtype=np.float32))

    def test_wrong_dimension_is_rejected(self, empty_store, embedder):
        empty_store.bind_embedder(embedder)
        record = make_doc()
        _, chunks = chunk_document(
            record.text, doc_id=record.doc_id, mode="window",
            target_words=100, overlap_words=0,
        )
        bad = np.zeros((len(chunks), embedder.dim + 7), dtype=np.float32)
        with pytest.raises(StoreError, match="does not match index dim"):
            empty_store.add_document(record, chunks, bad)

    def test_delete_document_removes_its_chunks(self, empty_store, embedder):
        empty_store.bind_embedder(embedder)
        add(empty_store, embedder, make_doc("keep", text="one two three four"))
        add(empty_store, embedder, make_doc("drop", text="five six seven eight"))
        empty_store.delete_document("drop")
        assert empty_store.count_documents() == 1
        assert all(not c["chunk_id"].startswith("drop") for c in empty_store.iter_chunks())

    def test_clear_empties_everything_including_meta(self, empty_store, embedder):
        empty_store.bind_embedder(embedder)
        add(empty_store, embedder, make_doc())
        empty_store.clear()
        assert empty_store.count_chunks() == 0
        assert empty_store.count_documents() == 0
        assert empty_store.embedding_info is None

    def test_document_with_no_chunks_is_accepted(self, empty_store, embedder):
        empty_store.bind_embedder(embedder)
        written = empty_store.add_document(
            make_doc(text=""), [], np.zeros((0, embedder.dim), dtype=np.float32)
        )
        assert written == 0
        assert empty_store.count_documents() == 1


class TestEmbedderBinding:
    def test_binding_records_provider_model_and_dim(self, empty_store, embedder):
        empty_store.bind_embedder(embedder)
        assert empty_store.embedding_info == {
            "provider": "hash", "model": "hash-bow-v1", "dim": embedder.dim
        }

    def test_switching_provider_on_a_populated_index_is_refused(self, empty_store, embedder):
        empty_store.bind_embedder(embedder)
        add(empty_store, embedder, make_doc())
        with pytest.raises(StoreError, match="reset"):
            empty_store.bind_embedder(HashEmbedder(dim=embedder.dim + 8))

    def test_switching_provider_on_an_empty_index_is_allowed(self, empty_store, embedder):
        empty_store.bind_embedder(embedder)
        empty_store.bind_embedder(HashEmbedder(dim=64))
        assert empty_store.embedding_info["dim"] == 64

    def test_rebinding_the_same_embedder_is_a_no_op(self, empty_store, embedder):
        empty_store.bind_embedder(embedder)
        add(empty_store, embedder, make_doc())
        empty_store.bind_embedder(embedder)
        assert empty_store.count_chunks() > 0


class TestReads:
    def test_matrix_round_trips_the_vectors(self, empty_store, embedder):
        empty_store.bind_embedder(embedder)
        _, chunks = add(empty_store, embedder, make_doc())
        expected = embedder.embed_documents([c.text for c in chunks])
        ids, matrix = empty_store.matrix()
        assert ids == [c.chunk_id for c in chunks]
        assert matrix.shape == expected.shape
        assert np.allclose(matrix, expected, atol=1e-6)

    def test_matrix_on_empty_index_has_zero_rows(self, empty_store, embedder):
        empty_store.bind_embedder(embedder)
        ids, matrix = empty_store.matrix()
        assert ids == []
        assert matrix.shape == (0, embedder.dim)

    def test_matrix_cache_is_invalidated_by_a_write(self, empty_store, embedder):
        empty_store.bind_embedder(embedder)
        add(empty_store, embedder, make_doc("a", text="one two three"))
        before = len(empty_store.matrix()[0])
        add(empty_store, embedder, make_doc("b", text="four five six"))
        assert len(empty_store.matrix()[0]) > before

    def test_matrix_cache_is_invalidated_by_delete_and_clear(self, empty_store, embedder):
        empty_store.bind_embedder(embedder)
        add(empty_store, embedder, make_doc("a", text="one two three"))
        empty_store.matrix()
        empty_store.delete_document("a")
        assert empty_store.matrix()[0] == []
        add(empty_store, embedder, make_doc("b", text="x y z"))
        empty_store.matrix()
        empty_store.clear()
        assert empty_store.matrix()[0] == []

    def test_get_chunks_returns_text_and_document_fields(self, empty_store, embedder):
        empty_store.bind_embedder(embedder)
        _, chunks = add(empty_store, embedder, make_doc())
        found = empty_store.get_chunks([chunks[0].chunk_id])
        row = found[chunks[0].chunk_id]
        assert row["text"] == chunks[0].text
        assert row["title"] == "Doc one"
        assert row["source_url"] == "u"

    def test_get_chunks_ignores_unknown_ids(self, empty_store, embedder):
        empty_store.bind_embedder(embedder)
        add(empty_store, embedder, make_doc())
        assert empty_store.get_chunks(["nope::0000"]) == {}

    def test_get_chunks_with_no_ids_returns_empty(self, empty_store):
        assert empty_store.get_chunks([]) == {}

    def test_iter_chunks_is_ordered_by_document_then_ordinal(self, empty_store, embedder):
        empty_store.bind_embedder(embedder)
        add(empty_store, embedder, make_doc("bbb", text="one two three four"))
        add(empty_store, embedder, make_doc("aaa", text="five six seven eight"))
        rows = list(empty_store.iter_chunks())
        assert [r["chunk_id"] for r in rows] == sorted(r["chunk_id"] for r in rows)

    def test_has_document_and_document_sha(self, empty_store, embedder):
        empty_store.bind_embedder(embedder)
        record = make_doc()
        add(empty_store, embedder, record)
        assert empty_store.has_document(record.doc_id)
        assert empty_store.document_sha(record.doc_id) == record.sha256
        assert empty_store.document_sha("missing") is None

    def test_stats_reports_documents_chunks_and_words(self, empty_store, embedder):
        empty_store.bind_embedder(embedder)
        add(empty_store, embedder, make_doc())
        stats = empty_store.stats()
        assert stats["documents"] == 1
        assert stats["chunks"] > 0
        assert stats["words"] > 0
        assert stats["embedding"]["provider"] == "hash"

    def test_documents_lists_metadata(self, empty_store, embedder):
        empty_store.bind_embedder(embedder)
        add(empty_store, embedder, make_doc())
        docs = empty_store.documents()
        assert docs[0]["title"] == "Doc one"
        assert docs[0]["ingested_at"]


class TestMeta:
    def test_set_and_get_round_trip_json_values(self, empty_store):
        empty_store.set_meta("baseline", {"mean": 0.1, "std": 0.02, "n": 10})
        assert empty_store.get_meta("baseline")["mean"] == 0.1

    def test_get_meta_default(self, empty_store):
        assert empty_store.get_meta("absent", "fallback") == "fallback"

    def test_set_meta_overwrites(self, empty_store):
        empty_store.set_meta("k", 1)
        empty_store.set_meta("k", 2)
        assert empty_store.get_meta("k") == 2


class TestDocumentRecord:
    def test_sha_changes_with_content(self):
        assert make_doc(text="a").sha256 != make_doc(text="b").sha256

    def test_sha_is_stable(self):
        assert make_doc(text="same").sha256 == make_doc(text="same").sha256

    def test_metadata_defaults_to_empty_dict(self):
        assert make_doc().metadata == {}


class TestTextContains:
    """A cheap existence probe, used to decide whether to prefill the UI."""

    def _fresh(self, tmp_path):
        from app.store import ChunkStore

        return ChunkStore(tmp_path / "probe.sqlite3")

    def _add(self, handle, embedder, text, doc_id="d1"):
        from app.chunking import chunk_document
        from app.store import DocumentRecord

        _, chunks = chunk_document(text, doc_id=doc_id)
        handle.add_document(
            DocumentRecord(doc_id=doc_id, title="t", text=text, source_url=""),
            chunks,
            embedder.embed_documents([c.text for c in chunks]),
        )

    def test_false_on_an_empty_index(self, tmp_path):
        with self._fresh(tmp_path) as handle:
            assert handle.text_contains("Marlowe") is False

    def test_finds_a_string_and_ignores_case(self, tmp_path, embedder):
        with self._fresh(tmp_path) as handle:
            self._add(handle, embedder,
                      "Rafael Nunez surveyed the mountain roads until 1980.")
            assert handle.text_contains("Nunez") is True
            assert handle.text_contains("nunez") is True
            assert handle.text_contains("Marlowe") is False

    def test_empty_needle_is_false(self, tmp_path, embedder):
        with self._fresh(tmp_path) as handle:
            self._add(handle, embedder,
                      "Rafael Nunez surveyed the mountain roads until 1980.")
            assert handle.text_contains("") is False
            assert handle.text_contains("   ") is False

    def test_wildcards_are_literal_not_patterns(self, tmp_path, embedder):
        """A bare '%' must not match every row."""
        with self._fresh(tmp_path) as handle:
            self._add(handle, embedder,
                      "Rafael Nunez surveyed the mountain roads until 1980.")
            assert handle.text_contains("%") is False
            assert handle.text_contains("_") is False
            assert handle.text_contains("Nunez%") is False
