"""Persistence: SQLite for text and metadata, float32 blobs for vectors.

Why not a vector database? At assignment scale -- a few thousand pages, tens of
thousands of chunks -- a numpy dot product over an in-memory matrix is faster
than a network round trip to a hosted index, and it deploys anywhere with no
service to provision. The interface is narrow enough to swap later.

The store refuses to mix embeddings from different providers or dimensions in
one index, which is the failure mode that otherwise produces silently garbage
retrieval after someone changes ``EMBED_PROVIDER``.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import numpy as np

from .chunking import Chunk

__all__ = ["ChunkStore", "StoreError", "DocumentRecord", "utc_now"]

_SCHEMA = """
PRAGMA journal_mode = WAL;

CREATE TABLE IF NOT EXISTS documents (
    doc_id      TEXT PRIMARY KEY,
    title       TEXT NOT NULL DEFAULT '',
    source_url  TEXT NOT NULL DEFAULT '',
    source_path TEXT NOT NULL DEFAULT '',
    n_chars     INTEGER NOT NULL DEFAULT 0,
    sha256      TEXT NOT NULL DEFAULT '',
    ingested_at TEXT NOT NULL DEFAULT '',
    metadata    TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id   TEXT PRIMARY KEY,
    doc_id     TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    ordinal    INTEGER NOT NULL,
    text       TEXT NOT NULL,
    char_start INTEGER NOT NULL,
    char_end   INTEGER NOT NULL,
    n_words    INTEGER NOT NULL,
    embedding  BLOB NOT NULL,
    dim        INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id, ordinal);

CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


class StoreError(RuntimeError):
    """Raised on schema, dimension or provider mismatches."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class DocumentRecord:
    """A source page, before chunking."""

    __slots__ = ("doc_id", "title", "source_url", "source_path", "text", "metadata")

    def __init__(
        self,
        doc_id: str,
        title: str = "",
        source_url: str = "",
        source_path: str = "",
        text: str = "",
        metadata: dict | None = None,
    ) -> None:
        self.doc_id = doc_id
        self.title = title
        self.source_url = source_url
        self.source_path = source_path
        self.text = text
        self.metadata = dict(metadata or {})

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"DocumentRecord({self.doc_id!r}, title={self.title!r}, {len(self.text)} chars)"


class ChunkStore:
    """Document, chunk and vector storage backed by one SQLite file.

    Usable as a context manager::

        with ChunkStore(path) as store:
            store.bind_embedder(embedder)
            ...
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if str(self.path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.executescript(_SCHEMA)
        self._conn.commit()
        self._matrix_cache: tuple[list[str], np.ndarray] | None = None

    # -- lifecycle ---------------------------------------------------------

    def __enter__(self) -> "ChunkStore":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        self._conn.close()

    # -- meta --------------------------------------------------------------

    def set_meta(self, key: str, value) -> None:
        self._conn.execute(
            "INSERT INTO meta(key, value) VALUES(?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, json.dumps(value)),
        )
        self._conn.commit()

    def get_meta(self, key: str, default=None):
        row = self._conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return default if row is None else json.loads(row["value"])

    def bind_embedder(self, embedder) -> None:
        """Record which embedder owns this index, or refuse a mismatch.

        Mixing providers would leave two incompatible geometries in one matrix,
        so this is a hard error with a fix in the message rather than a warning.
        """
        existing = self.get_meta("embedding")
        incoming = {"provider": embedder.name, "model": embedder.model, "dim": int(embedder.dim)}
        if existing is None:
            self.set_meta("embedding", incoming)
            return
        if existing != incoming and self.count_chunks() > 0:
            raise StoreError(
                f"index was built with {existing} but the current embedder is {incoming}; "
                "run `python -m app.cli reset` and ingest again"
            )
        self.set_meta("embedding", incoming)

    @property
    def embedding_info(self) -> dict | None:
        return self.get_meta("embedding")

    # -- writes ------------------------------------------------------------

    def add_document(
        self, record: DocumentRecord, chunks: Sequence[Chunk], embeddings: np.ndarray
    ) -> int:
        """Insert or replace one document and all of its chunks.

        Re-ingesting a document ID deletes its old chunks first, so running
        ingest twice never duplicates text.

        Returns:
            The number of chunks written.
        """
        if len(chunks) != len(embeddings):
            raise StoreError(
                f"{len(chunks)} chunks but {len(embeddings)} embeddings for {record.doc_id}"
            )
        matrix = np.asarray(embeddings, dtype=np.float32)
        if len(chunks):
            if matrix.ndim != 2:
                raise StoreError("embeddings must be a 2-D array")
            expected = self.embedding_info
            if expected and matrix.shape[1] != expected["dim"]:
                raise StoreError(
                    f"embedding dim {matrix.shape[1]} does not match index dim {expected['dim']}"
                )

        cur = self._conn.cursor()
        cur.execute("DELETE FROM chunks WHERE doc_id = ?", (record.doc_id,))
        cur.execute(
            "INSERT INTO documents(doc_id, title, source_url, source_path, n_chars, sha256,"
            " ingested_at, metadata) VALUES(?,?,?,?,?,?,?,?) "
            "ON CONFLICT(doc_id) DO UPDATE SET title=excluded.title,"
            " source_url=excluded.source_url, source_path=excluded.source_path,"
            " n_chars=excluded.n_chars, sha256=excluded.sha256,"
            " ingested_at=excluded.ingested_at, metadata=excluded.metadata",
            (
                record.doc_id,
                record.title,
                record.source_url,
                record.source_path,
                len(record.text),
                record.sha256,
                utc_now(),
                json.dumps(record.metadata),
            ),
        )
        cur.executemany(
            "INSERT INTO chunks(chunk_id, doc_id, ordinal, text, char_start, char_end,"
            " n_words, embedding, dim) VALUES(?,?,?,?,?,?,?,?,?)",
            [
                (
                    chunk.chunk_id,
                    chunk.doc_id,
                    chunk.ordinal,
                    chunk.text,
                    chunk.char_start,
                    chunk.char_end,
                    chunk.n_words,
                    matrix[i].tobytes(),
                    int(matrix.shape[1]),
                )
                for i, chunk in enumerate(chunks)
            ],
        )
        self._conn.commit()
        self._matrix_cache = None
        return len(chunks)

    def delete_document(self, doc_id: str) -> None:
        self._conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
        self._conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
        self._conn.commit()
        self._matrix_cache = None

    def clear(self) -> None:
        """Empty the index but keep the file and schema."""
        self._conn.executescript(
            "DELETE FROM chunks; DELETE FROM documents; DELETE FROM meta;"
        )
        self._conn.commit()
        self._matrix_cache = None

    # -- reads -------------------------------------------------------------

    def count_documents(self) -> int:
        return int(self._conn.execute("SELECT COUNT(*) AS n FROM documents").fetchone()["n"])

    def count_chunks(self) -> int:
        return int(self._conn.execute("SELECT COUNT(*) AS n FROM chunks").fetchone()["n"])

    def has_document(self, doc_id: str) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM documents WHERE doc_id = ?", (doc_id,)
        ).fetchone()
        return row is not None

    def text_contains(self, needle: str) -> bool:
        """Does any chunk contain ``needle``, case-insensitively?

        A cheap existence probe that stops at the first hit, for callers that
        only need a yes or no and must not walk the whole index to get it.
        Not a substitute for retrieval or the subject check: it says a string
        occurs somewhere, nothing about whether a document is *about* it.
        """
        needle = (needle or "").strip()
        if not needle:
            return False
        pattern = "%" + needle.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
        row = self._conn.execute(
            "SELECT 1 FROM chunks WHERE text LIKE ? ESCAPE '\\' LIMIT 1", (pattern,)
        ).fetchone()
        return row is not None

    def document_sha(self, doc_id: str) -> str | None:
        row = self._conn.execute(
            "SELECT sha256 FROM documents WHERE doc_id = ?", (doc_id,)
        ).fetchone()
        return None if row is None else row["sha256"]

    def iter_chunks(self) -> Iterator[dict]:
        """Every chunk with its document title and URL, in a stable order."""
        sql = (
            "SELECT c.chunk_id, c.doc_id, c.ordinal, c.text, c.char_start, c.char_end,"
            " c.n_words, d.title, d.source_url FROM chunks c"
            " JOIN documents d ON d.doc_id = c.doc_id"
            " ORDER BY c.doc_id, c.ordinal"
        )
        for row in self._conn.execute(sql):
            yield dict(row)

    def get_chunks(self, chunk_ids: Iterable[str]) -> dict[str, dict]:
        ids = list(dict.fromkeys(chunk_ids))
        if not ids:
            return {}
        placeholders = ",".join("?" * len(ids))
        sql = (
            "SELECT c.chunk_id, c.doc_id, c.ordinal, c.text, c.char_start, c.char_end,"
            " c.n_words, d.title, d.source_url FROM chunks c"
            " JOIN documents d ON d.doc_id = c.doc_id"
            f" WHERE c.chunk_id IN ({placeholders})"
        )
        return {row["chunk_id"]: dict(row) for row in self._conn.execute(sql, ids)}

    def matrix(self) -> tuple[list[str], np.ndarray]:
        """``(chunk_ids, embeddings)`` for the whole index, cached in memory.

        The cache is dropped on any write, so callers never see a stale matrix.
        """
        if self._matrix_cache is not None:
            return self._matrix_cache
        ids: list[str] = []
        vectors: list[np.ndarray] = []
        dim = 0
        for row in self._conn.execute(
            "SELECT chunk_id, embedding, dim FROM chunks ORDER BY doc_id, ordinal"
        ):
            ids.append(row["chunk_id"])
            dim = int(row["dim"])
            vectors.append(np.frombuffer(row["embedding"], dtype=np.float32))
        if not ids:
            info = self.embedding_info
            width = int(info["dim"]) if info else 0
            matrix = np.zeros((0, width), dtype=np.float32)
        else:
            matrix = np.vstack(vectors).astype(np.float32)
            if matrix.shape[1] != dim:  # pragma: no cover - corrupt file guard
                raise StoreError("stored vector width disagrees with recorded dim")
        self._matrix_cache = (ids, matrix)
        return self._matrix_cache

    def documents(self) -> list[dict]:
        rows = self._conn.execute(
            "SELECT doc_id, title, source_url, source_path, n_chars, sha256, ingested_at"
            " FROM documents ORDER BY title, doc_id"
        )
        return [dict(r) for r in rows]

    def stats(self) -> dict:
        row = self._conn.execute(
            "SELECT COUNT(*) AS chunks, COALESCE(SUM(n_words), 0) AS words FROM chunks"
        ).fetchone()
        return {
            "documents": self.count_documents(),
            "chunks": int(row["chunks"]),
            "words": int(row["words"]),
            "embedding": self.embedding_info,
            "index_path": str(self.path),
        }

    # -- convenience -------------------------------------------------------

    @staticmethod
    def chunk_to_dict(chunk: Chunk) -> dict:
        return asdict(chunk)
