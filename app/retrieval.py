"""Hybrid retrieval with an explicit, calibrated relevance gate.

Two scorers run over the index:

* **dense** -- cosine similarity between the query vector and every chunk
  vector (a single matrix-vector product, since all vectors are unit length).
* **lexical** -- Okapi BM25 over the chunk text, which is what actually finds
  proper nouns, dates and place names that a 512-dimension bag-of-words
  embedding smears together.

Rankings are combined with reciprocal rank fusion.

The gate is the part that earns marks on this assignment. "Nothing relevant
retrieved" has to be a real outcome, not a formality, and a fixed cosine
threshold cannot deliver it: unrelated texts sit near 0.05 apart under the
offline hash embedder but near 0.75 apart under a trained model, so any
hard-coded number is wrong for some provider. Instead the floor is calibrated
against the corpus itself. At ingest time we sample random chunk pairs and
record the mean and standard deviation of their similarity -- the "similarity
of two unrelated passages" distribution for this corpus and this embedder. A
chunk clears the dense gate only if it beats that baseline by ``dense_z``
standard deviations, or clears the lexical gate on BM25 alone.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np

from .textutil import content_tokens, stem, stems, tokenize

__all__ = ["BM25Index", "Retriever", "Retrieved", "RetrievalGate", "similarity_baseline", "RRF_K"]

RRF_K = 60.0  # standard reciprocal-rank-fusion damping constant
DEFAULT_DENSE_Z = 3.0


# --------------------------------------------------------------------------
# lexical
# --------------------------------------------------------------------------


class BM25Index:
    """Okapi BM25 over an in-memory postings list, plus term coverage.

    Built from the store's chunk text, indexed on stems so that "married"
    answers a question about who someone would "marry". Only chunks containing
    a query term are scored, so cost scales with query length rather than
    corpus size.
    """

    def __init__(
        self,
        chunk_ids: Sequence[str],
        texts: Sequence[str],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if len(chunk_ids) != len(texts):
            raise ValueError("chunk_ids and texts must be the same length")
        self.chunk_ids = list(chunk_ids)
        self.k1 = k1
        self.b = b
        self.n_docs = len(texts)
        self.doc_len = np.zeros(self.n_docs, dtype=np.float32)
        self.postings: dict[str, list[tuple[int, int]]] = {}

        for index, text in enumerate(texts):
            tokens = stems(text)
            self.doc_len[index] = len(tokens)
            counts: dict[str, int] = {}
            for token in tokens:
                counts[token] = counts.get(token, 0) + 1
            for token, count in counts.items():
                self.postings.setdefault(token, []).append((index, count))

        self.avg_len = float(self.doc_len.mean()) if self.n_docs else 0.0
        self.idf = {
            token: math.log(1.0 + (self.n_docs - len(plist) + 0.5) / (len(plist) + 0.5))
            for token, plist in self.postings.items()
        }

    def coverage(self, terms: Sequence[str]) -> np.ndarray:
        """Share of ``terms`` present in each chunk, aligned with :attr:`chunk_ids`.

        This is the gate's signal. Unlike a BM25 total, it cannot be run up by
        one rare word: a chunk has to match a real share of what the question
        is actually asking about.

        Every term counts the same. Weighting them by IDF was tried, to put a
        question's mass on the words carrying its subject matter rather than on
        "think" or "feel", and it was reverted: a term the corpus lacks has to
        weigh the most for that to gate anything, and on a small corpus most
        terms of a *legitimate* question are missing too, so coverage collapsed
        for real questions and the gate rejected them. Measured on 634 pages it
        also failed at the job it was added for, admitting "how did Franklin
        feel about the internet?" at 0.72 -- higher than 8 of the 20 real
        queries. No lexical rule separates those cleanly: the archaic "a
        quantum of satisfaction" is a true match for "quantum". Rejecting a
        question whose subject matter is absent is the dense gate's work, and
        failing that the model's instruction to answer "not in the sources".
        """
        out = np.zeros(self.n_docs, dtype=np.float32)
        wanted = list(dict.fromkeys(terms))
        if not wanted or not self.n_docs:
            return out
        for term in wanted:
            plist = self.postings.get(term)
            if not plist:
                continue
            out[[index for index, _ in plist]] += 1.0
        return out / float(len(wanted))

    def scores(self, query: str) -> np.ndarray:
        """BM25 score for every chunk, aligned with :attr:`chunk_ids`."""
        out = np.zeros(self.n_docs, dtype=np.float32)
        if not self.n_docs or self.avg_len == 0.0:
            return out
        for token in stems(query):
            plist = self.postings.get(token)
            if not plist:
                continue
            idf = self.idf[token]
            for index, freq in plist:
                norm = self.k1 * (
                    1.0 - self.b + self.b * self.doc_len[index] / self.avg_len
                )
                out[index] += idf * (freq * (self.k1 + 1.0)) / (freq + norm)
        return out


# --------------------------------------------------------------------------
# calibration
# --------------------------------------------------------------------------


def similarity_baseline(
    matrix: np.ndarray, *, sample_pairs: int = 4000, seed: int = 1234
) -> dict:
    """Describe how similar two *unrelated* chunks look in this index.

    Random pairs of chunks stand in for "irrelevant". Returned keys: ``mean``,
    ``std``, ``n``. An index with fewer than two chunks yields zeros, and the
    caller falls back to its configured absolute floor.
    """
    rows = int(matrix.shape[0]) if matrix.ndim == 2 else 0
    if rows < 2:
        return {"mean": 0.0, "std": 0.0, "n": 0}
    rng = np.random.default_rng(seed)
    n = min(sample_pairs, rows * (rows - 1) // 2)
    left = rng.integers(0, rows, size=n)
    right = rng.integers(0, rows, size=n)
    keep = left != right
    left, right = left[keep], right[keep]
    if left.size == 0:  # pragma: no cover - needs a 2-row index and bad luck
        return {"mean": 0.0, "std": 0.0, "n": 0}
    sims = np.einsum("ij,ij->i", matrix[left], matrix[right])
    return {"mean": float(sims.mean()), "std": float(sims.std()), "n": int(left.size)}


# --------------------------------------------------------------------------
# results
# --------------------------------------------------------------------------


@dataclass
class Retrieved:
    """One chunk offered to the model, with every score that selected it."""

    chunk_id: str
    doc_id: str
    ordinal: int
    text: str
    title: str = ""
    source_url: str = ""
    dense_score: float = 0.0
    lexical_score: float = 0.0
    coverage: float = 0.0
    fused_score: float = 0.0
    dense_rank: int = -1
    lexical_rank: int = -1
    rank: int = -1
    gate: str = ""  # which gate it cleared: dense, lexical, or both

    def to_log(self) -> dict:
        """Compact form written to the run log."""
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "ordinal": self.ordinal,
            "title": self.title,
            "source_url": self.source_url,
            "dense_score": round(self.dense_score, 6),
            "lexical_score": round(self.lexical_score, 6),
            "coverage": round(self.coverage, 6),
            "fused_score": round(self.fused_score, 6),
            "dense_rank": self.dense_rank,
            "lexical_rank": self.lexical_rank,
            "rank": self.rank,
            "gate": self.gate,
            "n_chars": len(self.text),
        }


@dataclass
class RetrievalGate:
    """The thresholds a chunk must clear to be shown to the model.

    A chunk is relevant if it clears *either* side:

    * ``dense``: cosine similarity above a floor calibrated from the corpus;
    * ``lexical``: it contains at least ``min_coverage`` of the question's
      content words, ignoring the subject's name.
    """

    min_dense: float = 0.18
    min_coverage: float = 0.4
    dense_z: float = DEFAULT_DENSE_Z
    baseline: dict = field(default_factory=lambda: {"mean": 0.0, "std": 0.0, "n": 0})

    @property
    def dense_floor(self) -> float:
        """The effective dense cutoff: the stricter of absolute and calibrated."""
        calibrated = 0.0
        if self.baseline.get("n", 0) > 0:
            calibrated = self.baseline["mean"] + self.dense_z * self.baseline["std"]
        return max(self.min_dense, calibrated)

    def describe(self) -> dict:
        return {
            "min_dense": self.min_dense,
            "min_coverage": self.min_coverage,
            "dense_z": self.dense_z,
            "baseline": self.baseline,
            "effective_dense_floor": round(self.dense_floor, 6),
        }


# --------------------------------------------------------------------------
# retriever
# --------------------------------------------------------------------------


class Retriever:
    """Searches a :class:`~app.store.ChunkStore` with an embedder.

    The BM25 index and the dense matrix are cached and rebuilt automatically
    when the store changes, so an ingest mid-session cannot leave a stale index
    behind.
    """

    def __init__(
        self,
        store,
        embedder,
        gate: RetrievalGate | None = None,
        *,
        subject: str = "",
        require_subject: bool = True,
        group_density_docs: int = 20,
        group_min_density: float = 0.5,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.gate = gate or RetrievalGate()
        # A source of this many documents or more must also clear
        # ``group_min_density`` surname mentions per 1000 words to count as
        # being about the subject. Bruce's volume runs about 8 per 1000; a book
        # that merely mentions him sits near 0.01, so the floor separates them
        # with room to spare either way.
        self.group_density_docs = group_density_docs
        self.group_min_density = group_min_density
        # Every one of the 20 queries contains the subject's name, and in a
        # corpus about that person almost every chunk does too. So name tokens
        # carry no information about whether a chunk answers the question, and
        # letting them count toward the gate is how an off-topic question
        # ("what did X think of quantum chromodynamics?") sneaks past it. They
        # are ignored when gating and still used when ranking.
        self.subject = subject
        self.require_subject = require_subject
        self.subject_tokens = frozenset(tokenize(subject))
        self._subject_docs: frozenset[str] | None = None
        if self.gate.baseline.get("n", 0) == 0:
            stored = store.get_meta("similarity_baseline")
            if stored:
                self.gate.baseline = stored
        self._bm25: BM25Index | None = None
        self._fingerprint: tuple | None = None

    # -- caching -----------------------------------------------------------

    def _ensure_indexes(self) -> tuple[list[str], np.ndarray, BM25Index]:
        ids, matrix = self.store.matrix()
        fingerprint = (len(ids), ids[0] if ids else "", ids[-1] if ids else "")
        if self._bm25 is None or self._fingerprint != fingerprint:
            rows = list(self.store.iter_chunks())
            by_id = {r["chunk_id"]: r["text"] for r in rows}
            self._bm25 = BM25Index(ids, [by_id.get(cid, "") for cid in ids])
            self._fingerprint = fingerprint
        return ids, matrix, self._bm25

    def invalidate(self) -> None:
        self._bm25 = None
        self._fingerprint = None
        self._subject_docs = None

    # -- subject check -----------------------------------------------------

    def _subject_groups(self) -> dict[str, list[str]]:
        """Document IDs grouped by the source they were ingested from.

        Pages paginated out of one book share a ``source_url``, so the book can
        be judged as a work rather than page by page. A document with no
        ``source_url`` is a group of its own: lumping those together would put
        unrelated uploads in one group, and a single group that passes carries
        all its members with it, which is the hole this check exists to close.
        """
        groups: dict[str, list[str]] = {}
        for doc in self.store.documents():
            doc_id = doc["doc_id"]
            key = (doc.get("source_url") or "").strip() or f"\0doc:{doc_id}"
            groups.setdefault(key, []).append(doc_id)
        return groups

    def subject_documents(self) -> frozenset[str]:
        """Document IDs belonging to a source that is about the subject.

        Without this, a corpus holding somebody else's pages answers questions
        about this subject from those pages, fluently and with perfect
        citations. A real run asked "who were Rabbi Yonason Sacks's siblings?"
        against an index of 311 Benjamin Franklin pages and answered "Read had
        three siblings: two brothers, John and James" -- correctly cited, and
        about Deborah Read. Every chunk traced to a real source; nothing had
        checked that the source was about the person in the question.

        Matching is per source, never per chunk. A paragraph reading "He then
        sailed for London" belongs to the subject's page without naming them,
        and the same holds a level up: 135 of the 634 pages paginated out of
        Bruce's Franklin biography never say "Franklin", because a biographer
        writing a chapter about his subject has no reason to repeat the name.
        Judged alone each of those pages is anonymous prose and would be
        dropped; judged with the volume it belongs to, each is plainly his.

        A long source must also mention the subject at some *rate*. A history
        of the Revolution that names Franklin twice in a hundred thousand words
        is a book about something else, and the density floor is what tells it
        apart from a book about him.
        """
        if self._subject_docs is not None:
            return self._subject_docs
        if not self.subject:
            self._subject_docs = frozenset()
            return self._subject_docs

        from .corpus import count_mentions, mention_density

        texts: dict[str, list[str]] = {}
        for row in self.store.iter_chunks():
            texts.setdefault(row["doc_id"], []).append(row["text"])

        keep: set[str] = set()
        for members in self._subject_groups().values():
            blob = "\n".join(part for doc_id in members for part in texts.get(doc_id, []))
            if not blob.strip():
                continue
            full, surname_count = count_mentions(blob, self.subject)
            if full < 1 and surname_count < 2:
                continue
            if len(members) >= self.group_density_docs and (
                mention_density(blob, self.subject) < self.group_min_density
            ):
                continue
            keep.update(members)
        self._subject_docs = frozenset(keep)
        return self._subject_docs

    def corpus_subject_report(self) -> dict:
        """How much of the index is about the subject, for logs and the UI."""
        total = len({row["doc_id"] for row in self.store.iter_chunks()})
        matching = len(self.subject_documents()) if self.subject else total
        return {
            "subject": self.subject,
            "documents": total,
            "documents_mentioning_subject": matching,
            "sources": len(self._subject_groups()),
            "enforced": bool(self.subject and self.require_subject),
        }

    # -- gating ------------------------------------------------------------

    def gate_terms(self, query: str) -> list[str]:
        """The question's topical terms: content words minus the subject's name."""
        return [
            stem(token)
            for token in content_tokens(query)
            if token not in self.subject_tokens
        ]

    def coverage_scores(self, query: str, bm25: BM25Index) -> tuple[np.ndarray, list[str]]:
        """Per-chunk coverage of the question's topical terms."""
        terms = self.gate_terms(query)
        if not terms:
            # A question made of nothing but the person's name and function
            # words has no topical signal, so the lexical gate must not fire.
            return np.zeros(bm25.n_docs, dtype=np.float32), terms
        return bm25.coverage(terms), terms

    # -- search ------------------------------------------------------------

    def search(
        self,
        query: str,
        *,
        top_k: int = 6,
        candidate_pool: int = 40,
        gate_mode: str = "coverage",
    ) -> list[Retrieved]:
        """Return up to ``top_k`` gated, fused results, best first.

        ``gate_mode`` selects the lexical rule:

        * ``"coverage"`` (default) -- the chunk must contain at least
          ``min_coverage`` of the question's content words. Right for a real
          question, where matching one word out of six means nothing.
        * ``"any"`` -- one matching term is enough. Used only for the keyword
          probes in :meth:`search_query`, which are deliberately a bag of
          synonyms rather than a sentence.

        An empty list is a meaningful answer: nothing in the corpus clears the
        relevance gate, so the caller must report "not in the sources" rather
        than asking the model to improvise.
        """
        if not query or not query.strip():
            return []
        ids, matrix, bm25 = self._ensure_indexes()
        if not ids:
            return []

        query_vector = np.asarray(self.embedder.embed_query(query), dtype=np.float32)
        if query_vector.shape[0] != matrix.shape[1]:
            raise ValueError(
                f"query vector is {query_vector.shape[0]}-d but the index is "
                f"{matrix.shape[1]}-d; re-ingest after changing embedder"
            )
        dense = matrix @ query_vector
        lexical = bm25.scores(query)
        coverage, terms = self.coverage_scores(query, bm25)
        # With no topical terms at all -- a question that is only the person's
        # name and function words -- the lexical gate stays shut whatever the
        # configured floor, because otherwise every chunk in a corpus about
        # that person would count as relevant to anything.
        lexical_enabled = bool(terms)
        coverage_floor = (
            self.gate.min_coverage if gate_mode == "coverage" else 1.0 / len(terms or [1])
        )

        pool = max(top_k, candidate_pool)
        dense_order = np.argsort(-dense)[:pool]
        lexical_order = np.argsort(-lexical)[:pool]
        dense_rank = {int(idx): r + 1 for r, idx in enumerate(dense_order)}
        lexical_rank = {int(idx): r + 1 for r, idx in enumerate(lexical_order)}

        floor = self.gate.dense_floor
        candidates: list[Retrieved] = []
        for idx in set(dense_rank) | set(lexical_rank):
            dense_score = float(dense[idx])
            lexical_score = float(lexical[idx])
            coverage_score = float(coverage[idx])
            dense_ok = dense_score >= floor
            lexical_ok = (
                lexical_enabled and coverage_score >= coverage_floor and lexical_score > 0.0
            )
            if not (dense_ok or lexical_ok):
                continue
            fused = 0.0
            if idx in dense_rank:
                fused += 1.0 / (RRF_K + dense_rank[idx])
            if idx in lexical_rank:
                fused += 1.0 / (RRF_K + lexical_rank[idx])
            candidates.append(
                Retrieved(
                    chunk_id=ids[idx],
                    doc_id="",
                    ordinal=-1,
                    text="",
                    dense_score=dense_score,
                    lexical_score=lexical_score,
                    coverage=coverage_score,
                    fused_score=fused,
                    dense_rank=dense_rank.get(idx, -1),
                    lexical_rank=lexical_rank.get(idx, -1),
                    gate="both" if dense_ok and lexical_ok else ("dense" if dense_ok else "lexical"),
                )
            )

        if not candidates:
            return []

        candidates.sort(key=lambda c: (-c.fused_score, -c.dense_score, c.chunk_id))

        # Keep only chunks from documents that are about the subject. The
        # scores above say a chunk matches the *question*; this says it belongs
        # to the right person.
        if self.subject and self.require_subject:
            allowed_docs = self.subject_documents()
            hydrated_all = self.store.get_chunks(c.chunk_id for c in candidates)
            candidates = [
                c
                for c in candidates
                if (hydrated_all.get(c.chunk_id) or {}).get("doc_id") in allowed_docs
            ]
            if not candidates:
                return []
        selected = candidates[:top_k]
        hydrated = self.store.get_chunks(c.chunk_id for c in selected)
        out: list[Retrieved] = []
        for position, candidate in enumerate(selected, start=1):
            row = hydrated.get(candidate.chunk_id)
            if row is None:  # pragma: no cover - index/store disagreement
                continue
            candidate.doc_id = row["doc_id"]
            candidate.ordinal = row["ordinal"]
            candidate.text = row["text"]
            candidate.title = row.get("title", "")
            candidate.source_url = row.get("source_url", "")
            candidate.rank = position
            out.append(candidate)
        return out

    def search_many(self, queries: Iterable[str], **kw) -> dict[str, list[Retrieved]]:
        return {q: self.search(q, **kw) for q in queries}

    def search_query(
        self,
        question: str,
        expansions: Sequence[str] = (),
        *,
        top_k: int = 6,
    ) -> list[Retrieved]:
        """Retrieve for one question, plus optional keyword probes.

        Several of the 20 questions ask about a concept the sources will never
        name. A corpus does not say "here is a funny anecdote"; it says someone
        drank salt water instead of tea. So each question carries a short list
        of generic synonym probes -- *generic*, so they work for any person --
        and their results are fused with the question's own.

        The question itself is gated strictly; probes are gated on a single
        term, and anything they drag in is marked ``gate="probe"`` in the log
        so a reviewer can see exactly why a chunk was offered to the model. The
        model's own instructions are the backstop: if the snippets do not
        answer the question it must still say so.
        """
        merged: dict[str, Retrieved] = {}

        def absorb(items: Sequence[Retrieved], weight: float, label: str) -> None:
            for item in items:
                existing = merged.get(item.chunk_id)
                if existing is None:
                    item.fused_score *= weight
                    if label:
                        item.gate = label
                    merged[item.chunk_id] = item
                else:
                    existing.fused_score += item.fused_score * weight
                    existing.coverage = max(existing.coverage, item.coverage)

        absorb(self.search(question, top_k=top_k * 2), 1.0, "")
        for expansion in expansions:
            absorb(
                self.search(expansion, top_k=top_k, gate_mode="any"),
                0.6,
                "probe",
            )

        ranked = sorted(
            merged.values(), key=lambda i: (-i.fused_score, -i.dense_score, i.chunk_id)
        )[:top_k]
        for position, item in enumerate(ranked, start=1):
            item.rank = position
        return ranked
