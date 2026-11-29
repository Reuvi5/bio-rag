"""Audit generated text against the chunks it was allowed to use.

This module is the assignment's "review your logs" step, automated. For every
sentence it answers three questions:

1. Does it cite anything at all? A sentence with no citation is the signature
   of training-data leakage -- the model knew something and said it.
2. Does it cite a chunk that was actually retrieved? An invented or
   hallucinated ID is worse than no citation, because it looks sourced.
3. Does the cited chunk actually contain the sentence's content words? A valid
   citation attached to a claim the chunk does not make is the subtlest and
   most common failure, and the one a human skim always misses.

Nothing here asks a model to grade the output. It is string and set
arithmetic, so the result is deterministic and a marker can re-derive it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Mapping, Sequence

from .prompts import NOT_IN_SOURCES
from .textutil import content_stems, split_sentences

__all__ = [
    "CITATION_RE",
    "extract_citations",
    "strip_citations",
    "is_refusal",
    "support_score",
    "SentenceAudit",
    "AuditReport",
    "audit_text",
    "DEFAULT_SUPPORT_THRESHOLD",
    "STATUS_ORDER",
]

# A chunk ID looks like "franklin-autobiography-1a2b3c4d::0007".
CITATION_RE = re.compile(r"\[([A-Za-z0-9][A-Za-z0-9_.\-]*::\d{3,6})\]")

DEFAULT_SUPPORT_THRESHOLD = 0.35

STATUS_ORDER = (
    "uncited",
    "unknown_citation",
    "weak_support",
    "cited",
    "refusal",
    "heading",
)

_FLAGGED_STATUSES = frozenset({"uncited", "unknown_citation", "weak_support"})


def extract_citations(text: str) -> list[str]:
    """Chunk IDs cited in ``text``, in order, de-duplicated."""
    return list(dict.fromkeys(CITATION_RE.findall(text or "")))


def strip_citations(text: str) -> str:
    """``text`` with citation markers removed and whitespace tidied."""
    return re.sub(r"\s+", " ", CITATION_RE.sub("", text or "")).strip()


def is_refusal(text: str) -> bool:
    """True if the text is the fixed refusal string (tolerating case/punctuation)."""
    cleaned = (text or "").strip().strip(".").strip().lower()
    return cleaned == NOT_IN_SOURCES


def support_score(sentence: str, sources: Sequence[str]) -> float:
    """Fraction of the sentence's content words that appear in its sources.

    1.0 means every meaningful word in the sentence occurs somewhere in the
    chunks it cites; 0.0 means none do. This is a containment measure, not a
    truth measure -- a high score says the sentence is built from the source's
    vocabulary, which is the strongest automatic signal available that it was
    read rather than recalled.
    """
    tokens = content_stems(strip_citations(sentence))
    if not tokens:
        return 1.0
    haystack = set()
    for source in sources:
        haystack.update(content_stems(source))
    if not haystack:
        return 0.0
    hits = sum(1 for token in tokens if token in haystack)
    return hits / len(tokens)


@dataclass
class SentenceAudit:
    """The verdict on one sentence."""

    index: int
    text: str
    citations: list[str] = field(default_factory=list)
    unknown_citations: list[str] = field(default_factory=list)
    status: str = "cited"
    support: float = 1.0
    note: str = ""

    @property
    def flagged(self) -> bool:
        return self.status in _FLAGGED_STATUSES

    def to_log(self) -> dict:
        return {
            "index": self.index,
            "status": self.status,
            "support": round(self.support, 4),
            "citations": self.citations,
            "unknown_citations": self.unknown_citations,
            "flagged": self.flagged,
            "note": self.note,
            "text": self.text,
        }


@dataclass
class AuditReport:
    """Sentence-level audit of one generated answer or story."""

    sentences: list[SentenceAudit] = field(default_factory=list)
    allowed_chunk_ids: list[str] = field(default_factory=list)
    support_threshold: float = DEFAULT_SUPPORT_THRESHOLD
    label: str = ""

    # -- aggregates --------------------------------------------------------

    @property
    def counts(self) -> dict[str, int]:
        out = {status: 0 for status in STATUS_ORDER}
        for sentence in self.sentences:
            out[sentence.status] = out.get(sentence.status, 0) + 1
        return out

    @property
    def flagged(self) -> list[SentenceAudit]:
        return [s for s in self.sentences if s.flagged]

    @property
    def n_claims(self) -> int:
        """Sentences that assert something, i.e. excluding headings and refusals."""
        return sum(1 for s in self.sentences if s.status not in {"heading", "refusal"})

    @property
    def traceable(self) -> int:
        counts = self.counts
        return counts["cited"] + counts["weak_support"]

    @property
    def trace_rate(self) -> float:
        """Share of asserting sentences that cite a chunk that was retrieved."""
        return 1.0 if self.n_claims == 0 else self.traceable / self.n_claims

    @property
    def cited_chunk_ids(self) -> list[str]:
        seen: list[str] = []
        for sentence in self.sentences:
            for cid in sentence.citations:
                if cid not in seen:
                    seen.append(cid)
        return seen

    @property
    def unused_chunk_ids(self) -> list[str]:
        """Retrieved but never cited -- useful for tuning ``top_k``."""
        cited = set(self.cited_chunk_ids)
        return [cid for cid in self.allowed_chunk_ids if cid not in cited]

    @property
    def clean(self) -> bool:
        """True when nothing was flagged: every claim traces to a retrieved chunk."""
        return not self.flagged

    def to_log(self) -> dict:
        return {
            "label": self.label,
            "counts": self.counts,
            "n_sentences": len(self.sentences),
            "n_claims": self.n_claims,
            "trace_rate": round(self.trace_rate, 4),
            "support_threshold": self.support_threshold,
            "clean": self.clean,
            "flagged_indexes": [s.index for s in self.flagged],
            "cited_chunk_ids": self.cited_chunk_ids,
            "unused_chunk_ids": self.unused_chunk_ids,
            "sentences": [s.to_log() for s in self.sentences],
        }

    def to_markdown(self) -> str:
        """Human-readable review, written to ``audit.md`` in the run log."""
        counts = self.counts
        lines = [
            f"### {self.label or 'audit'}",
            "",
            f"- sentences: {len(self.sentences)} ({self.n_claims} asserting a fact)",
            f"- traceable to a retrieved chunk: {self.traceable}/{self.n_claims} "
            f"({self.trace_rate * 100:.1f}%)",
            f"- uncited (possible training-data leak): {counts['uncited']}",
            f"- citing an ID that was never retrieved: {counts['unknown_citation']}",
            f"- cited but weak word overlap (< {self.support_threshold:.2f}): "
            f"{counts['weak_support']}",
            f"- refusals: {counts['refusal']}",
            "",
        ]
        if self.flagged:
            lines.append("#### Flagged sentences")
            lines.append("")
            for sentence in self.flagged:
                lines.append(
                    f"- **{sentence.status}** (support {sentence.support:.2f}) "
                    f"`#{sentence.index}`: {sentence.text}"
                )
                if sentence.note:
                    lines.append(f"  - {sentence.note}")
            lines.append("")
        else:
            lines.append("No flagged sentences: every claim cites a retrieved chunk.")
            lines.append("")
        return "\n".join(lines)


def audit_text(
    text: str,
    *,
    allowed_chunk_ids: Sequence[str],
    chunk_texts: Mapping[str, str] | None = None,
    support_threshold: float = DEFAULT_SUPPORT_THRESHOLD,
    label: str = "",
) -> AuditReport:
    """Audit generated text sentence by sentence.

    Args:
        text: the model's output.
        allowed_chunk_ids: the IDs that were actually retrieved for this call.
        chunk_texts: ``{chunk_id: text}`` for support scoring. Omit it to skip
            support scoring entirely (every valid citation then counts as
            supported).
        support_threshold: below this containment score a cited sentence is
            flagged ``weak_support``.
        label: name used in the markdown heading, e.g. ``"q07"`` or ``"story"``.
    """
    allowed = set(allowed_chunk_ids)
    report = AuditReport(
        allowed_chunk_ids=list(allowed_chunk_ids),
        support_threshold=support_threshold,
        label=label,
    )
    for index, sentence in enumerate(split_sentences(text), start=1):
        entry = SentenceAudit(index=index, text=sentence)
        if sentence.startswith("#") or sentence.startswith("---"):
            entry.status = "heading"
            report.sentences.append(entry)
            continue
        if is_refusal(sentence):
            entry.status = "refusal"
            entry.note = "reported that the sources do not cover this"
            report.sentences.append(entry)
            continue

        citations = extract_citations(sentence)
        entry.citations = citations
        entry.unknown_citations = [c for c in citations if c not in allowed]

        if not citations:
            entry.status = "uncited"
            entry.support = 0.0
            entry.note = (
                "no citation: cannot be traced to a chunk, so it may come from the "
                "model's training data"
            )
        elif entry.unknown_citations:
            entry.status = "unknown_citation"
            entry.support = 0.0
            entry.note = (
                "cites "
                + ", ".join(entry.unknown_citations)
                + ", which was not retrieved for this query"
            )
        else:
            if chunk_texts is None:
                entry.support = 1.0
                entry.status = "cited"
            else:
                sources = [chunk_texts.get(c, "") for c in citations]
                entry.support = support_score(sentence, sources)
                if entry.support < support_threshold:
                    entry.status = "weak_support"
                    entry.note = (
                        f"only {entry.support * 100:.0f}% of the content words appear in "
                        "the cited chunk; check for drift or an added detail"
                    )
                else:
                    entry.status = "cited"
        report.sentences.append(entry)
    return report
