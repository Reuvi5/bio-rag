"""Cut documents into overlapping chunks with stable, traceable IDs.

Two properties matter for the assignment and are enforced by the tests:

1. **Stable IDs.** The same document ingested twice produces the same chunk
   IDs, so a log written last week still points at the right text today.
2. **Exact offsets.** ``normalize_text(raw)[chunk.char_start:chunk.char_end]``
   is byte-for-byte the chunk text. That is what makes "every sentence traces
   to a chunk" checkable rather than aspirational -- you can always walk back
   from a chunk ID to the exact span of the source document.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

from .textutil import normalize_text, slugify

__all__ = [
    "Chunk",
    "chunk_document",
    "document_id",
    "DEFAULT_TARGET_WORDS",
    "DEFAULT_OVERLAP_WORDS",
    "PARAGRAPH_MIN_WORDS",
    "PARAGRAPH_MAX_WORDS",
    "DEFAULT_MODE",
]

DEFAULT_TARGET_WORDS = 220
DEFAULT_OVERLAP_WORDS = 40
DEFAULT_MIN_WORDS = 40

# Paragraph mode: one chunk per paragraph, which is how prose is already
# organised. A paragraph below PARAGRAPH_MIN_WORDS is merged into its
# neighbour -- otherwise a heading or a one-line caption becomes a chunk of
# its own and competes for retrieval against real prose. The floor is kept low
# deliberately: it exists to absorb headings, not to reshape real paragraphs,
# and a genuine 20-word paragraph should survive as its own chunk. A paragraph
# above PARAGRAPH_MAX_WORDS is split at sentence boundaries, so one enormous
# paragraph cannot swallow a whole top-k.
PARAGRAPH_MIN_WORDS = 15
PARAGRAPH_MAX_WORDS = 400
DEFAULT_MODE = "paragraph"

_WORD_SPAN = re.compile(r"\S+")

# Words that end in a full stop without ending a sentence, so a chunk is not
# cut after them.
_ABBREVIATIONS = frozenset(
    """
    mr mrs ms dr prof rev hon st sr jr capt col gen lt sgt gov pres esq
    vs etc al ca cf ibid viz approx no vol pp ed eds fig inc ltd co
    jan feb mar apr jun jul aug sep sept oct nov dec
    """.split()
)


@dataclass(frozen=True)
class Chunk:
    """One retrievable passage of one document."""

    chunk_id: str
    doc_id: str
    ordinal: int
    text: str
    char_start: int
    char_end: int
    n_words: int
    title: str = ""
    source_url: str = ""
    metadata: dict = field(default_factory=dict)

    def citation(self) -> str:
        """The bracketed form the model is told to cite, e.g. ``[franklin-bio::0003]``."""
        return f"[{self.chunk_id}]"


def document_id(*, title: str = "", path: str = "", text: str = "") -> str:
    """Build a readable, collision-resistant document ID.

    Shape: ``<slug-of-title-or-filename>-<8 hex chars of content hash>``.
    The content hash means two different pages that happen to share a title
    still get distinct IDs, and re-ingesting an unchanged page reuses its ID.
    """
    from pathlib import PurePath

    label = title or (PurePath(path).name if path else "") or "doc"
    base = slugify(label, max_length=40)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]
    return f"{base}-{digest}"


def _paragraph_break_after(norm: str, spans: list[tuple[int, int]]) -> set[int]:
    """Indices ``i`` such that a blank line sits between word ``i`` and ``i+1``."""
    breaks: set[int] = set()
    for i in range(len(spans) - 1):
        gap = norm[spans[i][1] : spans[i + 1][0]]
        if gap.count("\n") >= 2:
            breaks.add(i)
    return breaks


def _sentence_break_after(norm: str, spans: list[tuple[int, int]]) -> set[int]:
    """Indices ``i`` such that word ``i`` ends a sentence.

    Cutting a chunk here rather than at an arbitrary word matters more than it
    sounds: the chunk is the unit of citation, so a chunk that begins or ends
    mid-sentence produces a snippet that cannot be quoted or checked without
    its neighbour.
    """
    breaks: set[int] = set()
    for i, (start, end) in enumerate(spans):
        word = norm[start:end].rstrip("\"')]}")
        if not word.endswith((".", "!", "?")):
            continue
        bare = word.rstrip(".!?").lower()
        if len(bare) < 2 or bare in _ABBREVIATIONS:
            continue
        breaks.add(i)
    return breaks


def _paragraph_ranges(total: int, breaks: set[int]) -> list[tuple[int, int]]:
    """Word-index ranges, one per paragraph."""
    ranges: list[tuple[int, int]] = []
    start = 0
    for index in sorted(breaks):
        if index + 1 > start:
            ranges.append((start, index + 1))
            start = index + 1
    if start < total:
        ranges.append((start, total))
    return ranges


def _paragraph_cuts(
    total: int,
    paragraph_breaks: set[int],
    sentence_breaks: set[int],
    min_words: int,
    max_words: int,
) -> list[tuple[int, int]]:
    """One range per chunk in paragraph mode: merge the tiny, split the huge."""
    out: list[tuple[int, int]] = []
    pending: tuple[int, int] | None = None

    for start, end in _paragraph_ranges(total, paragraph_breaks):
        if pending is not None:
            start = pending[0]
            pending = None
        if end - start < min_words:
            if end < total:
                # Merge forward into the next paragraph.
                pending = (start, end)
                continue
            if out:
                # Nothing left to merge forward into, so merge backward rather
                # than leave a two-word chunk competing for retrieval.
                out[-1] = (out[-1][0], end)
                continue
        while end - start > max_words:
            limit = start + max_words
            candidates = [i + 1 for i in sentence_breaks if start < i + 1 <= limit]
            cut = max(candidates) if candidates else limit
            out.append((start, cut))
            start = cut
        if end > start:
            out.append((start, end))

    if pending is not None:
        # A short final paragraph with nothing to merge into: keep it rather
        # than silently dropping the end of the document.
        if out:
            out[-1] = (out[-1][0], pending[1])
        else:
            out.append(pending)
    return out


def chunk_document(
    raw_text: str,
    *,
    doc_id: str,
    title: str = "",
    source_url: str = "",
    mode: str = DEFAULT_MODE,
    target_words: int = DEFAULT_TARGET_WORDS,
    overlap_words: int = DEFAULT_OVERLAP_WORDS,
    min_words: int = DEFAULT_MIN_WORDS,
    paragraph_min_words: int = PARAGRAPH_MIN_WORDS,
    paragraph_max_words: int = PARAGRAPH_MAX_WORDS,
    metadata: dict | None = None,
) -> tuple[str, list[Chunk]]:
    """Chunk one document.

    Returns ``(normalized_text, chunks)``.

    Two modes:

    ``"paragraph"`` (the default) gives **one chunk per paragraph**, which is
    how the author already divided the text. A hundred pages of three
    paragraphs each gives three hundred chunks, and every chunk is a unit
    somebody wrote as a unit. Paragraphs shorter than
    ``paragraph_min_words`` merge into the next, and paragraphs longer than
    ``paragraph_max_words`` split at sentence boundaries.

    ``"window"`` slides a ``target_words`` window with ``overlap_words`` of
    overlap, preferring to cut on a paragraph boundary and failing that a
    sentence end. Overlap means a fact on a boundary survives whole in at
    least one chunk, at the cost of near-duplicate chunks competing in the
    same top-k.

    Raises:
        ValueError: on parameters that cannot produce chunks.
    """
    if mode not in {"paragraph", "window"}:
        raise ValueError(f"unknown chunk mode {mode!r}; expected 'paragraph' or 'window'")
    if target_words < 1:
        raise ValueError("target_words must be >= 1")
    if overlap_words < 0:
        raise ValueError("overlap_words must be >= 0")
    if overlap_words >= target_words:
        raise ValueError(
            f"overlap_words ({overlap_words}) must be smaller than "
            f"target_words ({target_words}) or chunking cannot advance"
        )
    if min_words < 1:
        raise ValueError("min_words must be >= 1")
    if paragraph_min_words < 1:
        raise ValueError("paragraph_min_words must be >= 1")
    if paragraph_max_words < paragraph_min_words:
        raise ValueError("paragraph_max_words must be >= paragraph_min_words")

    norm = normalize_text(raw_text)
    spans = [m.span() for m in _WORD_SPAN.finditer(norm)]
    if not spans:
        return norm, []

    paragraph_breaks = _paragraph_break_after(norm, spans)
    sentence_breaks = _sentence_break_after(norm, spans)
    total = len(spans)
    chunks: list[Chunk] = []
    ordinal = 0

    def emit(start: int, end: int) -> None:
        nonlocal ordinal
        char_start = spans[start][0]
        char_end = spans[end - 1][1]
        chunks.append(
            Chunk(
                chunk_id=f"{doc_id}::{ordinal:04d}",
                doc_id=doc_id,
                ordinal=ordinal,
                text=norm[char_start:char_end],
                char_start=char_start,
                char_end=char_end,
                n_words=end - start,
                title=title,
                source_url=source_url,
                metadata=dict(metadata or {}),
            )
        )
        ordinal += 1

    if mode == "paragraph":
        for start, end in _paragraph_cuts(
            total, paragraph_breaks, sentence_breaks, paragraph_min_words, paragraph_max_words
        ):
            emit(start, end)
        return norm, chunks

    start = 0
    while start < total:
        limit = min(start + target_words, total)
        end = limit
        if end < total:
            # Prefer the latest paragraph boundary that still leaves a
            # reasonably sized chunk; failing that, the latest sentence end.
            floor = start + min_words
            for candidate_set in (paragraph_breaks, sentence_breaks):
                candidates = [i + 1 for i in candidate_set if floor <= i + 1 <= limit]
                if candidates:
                    end = max(candidates)
                    break

        emit(start, end)

        if end >= total:
            break

        # Step forward, carrying overlap, but never stall. The requested
        # overlap usually lands mid-sentence, so snap back to the start of a
        # sentence at or before it: that keeps overlap at least as large as
        # asked for while leaving every chunk readable on its own.
        desired = max(start + 1, end - overlap_words)
        interior = [
            i + 1 for i in (sentence_breaks | paragraph_breaks) if start < i + 1 < end
        ]
        at_or_before = [i for i in interior if i <= desired]
        if at_or_before:
            # The latest sentence start that still gives the requested overlap.
            start = max(at_or_before)
        elif interior:
            # No sentence start that far back, so accept less overlap rather
            # than begin the next chunk half way through a sentence.
            start = min(interior)
        else:
            # One long sentence spanning the whole window: nothing to snap to.
            start = desired

    return norm, chunks
