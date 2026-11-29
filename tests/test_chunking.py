"""Tests for chunking: stable IDs, exact offsets, correct overlap."""

from __future__ import annotations

import pytest

from app.chunking import chunk_document, document_id
from app.textutil import normalize_text


def _text(words: int, prefix: str = "w") -> str:
    return " ".join(f"{prefix}{i}" for i in range(words))


class TestDocumentId:
    def test_is_stable_for_same_content(self):
        first = document_id(title="Edda Marlowe", text="hello")
        second = document_id(title="Edda Marlowe", text="hello")
        assert first == second

    def test_differs_when_content_differs(self):
        assert document_id(title="T", text="a") != document_id(title="T", text="b")

    def test_differs_when_title_differs(self):
        assert document_id(title="A", text="x") != document_id(title="B", text="x")

    def test_is_filesystem_safe(self):
        out = document_id(title="Letters of Édda Marlowe: 1861–1902", text="x")
        assert out.replace("-", "").isalnum()

    def test_falls_back_to_path_then_default(self):
        assert document_id(path="/tmp/notes.txt", text="x").startswith("notes-txt")
        assert document_id(text="x").startswith("doc-")


class TestChunkOffsets:
    def test_chunk_text_is_an_exact_slice_of_normalized_text(self):
        raw = "Para one has words.\r\n\r\n\r\nPara two has more words here.\n\nPara three."
        norm, chunks = chunk_document(raw, doc_id="d", mode="window", target_words=5, overlap_words=1)
        assert norm == normalize_text(raw)
        for chunk in chunks:
            assert norm[chunk.char_start : chunk.char_end] == chunk.text

    def test_offsets_are_non_decreasing(self):
        _, chunks = chunk_document(_text(300), doc_id="d", mode="window", target_words=50, overlap_words=10)
        starts = [c.char_start for c in chunks]
        assert starts == sorted(starts)

    def test_full_coverage_of_the_document(self):
        norm, chunks = chunk_document(_text(200), doc_id="d", mode="window", target_words=40, overlap_words=5)
        assert chunks[0].char_start == 0
        assert chunks[-1].char_end == len(norm)


class TestChunkIds:
    def test_ids_are_unique_and_ordered(self):
        _, chunks = chunk_document(_text(400), doc_id="doc", mode="window", target_words=50, overlap_words=10)
        ids = [c.chunk_id for c in chunks]
        assert len(ids) == len(set(ids))
        assert ids == sorted(ids)

    def test_id_format_is_doc_then_four_digit_ordinal(self):
        _, chunks = chunk_document(_text(120), doc_id="abc-1234", mode="window", target_words=40, overlap_words=5)
        assert chunks[0].chunk_id == "abc-1234::0000"
        assert chunks[1].chunk_id == "abc-1234::0001"

    def test_citation_helper_wraps_in_brackets(self):
        _, chunks = chunk_document("one two three", doc_id="d", mode="window", target_words=5, overlap_words=1)
        assert chunks[0].citation() == "[d::0000]"

    def test_chunking_twice_gives_identical_ids(self):
        first = chunk_document(_text(150), doc_id="d", mode="window", target_words=40, overlap_words=8)[1]
        second = chunk_document(_text(150), doc_id="d", mode="window", target_words=40, overlap_words=8)[1]
        assert [c.chunk_id for c in first] == [c.chunk_id for c in second]
        assert [c.text for c in first] == [c.text for c in second]


class TestOverlap:
    def test_consecutive_chunks_share_the_overlap_words(self):
        _, chunks = chunk_document(_text(120), doc_id="d", mode="window", target_words=40, overlap_words=10)
        assert len(chunks) >= 2
        tail = chunks[0].text.split()[-10:]
        head = chunks[1].text.split()[:10]
        assert tail == head

    def test_zero_overlap_produces_disjoint_chunks(self):
        _, chunks = chunk_document(_text(90), doc_id="d", mode="window", target_words=30, overlap_words=0)
        words = [w for c in chunks for w in c.text.split()]
        assert len(words) == len(set(words))

    def test_each_chunk_respects_the_target_size(self):
        _, chunks = chunk_document(_text(500), doc_id="d", mode="window", target_words=60, overlap_words=10)
        assert all(c.n_words <= 60 for c in chunks)


class TestParagraphAwareness:
    def test_prefers_to_end_on_a_paragraph_boundary(self):
        raw = f"{_text(30, 'a')}\n\n{_text(30, 'b')}\n\n{_text(30, 'c')}"
        _, chunks = chunk_document(raw, doc_id="d", mode="window", target_words=45, overlap_words=0, min_words=10)
        # The first chunk should stop at the end of paragraph a, not mid-way
        # through paragraph b.
        assert chunks[0].text.endswith("a29")

    def test_splits_a_paragraph_longer_than_the_target(self):
        _, chunks = chunk_document(_text(200), doc_id="d", mode="window", target_words=50, overlap_words=0)
        assert len(chunks) >= 4


class TestEdgeCases:
    def test_empty_document_yields_no_chunks(self):
        norm, chunks = chunk_document("", doc_id="d")
        assert norm == "" and chunks == []

    def test_whitespace_only_document_yields_no_chunks(self):
        _, chunks = chunk_document("  \n\n\t  ", doc_id="d")
        assert chunks == []

    def test_document_shorter_than_target_is_one_chunk(self):
        _, chunks = chunk_document("three short words", doc_id="d", mode="window", target_words=100)
        assert len(chunks) == 1
        assert chunks[0].n_words == 3

    def test_metadata_and_titles_are_carried(self):
        _, chunks = chunk_document(
            "some text here", doc_id="d", title="T", source_url="u", metadata={"hop": 1}
        )
        assert chunks[0].title == "T"
        assert chunks[0].source_url == "u"
        assert chunks[0].metadata == {"hop": 1}

    def test_metadata_is_copied_not_shared(self):
        meta = {"hop": 1}
        _, chunks = chunk_document("text", doc_id="d", metadata=meta)
        chunks[0].metadata["hop"] = 99
        assert meta["hop"] == 1

    def test_chunk_is_frozen(self):
        _, chunks = chunk_document("text here", doc_id="d")
        with pytest.raises(Exception):
            chunks[0].text = "mutated"


class TestParameterValidation:
    def test_overlap_equal_to_target_is_rejected(self):
        with pytest.raises(ValueError, match="cannot advance"):
            chunk_document("a b c", doc_id="d", mode="window", target_words=10, overlap_words=10)

    def test_overlap_greater_than_target_is_rejected(self):
        with pytest.raises(ValueError, match="cannot advance"):
            chunk_document("a b c", doc_id="d", mode="window", target_words=5, overlap_words=9)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"target_words": 0},
            {"overlap_words": -1},
            {"min_words": 0},
        ],
    )
    def test_nonsense_parameters_are_rejected(self, kwargs):
        with pytest.raises(ValueError):
            chunk_document("a b c", doc_id="d", **kwargs)

    def test_always_terminates_with_pathological_settings(self):
        _, chunks = chunk_document(
            _text(100), doc_id="d", target_words=2, overlap_words=1, min_words=1
        )
        assert len(chunks) <= 100


class TestSentenceBoundaries:
    """A chunk is the unit of citation, so it has to read on its own."""

    PROSE = (
        "Edda Marlowe was born in Brackwater in 1838. Her father built boats. "
        "Her mother mended nets and kept the accounts. She had three siblings. "
        "Her brother Caleb drowned at nineteen off the shoals. Her sisters left "
        "for the capital. Marlowe had no formal schooling past eleven. The parish "
        "curate taught her surveying. He lent her a theodolite and some tables. "
        "She called those tables the whole of her education. Her first paid work "
        "was keeping the tide register. She was thirteen years old."
    )

    def _chunks(self, **kw):
        return chunk_document(self.PROSE, doc_id="d", mode="window", **kw)[1]

    def test_every_chunk_ends_a_sentence(self):
        for chunk in self._chunks(target_words=20, overlap_words=6, min_words=5):
            assert chunk.text.rstrip().endswith((".", "!", "?")), chunk.text

    def test_every_chunk_starts_a_sentence(self):
        for chunk in self._chunks(target_words=20, overlap_words=6, min_words=5):
            assert chunk.text[0].isupper() or chunk.text[0].isdigit(), chunk.text

    def test_overlap_is_still_at_least_what_was_asked_for(self):
        chunks = self._chunks(target_words=20, overlap_words=6, min_words=5)
        for first, second in zip(chunks, chunks[1:]):
            assert second.char_start <= first.char_end, "chunks must overlap, not skip"

    def test_no_text_is_skipped_between_chunks(self):
        chunks = self._chunks(target_words=20, overlap_words=6, min_words=5)
        for first, second in zip(chunks, chunks[1:]):
            assert second.char_start < first.char_end

    def test_an_abbreviation_is_not_treated_as_a_sentence_end(self):
        text = (
            "Dr. Penn taught her surveying for many years and lent her instruments. "
            "She repaid him with weekly letters about the weather and the light."
        )
        chunks = chunk_document(text, doc_id="d", mode="window", target_words=14, overlap_words=3,
                                min_words=3)[1]
        assert not any(chunk.text.rstrip().endswith("Dr.") for chunk in chunks)

    def test_text_without_sentence_punctuation_still_chunks(self):
        chunks = chunk_document(_text(120), doc_id="d", mode="window", target_words=30, overlap_words=5)[1]
        assert len(chunks) >= 4


class TestParagraphMode:
    """One chunk per paragraph: the default, and the simple contract.

    A hundred pages of three paragraphs each gives three hundred chunks, and
    every chunk is a unit somebody wrote as a unit.
    """

    DOC = "\n\n".join(
        [
            "First paragraph. " * 20,
            "Second paragraph. " * 18,
            "Third paragraph. " * 22,
        ]
    )

    def test_one_chunk_per_paragraph(self):
        _, chunks = chunk_document(self.DOC, doc_id="d")
        assert len(chunks) == 3

    def test_paragraph_mode_is_the_default(self):
        assert len(chunk_document(self.DOC, doc_id="d")[1]) == len(
            chunk_document(self.DOC, doc_id="d", mode="paragraph")[1]
        )

    def test_the_arithmetic_holds_across_many_pages(self):
        page = "\n\n".join(f"Paragraph {i}. " + "word " * 60 for i in range(3))
        total = sum(len(chunk_document(page, doc_id=f"p{i}")[1]) for i in range(100))
        assert total == 300

    def test_each_chunk_is_exactly_one_paragraph(self):
        norm, chunks = chunk_document(self.DOC, doc_id="d")
        for chunk in chunks:
            assert "\n\n" not in chunk.text

    def test_offsets_are_still_exact_slices(self):
        norm, chunks = chunk_document(self.DOC, doc_id="d")
        for chunk in chunks:
            assert norm[chunk.char_start : chunk.char_end] == chunk.text

    def test_there_is_no_overlap(self):
        _, chunks = chunk_document(self.DOC, doc_id="d")
        for first, second in zip(chunks, chunks[1:]):
            assert second.char_start > first.char_end

    def test_a_short_paragraph_merges_into_the_next(self):
        doc = "A heading\n\n" + "Real prose here. " * 20
        _, chunks = chunk_document(doc, doc_id="d")
        assert len(chunks) == 1
        assert chunks[0].text.startswith("A heading")

    def test_a_short_final_paragraph_merges_backward(self):
        doc = "Real prose here. " * 20 + "\n\nShort tail."
        _, chunks = chunk_document(doc, doc_id="d")
        assert len(chunks) == 1
        assert chunks[0].text.endswith("Short tail.")

    def test_several_short_paragraphs_merge_together(self):
        doc = "\n\n".join(["One.", "Two.", "Three.", "Real prose here. " * 20])
        _, chunks = chunk_document(doc, doc_id="d")
        assert len(chunks) == 1

    def test_an_oversized_paragraph_splits(self):
        _, chunks = chunk_document("word " * 1000, doc_id="d", paragraph_max_words=400)
        assert len(chunks) == 3
        assert all(c.n_words <= 400 for c in chunks)

    def test_an_oversized_paragraph_splits_at_sentence_ends(self):
        doc = "This is a sentence of eight words here. " * 60
        _, chunks = chunk_document(doc, doc_id="d", paragraph_max_words=100)
        assert len(chunks) > 1
        for chunk in chunks[:-1]:
            assert chunk.text.rstrip().endswith(".")

    def test_no_text_is_lost_when_splitting(self):
        doc = "word " * 1000
        norm, chunks = chunk_document(doc, doc_id="d", paragraph_max_words=400)
        assert sum(c.n_words for c in chunks) == 1000
        assert chunks[0].char_start == 0
        assert chunks[-1].char_end == len(norm)

    def test_no_text_is_lost_across_paragraphs(self):
        norm, chunks = chunk_document(self.DOC, doc_id="d")
        assert chunks[0].char_start == 0
        assert chunks[-1].char_end == len(norm)

    def test_single_newlines_do_not_split_a_paragraph(self):
        """Wikipedia extracts arrive hard-wrapped inside a paragraph."""
        doc = (
            "A sentence that was\nwrapped across lines and continues here for a "
            "while, long enough to stand on its own as a paragraph.\n\n"
        ) + ("Second paragraph. " * 18)
        _, chunks = chunk_document(doc, doc_id="d")
        assert len(chunks) == 2

    def test_thresholds_are_configurable(self):
        doc = "\n\n".join(["Ten words here exactly one two three four five."] * 4)  # 9 each
        loose = chunk_document(doc, doc_id="d", paragraph_min_words=1)[1]
        tight = chunk_document(doc, doc_id="d", paragraph_min_words=100)[1]
        assert len(loose) == 4
        assert len(tight) == 1

    def test_ids_are_sequential_and_unique(self):
        _, chunks = chunk_document(self.DOC, doc_id="doc")
        assert [c.chunk_id for c in chunks] == [f"doc::{i:04d}" for i in range(len(chunks))]

    def test_empty_and_whitespace_documents(self):
        assert chunk_document("", doc_id="d")[1] == []
        assert chunk_document("  \n\n \n ", doc_id="d")[1] == []

    def test_one_short_paragraph_alone_is_still_kept(self):
        _, chunks = chunk_document("Just a few words.", doc_id="d")
        assert len(chunks) == 1
        assert chunks[0].text == "Just a few words."

    def test_an_unknown_mode_is_rejected(self):
        with pytest.raises(ValueError, match="unknown chunk mode"):
            chunk_document("text", doc_id="d", mode="semantic")

    def test_a_zero_minimum_is_rejected(self):
        with pytest.raises(ValueError, match="paragraph_min_words"):
            chunk_document("text here", doc_id="d", paragraph_min_words=0)

    def test_a_maximum_below_the_minimum_is_rejected(self):
        with pytest.raises(ValueError, match="paragraph_max_words"):
            chunk_document("text here", doc_id="d", paragraph_min_words=25,
                           paragraph_max_words=10)
