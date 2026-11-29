"""Tests for the grounding audit -- the part that catches training-data leaks."""

from __future__ import annotations

import pytest

from app.grounding import (
    audit_text,
    extract_citations,
    is_refusal,
    strip_citations,
    support_score,
)

CHUNKS = {
    "bio::0001": (
        "Edda Marlowe was born on 2 March 1838 in the fishing town of Brackwater, "
        "on the cold northern coast of Thornhaven."
    ),
    "bio::0002": (
        "She was appointed principal keeper of the Kestrel Rock light in 1864, "
        "the first woman to hold the post."
    ),
}
ALLOWED = list(CHUNKS)


class TestExtractCitations:
    def test_finds_one(self):
        assert extract_citations("A claim. [bio::0001]") == ["bio::0001"]

    def test_finds_several_on_one_sentence(self):
        assert extract_citations("A claim. [a::0001][b::0002]") == ["a::0001", "b::0002"]

    def test_deduplicates_while_keeping_order(self):
        assert extract_citations("[b::0002][a::0001][b::0002]") == ["b::0002", "a::0001"]

    def test_ignores_brackets_that_are_not_citations(self):
        assert extract_citations("A claim [sic] and [see below].") == []

    def test_accepts_dots_dashes_and_underscores_in_document_ids(self):
        assert extract_citations("[a-b_c.d::0007]") == ["a-b_c.d::0007"]

    def test_requires_a_numeric_ordinal(self):
        assert extract_citations("[doc::abcd]") == []

    def test_handles_empty_and_none(self):
        assert extract_citations("") == []
        assert extract_citations(None) == []

    def test_strip_citations_leaves_clean_prose(self):
        assert strip_citations("Born in 1838. [bio::0001]") == "Born in 1838."


class TestIsRefusal:
    @pytest.mark.parametrize(
        "text",
        ["not in the sources", "Not in the sources", "  NOT IN THE SOURCES.  ", "not in the sources."],
    )
    def test_accepts_the_refusal_string(self, text):
        assert is_refusal(text)

    @pytest.mark.parametrize(
        "text",
        [
            "",
            "The sources do not say.",
            "not in the sources, but she was born in Boston",
            "This is not in the sources I was given",
        ],
    )
    def test_rejects_anything_else(self, text):
        assert not is_refusal(text)


class TestSupportScore:
    def test_text_lifted_from_the_source_scores_one(self):
        assert support_score("Born in Brackwater in 1838.", [CHUNKS["bio::0001"]]) == 1.0

    def test_unrelated_text_scores_zero(self):
        assert support_score("She invented the bifocal lens.", [CHUNKS["bio::0002"]]) == 0.0

    def test_partially_supported_text_scores_in_between(self):
        score = support_score(
            "She was principal keeper and also a celebrated violinist.",
            [CHUNKS["bio::0002"]],
        )
        assert 0.0 < score < 1.0

    def test_citations_are_ignored_when_scoring(self):
        assert support_score("Born in Brackwater. [bio::0001]", [CHUNKS["bio::0001"]]) == 1.0

    def test_stopwords_only_sentence_scores_one(self):
        assert support_score("And so it was.", [CHUNKS["bio::0001"]]) == 1.0

    def test_no_sources_scores_zero(self):
        assert support_score("Born in Brackwater.", []) == 0.0

    def test_several_sources_are_pooled(self):
        pooled = support_score(
            "Born in Brackwater, she was appointed principal keeper.", list(CHUNKS.values())
        )
        single = support_score(
            "Born in Brackwater, she was appointed principal keeper.", [CHUNKS["bio::0001"]]
        )
        assert pooled == 1.0
        assert single < pooled


class TestAuditStatuses:
    def test_a_well_cited_sentence_is_clean(self):
        report = audit_text(
            "Marlowe was born in Brackwater in 1838. [bio::0001]",
            allowed_chunk_ids=ALLOWED, chunk_texts=CHUNKS,
        )
        assert report.counts["cited"] == 1
        assert report.clean
        assert report.trace_rate == 1.0

    def test_an_uncited_sentence_is_flagged_as_a_possible_leak(self):
        report = audit_text(
            "She famously flew a kite in a thunderstorm.",
            allowed_chunk_ids=ALLOWED, chunk_texts=CHUNKS,
        )
        assert report.counts["uncited"] == 1
        assert not report.clean
        assert "training data" in report.flagged[0].note

    def test_an_invented_chunk_id_is_flagged(self):
        report = audit_text(
            "She was born in Boston. [made-up::0009]",
            allowed_chunk_ids=ALLOWED, chunk_texts=CHUNKS,
        )
        assert report.counts["unknown_citation"] == 1
        assert report.flagged[0].unknown_citations == ["made-up::0009"]

    def test_a_real_citation_on_an_unsupported_claim_is_flagged(self):
        report = audit_text(
            "She corresponded at length with Voltaire about optics. [bio::0001]",
            allowed_chunk_ids=ALLOWED, chunk_texts=CHUNKS,
        )
        assert report.counts["weak_support"] == 1
        assert "drift" in report.flagged[0].note

    def test_headings_are_not_counted_as_claims(self):
        report = audit_text(
            "## Origins\n\nBorn in Brackwater in 1838. [bio::0001]",
            allowed_chunk_ids=ALLOWED, chunk_texts=CHUNKS,
        )
        assert report.counts["heading"] == 1
        assert report.n_claims == 1

    def test_a_refusal_is_not_a_claim_and_is_not_flagged(self):
        report = audit_text("not in the sources", allowed_chunk_ids=[], chunk_texts={})
        assert report.counts["refusal"] == 1
        assert report.n_claims == 0
        assert report.clean
        assert report.trace_rate == 1.0

    def test_support_scoring_is_skipped_when_no_chunk_texts_are_given(self):
        report = audit_text(
            "A wild claim with a valid citation. [bio::0001]",
            allowed_chunk_ids=ALLOWED, chunk_texts=None,
        )
        assert report.counts["cited"] == 1
        assert report.sentences[0].support == 1.0

    def test_an_unknown_citation_outranks_weak_support(self):
        report = audit_text(
            "Unrelated claim. [bio::0001][ghost::0001]",
            allowed_chunk_ids=ALLOWED, chunk_texts=CHUNKS,
        )
        assert report.sentences[0].status == "unknown_citation"

    def test_threshold_is_configurable(self):
        text = "She was principal keeper and also a violinist. [bio::0002]"
        lenient = audit_text(text, allowed_chunk_ids=ALLOWED, chunk_texts=CHUNKS,
                             support_threshold=0.1)
        strict = audit_text(text, allowed_chunk_ids=ALLOWED, chunk_texts=CHUNKS,
                            support_threshold=0.99)
        assert lenient.counts["cited"] == 1
        assert strict.counts["weak_support"] == 1


class TestAuditAggregates:
    @pytest.fixture
    def mixed(self):
        return audit_text(
            "## Origins\n\n"
            "Marlowe was born in Brackwater in 1838. [bio::0001]\n"
            "She became principal keeper in 1864. [bio::0002]\n"
            "She also invented the lightning rod.\n"
            "She was born in Boston. [ghost::0001]\n",
            allowed_chunk_ids=ALLOWED, chunk_texts=CHUNKS, label="story",
        )

    def test_counts_every_status(self, mixed):
        counts = mixed.counts
        assert counts["heading"] == 1
        assert counts["cited"] == 2
        assert counts["uncited"] == 1
        assert counts["unknown_citation"] == 1

    def test_claims_exclude_headings(self, mixed):
        assert mixed.n_claims == 4

    def test_trace_rate_counts_only_valid_citations(self, mixed):
        assert mixed.traceable == 2
        assert mixed.trace_rate == pytest.approx(0.5)

    def test_flagged_lists_both_problem_kinds(self, mixed):
        assert {s.status for s in mixed.flagged} == {"uncited", "unknown_citation"}

    def test_cited_chunk_ids_are_deduplicated(self, mixed):
        assert mixed.cited_chunk_ids == ["bio::0001", "bio::0002", "ghost::0001"]

    def test_unused_chunk_ids_reports_retrieved_but_unused(self):
        report = audit_text(
            "Born in Brackwater. [bio::0001]", allowed_chunk_ids=ALLOWED, chunk_texts=CHUNKS
        )
        assert report.unused_chunk_ids == ["bio::0002"]

    def test_log_form_is_json_friendly_and_complete(self, mixed):
        import json

        logged = mixed.to_log()
        json.dumps(logged)  # must not raise
        assert logged["label"] == "story"
        assert logged["n_claims"] == 4
        assert len(logged["sentences"]) == 5
        assert logged["flagged_indexes"]

    def test_markdown_names_the_problems(self, mixed):
        text = mixed.to_markdown()
        assert "uncited" in text
        assert "Flagged sentences" in text

    def test_markdown_says_so_when_clean(self):
        report = audit_text(
            "Born in Brackwater. [bio::0001]", allowed_chunk_ids=ALLOWED, chunk_texts=CHUNKS
        )
        assert "No flagged sentences" in report.to_markdown()

    def test_empty_text_audits_to_nothing(self):
        report = audit_text("", allowed_chunk_ids=ALLOWED, chunk_texts=CHUNKS)
        assert report.sentences == []
        assert report.clean
        assert report.trace_rate == 1.0
