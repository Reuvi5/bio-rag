"""Tests for text normalising, tokenising and sentence splitting."""

from __future__ import annotations

import pytest

from app.textutil import (
    STOPWORDS,
    content_stems,
    content_tokens,
    normalize_text,
    slugify,
    split_sentences,
    stem,
    stems,
    tokenize,
)


class TestNormalizeText:
    def test_collapses_blank_line_runs_to_one(self):
        assert normalize_text("a\n\n\n\n\nb") == "a\n\nb"

    def test_keeps_single_paragraph_break(self):
        assert normalize_text("a\n\nb") == "a\n\nb"

    def test_converts_crlf_and_cr(self):
        assert normalize_text("a\r\nb\rc") == "a\nb\nc"

    def test_collapses_tabs_and_exotic_spaces(self):
        assert normalize_text("a\t    b") == "a b"

    def test_strips_trailing_space_before_newline(self):
        assert normalize_text("a   \nb") == "a\nb"

    def test_strips_outer_whitespace(self):
        assert normalize_text("\n\n  hello  \n\n") == "hello"

    def test_is_idempotent(self):
        raw = "  A\r\n\r\n\r\nB \t C  D  "
        once = normalize_text(raw)
        assert normalize_text(once) == once

    def test_empty_input(self):
        assert normalize_text("") == ""
        assert normalize_text(None) == ""

    def test_nfc_normalisation_unifies_composed_forms(self):
        assert normalize_text("é") == normalize_text("é")


class TestTokenize:
    def test_lowercases_and_drops_punctuation(self):
        assert tokenize("Hello, World! 42") == ["hello", "world", "42"]

    def test_folds_possessives_onto_the_bare_noun(self):
        assert tokenize("Marlowe's chart") == ["marlowe", "chart"]

    def test_keeps_other_internal_apostrophes(self):
        assert tokenize("don't stop") == ["don't", "stop"]

    def test_a_bare_trailing_apostrophe_is_dropped(self):
        assert tokenize("keepers' quarters") == ["keepers", "quarters"]

    def test_empty(self):
        assert tokenize("") == []

    def test_content_tokens_drop_stopwords_and_single_chars(self):
        tokens = content_tokens("The keeper of the light was a woman")
        assert "the" not in tokens
        assert "of" not in tokens
        assert "a" not in tokens
        assert "keeper" in tokens and "light" in tokens

    def test_stopwords_are_lowercase_only(self):
        assert all(word == word.lower() for word in STOPWORDS)


class TestSplitSentences:
    def test_splits_on_terminal_punctuation(self):
        assert split_sentences("One. Two! Three?") == ["One.", "Two!", "Three?"]

    def test_does_not_split_on_titles(self):
        assert split_sentences("Dr. Penn arrived late.") == ["Dr. Penn arrived late."]

    def test_does_not_split_on_initials(self):
        assert split_sentences("E. Marlowe kept the light.") == ["E. Marlowe kept the light."]

    def test_does_not_split_decimal_free_abbreviations(self):
        out = split_sentences("She sailed in Jan. 1871 from port.")
        assert out == ["She sailed in Jan. 1871 from port."]

    def test_headings_become_their_own_unit(self):
        out = split_sentences("## Origins\n\nShe was born in 1838. She died later.")
        assert out[0] == "## Origins"
        assert len(out) == 3

    def test_handles_quotes_after_terminal_punctuation(self):
        out = split_sentences('He said "no." She left anyway.')
        assert len(out) == 2

    def test_blank_and_none(self):
        assert split_sentences("") == []
        assert split_sentences("   \n  ") == []

    def test_citation_brackets_do_not_break_splitting(self):
        out = split_sentences("First claim. [doc::0001] Second claim. [doc::0002]")
        assert len(out) == 2
        assert out[0].endswith("[doc::0001]")


class TestSlugify:
    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            ("Benjamin Franklin", "benjamin-franklin"),
            ("  Édda  Marlowe! ", "edda-marlowe"),
            ("A/B:C", "a-b-c"),
            ("---", "untitled"),
            ("", "untitled"),
        ],
    )
    def test_cases(self, value, expected):
        assert slugify(value) == expected

    def test_truncates_without_trailing_dash(self):
        out = slugify("a" * 30 + " " + "b" * 40, max_length=32)
        assert len(out) <= 32
        assert not out.endswith("-")


class TestStem:
    @pytest.mark.parametrize(
        ("words", "note"),
        [
            (("marry", "married", "marries"), "the marriage question must find 'married'"),
            (("travel", "travels", "travelled"), "the travel question must find 'travelled'"),
            (("school", "schools", "schooling"), "the schooling question"),
            (("invent", "invents", "invented"), "the invention question"),
            (("remember", "remembers", "remembered"), "the legacy question"),
            (("sibling", "siblings"), "the siblings question"),
            (("discover", "discovers", "discovered"), "the discovery question"),
        ],
    )
    def test_inflections_of_one_word_share_a_stem(self, words, note):
        produced = {stem(word) for word in words}
        assert len(produced) == 1, f"{note}: {words} -> {produced}"

    def test_short_tokens_are_left_alone(self):
        for word in ("a", "an", "the", "ill", "sea"):
            assert stem(word) == word

    def test_unrelated_words_keep_different_stems(self):
        assert stem("keeper") != stem("kettle")
        assert stem("light") != stem("lightning")

    def test_is_idempotent(self):
        for word in ("married", "travelling", "happiness", "soundings", "charts"):
            assert stem(stem(word)) == stem(word)

    def test_numbers_are_untouched(self):
        assert stem("1838") == "1838"

    def test_stems_maps_a_whole_string(self):
        assert stems("She married in 1861") == [stem(w) for w in ["she", "married", "in", "1861"]]

    def test_content_stems_drops_stopwords(self):
        out = content_stems("She was appointed the principal keeper")
        assert stem("appointed") in out
        assert stem("the") not in out

    def test_question_words_are_stopwords(self):
        """The 20 templates are built from these; they carry no topical signal."""
        for word in ("what", "who", "where", "when", "how", "did", "about", "like"):
            assert word in STOPWORDS


class TestSplitSentencesOnWrappedProse:
    """Hard-wrapped text is the normal case: Wikipedia extracts arrive wrapped."""

    WRAPPED = (
        "Her mother, Ann Marlowe, was a net mender born in\n"
        "Brackwater itself, and she kept the family accounts.\n"
        "Marlowe had three siblings. Her elder brother Caleb drowned at nineteen when a\n"
        "squall took his boat off the shoals."
    )

    def test_a_sentence_spanning_two_lines_stays_one_sentence(self):
        out = split_sentences(self.WRAPPED)
        assert out[0] == (
            "Her mother, Ann Marlowe, was a net mender born in Brackwater itself, "
            "and she kept the family accounts."
        )

    def test_the_line_break_does_not_create_a_fragment(self):
        for sentence in split_sentences(self.WRAPPED):
            assert sentence.rstrip().endswith((".", "!", "?")), sentence

    def test_every_sentence_is_still_found(self):
        assert len(split_sentences(self.WRAPPED)) == 3

    def test_a_blank_line_separates_blocks(self):
        out = split_sentences("First line with no stop\n\nSecond block here.")
        assert out == ["First line with no stop", "Second block here."]

    def test_headings_still_stand_alone_between_wrapped_paragraphs(self):
        out = split_sentences(
            "## Origins\nShe was born in\nBrackwater in 1838.\n## Childhood\nShe sailed early."
        )
        assert out == [
            "## Origins",
            "She was born in Brackwater in 1838.",
            "## Childhood",
            "She sailed early.",
        ]

    def test_citations_survive_rejoining(self):
        out = split_sentences(
            "She was born in Brackwater in 1838. [a::0001]\nShe died in 1902. [b::0002]"
        )
        assert len(out) == 2
        assert out[0].endswith("[a::0001]")
        assert out[1].endswith("[b::0002]")
