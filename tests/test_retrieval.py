"""Tests for BM25, fusion, calibration and -- above all -- the relevance gate.

The gate is what makes "not in the sources" a real answer, so it gets the most
attention here: a query about a topic the corpus never mentions must come back
empty, not come back with the least-bad chunk.
"""

from __future__ import annotations

import numpy as np
import pytest

from app.retrieval import (
    RRF_K,
    BM25Index,
    RetrievalGate,
    Retriever,
    similarity_baseline,
)


class TestBM25Index:
    @pytest.fixture
    def index(self):
        return BM25Index(
            ["c0", "c1", "c2"],
            [
                "the keeper trimmed the lamp on kestrel rock",
                "the cooper made barrels in brackwater",
                "a chart of the shoals with soundings taken twice",
            ],
        )

    def test_scores_align_with_chunk_ids(self, index):
        assert index.scores("lamp").shape == (3,)

    def test_matching_document_scores_highest(self, index):
        scores = index.scores("barrels cooper")
        assert int(np.argmax(scores)) == 1

    def test_absent_term_scores_zero_everywhere(self, index):
        assert np.all(index.scores("chromodynamics") == 0.0)

    def test_empty_query_scores_zero(self, index):
        assert np.all(index.scores("") == 0.0)

    def test_common_term_contributes_little(self, index):
        common = float(index.scores("the").max())
        rare = float(index.scores("soundings").max())
        assert rare > common

    def test_empty_index_is_safe(self):
        empty = BM25Index([], [])
        assert empty.scores("anything").shape == (0,)

    def test_mismatched_lengths_are_rejected(self):
        with pytest.raises(ValueError, match="same length"):
            BM25Index(["a"], ["one", "two"])

    def test_term_frequency_saturates(self):
        index = BM25Index(["a", "b"], ["lamp", "lamp lamp lamp lamp lamp lamp lamp lamp"])
        scores = index.scores("lamp")
        assert scores[1] < scores[0] * 8

    def test_longer_documents_are_penalised(self):
        index = BM25Index(
            ["short", "long"],
            ["lamp reflector", "lamp reflector " + " ".join(["filler"] * 200)],
        )
        scores = index.scores("lamp reflector")
        assert scores[0] > scores[1]


class TestSimilarityBaseline:
    def test_empty_and_single_row_matrices_yield_zeros(self):
        assert similarity_baseline(np.zeros((0, 4), dtype=np.float32))["n"] == 0
        assert similarity_baseline(np.ones((1, 4), dtype=np.float32))["n"] == 0

    def test_orthogonal_vectors_give_a_baseline_near_zero(self):
        matrix = np.eye(16, dtype=np.float32)
        baseline = similarity_baseline(matrix, sample_pairs=200)
        assert baseline["mean"] == pytest.approx(0.0, abs=0.01)
        assert baseline["n"] > 0

    def test_identical_vectors_give_a_baseline_near_one(self):
        matrix = np.tile(np.array([[1.0, 0.0, 0.0]], dtype=np.float32), (10, 1))
        assert similarity_baseline(matrix)["mean"] == pytest.approx(1.0, abs=1e-5)

    def test_is_deterministic_for_a_fixed_seed(self):
        rng = np.random.default_rng(0)
        matrix = rng.normal(size=(40, 8)).astype(np.float32)
        matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
        assert similarity_baseline(matrix) == similarity_baseline(matrix)


class TestRetrievalGate:
    def test_floor_is_the_absolute_minimum_without_calibration(self):
        gate = RetrievalGate(min_dense=0.25)
        assert gate.dense_floor == pytest.approx(0.25)

    def test_calibration_can_raise_the_floor(self):
        gate = RetrievalGate(
            min_dense=0.1, dense_z=3.0, baseline={"mean": 0.4, "std": 0.1, "n": 100}
        )
        assert gate.dense_floor == pytest.approx(0.7)

    def test_calibration_never_lowers_the_floor_below_the_absolute_minimum(self):
        gate = RetrievalGate(
            min_dense=0.5, dense_z=1.0, baseline={"mean": 0.01, "std": 0.01, "n": 100}
        )
        assert gate.dense_floor == pytest.approx(0.5)

    def test_describe_exposes_the_effective_floor_for_logging(self):
        described = RetrievalGate(baseline={"mean": 0.2, "std": 0.05, "n": 9}).describe()
        assert "effective_dense_floor" in described
        assert described["baseline"]["n"] == 9


class TestRetrieverBasics:
    def test_finds_the_obviously_relevant_chunk(self, retriever):
        results = retriever.search("Who did Edda Marlowe marry?", top_k=4)
        assert results
        assert any("Samuel Hale" in r.text for r in results)

    def test_respects_top_k(self, retriever):
        assert len(retriever.search("Edda Marlowe lighthouse keeper", top_k=2)) <= 2

    def test_results_are_ranked_from_one(self, retriever):
        results = retriever.search("Kestrel Rock reflector", top_k=3)
        assert [r.rank for r in results] == list(range(1, len(results) + 1))

    def test_results_are_sorted_by_fused_score(self, retriever):
        results = retriever.search("the shoals survey soundings", top_k=5)
        scores = [r.fused_score for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_every_result_is_hydrated_with_text_and_document_fields(self, retriever):
        for result in retriever.search("weather notebook habit", top_k=3):
            assert result.text
            assert result.doc_id
            assert result.ordinal >= 0

    def test_records_which_gate_each_result_cleared(self, retriever):
        for result in retriever.search("Captain Reginald Voss dispute", top_k=3):
            assert result.gate in {"dense", "lexical", "both"}

    def test_log_form_omits_chunk_text_but_keeps_scores(self, retriever):
        logged = retriever.search("Brackwater shoals", top_k=1)[0].to_log()
        assert "text" not in logged
        assert {"chunk_id", "dense_score", "lexical_score", "fused_score", "gate"} <= set(logged)

    def test_search_many_returns_one_entry_per_query(self, retriever):
        out = retriever.search_many(["her children", "her charts"], top_k=2)
        assert set(out) == {"her children", "her charts"}


class TestTheGate:
    def test_a_topic_absent_from_the_corpus_retrieves_nothing(self, retriever):
        assert retriever.search("lattice gauge quantum chromodynamics renormalisation") == []

    def test_an_absent_topic_mentioning_the_person_still_retrieves_nothing(self, retriever):
        # The surname appears in nearly every chunk, so BM25 gives it almost no
        # weight: naming the person cannot smuggle an off-topic query through.
        assert retriever.search(
            "What did Edda Marlowe think of chromodynamics and renormalisation?"
        ) == []

    def test_empty_query_retrieves_nothing(self, retriever):
        assert retriever.search("") == []
        assert retriever.search("   ") == []

    def test_empty_index_retrieves_nothing(self, empty_store, embedder):
        empty_store.bind_embedder(embedder)
        assert Retriever(empty_store, embedder).search("anything") == []

    def test_an_impossible_floor_rejects_everything(self, store, embedder):
        strict = Retriever(store, embedder, RetrievalGate(min_dense=1.1, min_coverage=1.1))
        assert strict.search("Who did Edda Marlowe marry?") == []

    def test_a_permissive_gate_admits_results(self, store, embedder):
        # A floor below -1 cannot be missed by a cosine, so the dense side of
        # the gate always opens. The baseline is supplied explicitly, since an
        # uncalibrated gate adopts the one stored at ingest time.
        loose = Retriever(
            store,
            embedder,
            RetrievalGate(
                min_dense=-2.0,
                min_coverage=1.1,
                dense_z=0.0,
                baseline={"mean": -2.0, "std": 0.0, "n": 1},
            ),
        )
        assert loose.search("chromodynamics") != []

    def test_coverage_alone_cannot_admit_a_chunk_with_no_matching_term(self, store, embedder):
        """min_coverage=0 is not a licence to return anything: BM25 must be > 0."""
        loose = Retriever(store, embedder, RetrievalGate(min_dense=2.0, min_coverage=0.0))
        assert loose.search("chromodynamics renormalisation") == []

    def test_lexical_only_match_is_admitted(self, store, embedder):
        """A rare proper noun should get through even if the dense score is poor."""
        lexical_only = Retriever(
            store, embedder, RetrievalGate(min_dense=2.0, min_coverage=0.2)
        )
        results = lexical_only.search("Juniper")
        assert results
        assert all(r.gate == "lexical" for r in results)

    def test_gate_picks_up_the_stored_baseline_automatically(self, store, embedder):
        stored = store.get_meta("similarity_baseline")
        assert stored and stored["n"] > 0
        assert Retriever(store, embedder).gate.baseline == stored


class TestFusion:
    def test_fused_score_is_the_sum_of_reciprocal_ranks(self, retriever):
        top = retriever.search("Kestrel Rock light keeper", top_k=1)[0]
        expected = 0.0
        if top.dense_rank > 0:
            expected += 1.0 / (RRF_K + top.dense_rank)
        if top.lexical_rank > 0:
            expected += 1.0 / (RRF_K + top.lexical_rank)
        assert top.fused_score == pytest.approx(expected)

    def test_a_chunk_found_by_both_scorers_outranks_one_found_by_either(self, retriever):
        results = retriever.search("reflector mirrors brass frame", top_k=6)
        both = [r for r in results if r.gate == "both"]
        single = [r for r in results if r.gate != "both"]
        if both and single:
            assert max(r.fused_score for r in both) >= max(r.fused_score for r in single)


class TestIndexFreshness:
    def test_a_new_document_becomes_searchable_without_rebuilding_by_hand(
        self, store, embedder, retriever, settings
    ):
        from app.chunking import chunk_document
        from app.store import DocumentRecord

        assert retriever.search("zeppelin regatta trophy") == []
        text = (
            "The Brackwater zeppelin regatta trophy was presented to Edda Marlowe in 1890 "
            "for her work on the regatta's safety charts, and the zeppelin regatta trophy "
            "remained in her cottage until her death."
        )
        record = DocumentRecord(doc_id="late-addition", title="Late addition", text=text)
        _, chunks = chunk_document(text, doc_id=record.doc_id, target_words=80)
        store.add_document(record, chunks, embedder.embed_documents([c.text for c in chunks]))

        assert retriever.search("zeppelin regatta trophy") != []

    def test_invalidate_forces_a_rebuild(self, retriever):
        retriever.search("anything at all")
        retriever.invalidate()
        assert retriever._bm25 is None
        assert retriever.search("Kestrel Rock") != []

    def test_dimension_mismatch_between_query_and_index_is_explained(self, store):
        from app.embeddings import HashEmbedder

        mismatched = Retriever(store, HashEmbedder(dim=32), RetrievalGate(min_dense=0.0))
        with pytest.raises(ValueError, match="re-ingest"):
            mismatched.search("Kestrel Rock")


class TestCoverage:
    @pytest.fixture
    def index(self):
        return BM25Index(
            ["c0", "c1", "c2"],
            [
                "the keeper trimmed the lamp on kestrel rock",
                "she married samuel hale a cooper in 1861",
                "a chart of the shoals with soundings taken twice",
            ],
        )

    def test_a_chunk_with_every_term_scores_one(self, index):
        assert index.coverage(["keeper", "lamp"])[0] == pytest.approx(1.0)

    def test_a_chunk_with_half_the_terms_scores_half(self, index):
        assert index.coverage(["keeper", "chromodynamic"])[0] == pytest.approx(0.5)

    def test_a_chunk_with_none_scores_zero(self, index):
        assert index.coverage(["chromodynamic"])[0] == pytest.approx(0.0)

    def test_no_terms_scores_zero_everywhere(self, index):
        assert np.all(index.coverage([]) == 0.0)

    def test_duplicate_terms_are_counted_once(self, index):
        assert index.coverage(["lamp", "lamp"])[0] == pytest.approx(1.0)

    def test_stems_let_an_inflection_match(self, index):
        from app.textutil import stem

        # The index is built on stems, so asking about "marry" finds "married".
        assert index.coverage([stem("marry")])[1] == pytest.approx(1.0)

    def test_empty_index_is_safe(self):
        assert BM25Index([], []).coverage(["anything"]).shape == (0,)


class TestGateTerms:
    def test_drops_stopwords_and_the_subject_name(self, store, embedder):
        retriever = Retriever(store, embedder, subject="Edda Marlowe")
        assert retriever.gate_terms("Where and when was Edda Marlowe born?") == ["born"]

    def test_drops_the_possessive_form_of_the_subject_name(self, store, embedder):
        retriever = Retriever(store, embedder, subject="Edda Marlowe")
        assert "marlowe" not in retriever.gate_terms("Who were Edda Marlowe's siblings?")

    def test_a_question_that_is_only_the_name_has_no_topical_terms(self, store, embedder):
        retriever = Retriever(store, embedder, subject="Edda Marlowe")
        assert retriever.gate_terms("Edda Marlowe") == []

    def test_a_name_only_question_cannot_open_the_lexical_gate(self, store, embedder):
        """Otherwise every chunk in a corpus about one person would be relevant."""
        retriever = Retriever(
            store, embedder, RetrievalGate(min_dense=2.0, min_coverage=0.0),
            subject="Edda Marlowe",
        )
        assert retriever.search("Edda Marlowe") == []

    def test_without_a_subject_the_name_counts_as_a_term(self, store, embedder):
        assert "marlowe" in Retriever(store, embedder).gate_terms("Edda Marlowe born")


class TestSearchQueryWithProbes:
    def test_probes_recover_a_chunk_the_question_wording_misses(self, retriever):
        question = "A scary or dangerous moment Edda Marlowe faced."
        assert retriever.search(question) == []
        with_probes = retriever.search_query(
            question, ("danger dangerous nearly killed", "storm gale wreck accident survived"),
            top_k=4,
        )
        assert with_probes
        assert any("gale" in r.text or "seawater" in r.text for r in with_probes)

    def test_probe_results_are_labelled_so_the_log_shows_why(self, retriever):
        results = retriever.search_query(
            "A scary or dangerous moment Edda Marlowe faced.",
            ("storm gale wreck accident survived",),
            top_k=4,
        )
        assert all(r.gate == "probe" for r in results)

    def test_results_are_capped_and_ranked_from_one(self, retriever):
        results = retriever.search_query(
            "Where did Edda Marlowe travel or live?",
            ("travelled visited voyage abroad", "lived moved settled residence"),
            top_k=3,
        )
        assert len(results) <= 3
        assert [r.rank for r in results] == list(range(1, len(results) + 1))

    def test_no_duplicate_chunks_across_question_and_probes(self, retriever):
        results = retriever.search_query(
            "What is Edda Marlowe best known for?",
            ("best known famous renowned", "chiefly remembered for achievement"),
            top_k=6,
        )
        assert len({r.chunk_id for r in results}) == len(results)

    def test_probes_cannot_rescue_a_topic_the_corpus_lacks(self, retriever):
        assert retriever.search_query(
            "What did Edda Marlowe think of chromodynamics?",
            ("quantum chromodynamics renormalisation lattice",),
            top_k=4,
        ) == []

    def test_with_no_probes_it_matches_a_plain_search(self, retriever):
        question = "Who did Edda Marlowe marry, and what was that relationship like?"
        plain = {r.chunk_id for r in retriever.search(question, top_k=4)}
        expanded = {r.chunk_id for r in retriever.search_query(question, (), top_k=4)}
        assert plain == expanded


class TestSubjectCheck:
    """A chunk must be about the person in the question, not just match it.

    The failure this prevents, from a real run: an index of 311 Benjamin
    Franklin pages, asked "who were Rabbi Yonason Sacks's siblings?", answered
    "Read had three siblings: two brothers, John and James" -- correctly cited
    to a real chunk, and about Deborah Read. Scores said the chunk matched the
    question; nothing said it was about the right person.
    """

    def test_documents_mentioning_the_subject_are_identified(self, store, embedder):
        retriever = Retriever(store, embedder, subject="Edda Marlowe")
        total = len({r["doc_id"] for r in store.iter_chunks()})
        assert len(retriever.subject_documents()) == total

    def test_a_foreign_subject_matches_no_documents(self, store, embedder):
        retriever = Retriever(store, embedder, subject="Benjamin Franklin")
        assert retriever.subject_documents() == frozenset()

    def test_a_foreign_subject_retrieves_nothing(self, store, embedder, settings):
        """The Sacks-against-Franklin case, in miniature."""
        from app.pipeline import build_retriever

        wrong = build_retriever(store, embedder, settings, subject="Benjamin Franklin")
        for question in (
            "Where and when was Benjamin Franklin born?",
            "Who were Benjamin Franklin's siblings?",
            "Who did Benjamin Franklin marry?",
            "How did Benjamin Franklin die?",
        ):
            assert wrong.search(question, top_k=4) == [], question

    def test_the_right_subject_still_retrieves(self, store, embedder, settings):
        from app.pipeline import build_retriever

        right = build_retriever(store, embedder, settings, subject="Edda Marlowe")
        assert right.search("Who did Edda Marlowe marry?", top_k=4) != []

    def test_the_check_can_be_turned_off(self, store, embedder):
        loose = Retriever(
            store, embedder, RetrievalGate(min_dense=0.0, min_coverage=0.2),
            subject="Benjamin Franklin", require_subject=False,
        )
        assert loose.search("Who were Benjamin Franklin's siblings?", top_k=4) != []

    def test_no_subject_means_no_filtering(self, store, embedder):
        anonymous = Retriever(store, embedder)
        assert anonymous.search("Who kept the Kestrel Rock light?", top_k=4) != []

    def test_mixed_corpora_only_yield_the_right_persons_pages(
        self, store, embedder, settings
    ):
        """Upload a second person's page on top; questions must not cross over."""
        from app.chunking import chunk_document
        from app.pipeline import build_retriever
        from app.store import DocumentRecord

        text = (
            "Rafael Nunez was born in 1901 in the mountain town of Pelas. "
            "Rafael Nunez had four siblings and married Ana Prieto in 1925. "
            "Rafael Nunez died in 1980 after a long career as a surveyor of roads."
        )
        record = DocumentRecord(doc_id="nunez", title="Rafael Nunez", text=text)
        _, chunks = chunk_document(text, doc_id="nunez")
        store.add_document(record, chunks, embedder.embed_documents([c.text for c in chunks]))

        marlowe = build_retriever(store, embedder, settings, subject="Edda Marlowe")
        nunez = build_retriever(store, embedder, settings, subject="Rafael Nunez")

        for result in marlowe.search("Who did Edda Marlowe marry?", top_k=6):
            assert result.doc_id != "nunez"
        nunez_hits = nunez.search("Who did Rafael Nunez marry?", top_k=6)
        assert nunez_hits
        assert all(r.doc_id == "nunez" for r in nunez_hits)

    def test_honorifics_do_not_break_the_check(self, store, embedder, settings):
        from app.chunking import chunk_document
        from app.pipeline import build_retriever
        from app.store import DocumentRecord

        # The page says "Yonason Sacks"; the user typed "Rabbi Yonason Sacks".
        text = (
            "Yonason Sacks was born in 1962 and studied at the yeshiva in Queens. "
            "Yonason Sacks married in 1985 and has five children. "
            "Sacks became a rosh yeshiva and published several volumes."
        )
        record = DocumentRecord(doc_id="sacks", title="Yonason Sacks", text=text)
        _, chunks = chunk_document(text, doc_id="sacks")
        store.add_document(record, chunks, embedder.embed_documents([c.text for c in chunks]))

        retriever = build_retriever(
            store, embedder, settings, subject="Rabbi Yonason Sacks"
        )
        assert "sacks" in retriever.subject_documents()
        hits = retriever.search("Who did Rabbi Yonason Sacks marry?", top_k=4)
        assert hits and all(r.doc_id == "sacks" for r in hits)

    def _add(self, store, embedder, doc_id, text, source_url=""):
        from app.chunking import chunk_document
        from app.store import DocumentRecord

        record = DocumentRecord(
            doc_id=doc_id, title=doc_id, text=text, source_url=source_url
        )
        _, chunks = chunk_document(text, doc_id=doc_id)
        store.add_document(
            record, chunks, embedder.embed_documents([c.text for c in chunks])
        )
        return chunks

    def test_a_page_of_a_book_is_kept_even_when_it_never_names_the_subject(
        self, store, embedder, settings
    ):
        """The whole point of judging a source rather than a page.

        135 of the 634 pages paginated out of Bruce's Franklin biography never
        say "Franklin": a biographer writing a chapter about his subject has no
        reason to repeat the name. Judged alone such a page is anonymous prose
        and gets dropped, taking a fifth of the book with it.
        """
        from app.pipeline import build_retriever

        book = "file://bruce_vol1.txt"
        self._add(
            store, embedder, "page-1",
            "Edda Marlowe was born in Trieste and kept a workshop there for "
            "thirty years. Edda Marlowe never cared for the city's politics.",
            source_url=book,
        )
        # Pure pronouns: no name anywhere in it.
        self._add(
            store, embedder, "page-2",
            "He then sailed for London, where the fog kept him indoors for a "
            "fortnight. The letters he wrote there survive in the archive, and "
            "they show a man at ease with his own company at last.",
            source_url=book,
        )

        retriever = build_retriever(store, embedder, settings, subject="Edda Marlowe")
        kept = retriever.subject_documents()
        assert "page-1" in kept
        assert "page-2" in kept, "a page of her book is hers even unnamed"

    def test_a_source_that_merely_mentions_the_subject_is_rejected(
        self, store, embedder, settings
    ):
        """A history that names her twice in a long book is about something else."""
        from app.pipeline import build_retriever

        other = "file://history-of-trieste.txt"
        filler = (
            "The harbour was rebuilt in stages and the customs house moved twice. "
            "Shipping tariffs were revised again the following spring. "
        )
        for index in range(25):
            text = filler * 6
            if index == 0:
                text = "Edda Marlowe is mentioned once in passing here. " + text
            self._add(store, embedder, f"hist-{index}", text, source_url=other)

        retriever = build_retriever(store, embedder, settings, subject="Edda Marlowe")
        kept = retriever.subject_documents()
        assert not any(d.startswith("hist-") for d in kept)

    def test_documents_without_a_source_url_are_judged_one_by_one(
        self, store, embedder, settings
    ):
        """Grouping these together would carry somebody else's page in.

        One group that passes carries all its members, so lumping every
        source-less upload into a single group reopens exactly the hole the
        subject check closes.
        """
        from app.pipeline import build_retriever

        self._add(
            store, embedder, "hers",
            "Edda Marlowe was born in Trieste in 1898 and married Pietro Vale.",
        )
        self._add(
            store, embedder, "his",
            "Rafael Nunez had four siblings and surveyed roads until 1980.",
        )

        retriever = build_retriever(store, embedder, settings, subject="Edda Marlowe")
        kept = retriever.subject_documents()
        assert "hers" in kept
        assert "his" not in kept

    def test_the_report_counts_matching_documents(self, store, embedder):
        report = Retriever(store, embedder, subject="Benjamin Franklin").corpus_subject_report()
        assert report["subject"] == "Benjamin Franklin"
        assert report["documents"] > 0
        assert report["documents_mentioning_subject"] == 0
        assert report["enforced"] is True

    def test_the_report_is_serialisable(self, store, embedder):
        import json

        json.dumps(Retriever(store, embedder, subject="Edda Marlowe").corpus_subject_report())

    def test_the_document_set_is_cached_and_invalidated(self, store, embedder):
        retriever = Retriever(store, embedder, subject="Edda Marlowe")
        first = retriever.subject_documents()
        assert retriever.subject_documents() is first
        retriever.invalidate()
        assert retriever.subject_documents() == first
