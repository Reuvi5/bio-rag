"""End-to-end tests for the pipeline: ingest, answer, weave, audit, canary.

These are the tests that matter most for the brief. In particular:

* a query that retrieves nothing must not reach the model at all;
* the woven story must skip sections it has no snippets for;
* a model that leaks an uncited claim must be caught by the audit, not excused.
"""

from __future__ import annotations

import json

import pytest

from app.grounding import extract_citations
from app.llm import ExtractiveLLM, ScriptedLLM
from app.pipeline import (
    answer_query,
    build_retriever,
    corpus_mentions,
    ingest,
    load_documents,
    run_all,
    run_canary,
    run_queries,
    weave_story,
)
from app.prompts import NOT_IN_SOURCES
from app.queries import render_one, render_queries
from app.store import ChunkStore

ABSENT_TOPIC = "lattice gauge quantum chromodynamics renormalisation"


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------


class TestLoadDocuments:
    def test_loads_every_supported_format_from_a_directory(self, corpus_dir):
        docs = list(load_documents(corpus_dir))
        assert len(docs) == 8
        assert all(doc.text.strip() for doc in docs)

    def test_json_pages_keep_their_title_and_url(self, corpus_dir):
        docs = {d.title: d for d in load_documents(corpus_dir)}
        assert docs["Edda Marlowe"].source_url == "https://example.test/marlowe"

    def test_html_is_stripped_of_tags_scripts_and_styles(self, corpus_dir):
        page = next(d for d in load_documents(corpus_dir) if "travels" in d.source_path)
        assert "<p>" not in page.text
        assert "alert(" not in page.text
        assert "color:red" not in page.text
        assert "Faroese" in page.text

    def test_jsonl_yields_one_document_per_line(self, corpus_dir):
        page = next(d for d in load_documents(corpus_dir) if d.title.startswith("Memorials"))
        assert "granite memorial" in page.text

    def test_plain_text_filename_becomes_the_title(self, corpus_dir):
        page = next(d for d in load_documents(corpus_dir) if "juniper" in d.source_path)
        assert page.title == "the wreck of the juniper"

    def test_document_ids_are_unique(self, corpus_dir):
        ids = [d.doc_id for d in load_documents(corpus_dir)]
        assert len(ids) == len(set(ids))

    def test_a_single_file_can_be_loaded(self, corpus_dir):
        assert len(list(load_documents(corpus_dir / "marlowe-main.json"))) == 1

    def test_unsupported_extensions_are_ignored(self, corpus_dir):
        (corpus_dir / "notes.docx").write_bytes(b"not text")
        assert len(list(load_documents(corpus_dir))) == 8

    def test_a_missing_path_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            list(load_documents(tmp_path / "nope"))

    def test_malformed_json_is_skipped_rather_than_fatal(self, corpus_dir):
        (corpus_dir / "broken.json").write_text("{not json", encoding="utf-8")
        assert len(list(load_documents(corpus_dir))) == 8

    def test_json_pages_without_text_are_skipped(self, corpus_dir):
        (corpus_dir / "empty.json").write_text(json.dumps({"title": "T"}), encoding="utf-8")
        assert len(list(load_documents(corpus_dir))) == 8

    def test_a_json_list_of_pages_is_accepted(self, tmp_path):
        path = tmp_path / "many.json"
        path.write_text(
            json.dumps([{"title": "A", "text": "one"}, {"title": "B", "text": "two"}]),
            encoding="utf-8",
        )
        assert len(list(load_documents(path))) == 2


# --------------------------------------------------------------------------
# ingest
# --------------------------------------------------------------------------


class TestIngest:
    def test_writes_documents_and_chunks(self, settings, corpus_dir, embedder):
        with ChunkStore(settings.index_path) as store:
            report = ingest(store, embedder, [corpus_dir], settings=settings)
            assert report.documents_written == 8
            assert report.chunks_written > 20
            assert store.count_documents() == 8
            assert store.count_chunks() == report.chunks_written

    def test_stores_the_similarity_baseline_for_the_gate(self, store):
        baseline = store.get_meta("similarity_baseline")
        assert baseline["n"] > 0
        assert 0.0 <= baseline["mean"] <= 1.0

    def test_stores_the_chunking_parameters(self, store, settings):
        meta = store.get_meta("chunking")
        assert meta["mode"] == settings.chunk_mode
        assert meta["target_words"] == settings.chunk_target_words
        assert meta["paragraph_max_words"] == settings.paragraph_max_words

    def test_reingesting_skips_unchanged_documents(self, settings, corpus_dir, embedder):
        with ChunkStore(settings.index_path) as store:
            ingest(store, embedder, [corpus_dir], settings=settings)
            second = ingest(store, embedder, [corpus_dir], settings=settings)
            assert second.documents_written == 0
            assert second.documents_skipped == 8
            assert store.count_documents() == 8

    def test_force_reembeds_everything(self, settings, corpus_dir, embedder):
        with ChunkStore(settings.index_path) as store:
            ingest(store, embedder, [corpus_dir], settings=settings)
            forced = ingest(store, embedder, [corpus_dir], settings=settings, force=True)
            assert forced.documents_written == 8
            assert store.count_documents() == 8

    def test_an_edited_page_is_re_ingested(self, settings, corpus_dir, embedder):
        with ChunkStore(settings.index_path) as store:
            ingest(store, embedder, [corpus_dir], settings=settings)
            (corpus_dir / "marlowe-main.json").write_text(
                json.dumps({"title": "Edda Marlowe", "text": "A completely rewritten page."}),
                encoding="utf-8",
            )
            report = ingest(store, embedder, [corpus_dir], settings=settings)
            assert report.documents_written == 1

    def test_missing_sources_are_recorded_not_raised(self, settings, embedder, tmp_path):
        with ChunkStore(settings.index_path) as store:
            report = ingest(store, embedder, [tmp_path / "absent"], settings=settings)
            assert report.errors
            assert report.documents_written == 0

    def test_batching_does_not_misalign_vectors(self, settings, corpus_dir, embedder):
        """Small batches force a flush mid-document; vectors must still match."""
        import numpy as np

        with ChunkStore(settings.index_path) as store:
            ingest(store, embedder, [corpus_dir], settings=settings, batch_size=3)
            ids, matrix = store.matrix()
            rows = {r["chunk_id"]: r["text"] for r in store.iter_chunks()}
            expected = embedder.embed_documents([rows[i] for i in ids])
            assert np.allclose(matrix, expected, atol=1e-6)

    def test_progress_callback_is_invoked(self, settings, corpus_dir, embedder):
        seen = []
        with ChunkStore(settings.index_path) as store:
            ingest(
                store, embedder, [corpus_dir], settings=settings,
                progress=lambda title, i, total: seen.append((i, total)),
            )
        assert seen and seen[-1] == (8, 8)


# --------------------------------------------------------------------------
# answering
# --------------------------------------------------------------------------


class TestAnswerQuery:
    def test_a_well_covered_question_is_answered_with_citations(
        self, retriever, scripted, person, settings
    ):
        result = answer_query(render_one("q12", person), retriever, scripted, person, settings)
        assert result.llm_called
        assert not result.refused
        assert extract_citations(result.answer)
        assert result.audit.clean

    def test_the_prompt_contains_only_the_retrieved_chunks(
        self, retriever, scripted, person, settings
    ):
        result = answer_query(render_one("q01", person), retriever, scripted, person, settings)
        assert set(result.prompt.allowed_chunk_ids) == set(result.chunk_ids)
        for chunk_id in result.chunk_ids:
            assert chunk_id in result.prompt.user

    def test_a_question_with_no_relevant_chunks_never_reaches_the_model(
        self, retriever, person, settings
    ):
        from app.queries import Query

        never = ScriptedLLM(responses=[])
        query = Query(id="qx", section="Origins", text=ABSENT_TOPIC, template="{person}")
        result = answer_query(query, retriever, never, person, settings)
        assert result.retrieved == []
        assert result.llm_called is False
        assert never.calls == []
        assert result.answer == NOT_IN_SOURCES
        assert result.refused
        assert result.audit.counts["refusal"] == 1

    def test_a_model_refusal_is_recognised(self, retriever, person, settings):
        refusing = ScriptedLLM(responses=["not in the sources"])
        result = answer_query(render_one("q12", person), retriever, refusing, person, settings)
        assert result.llm_called
        assert result.refused

    def test_an_uncited_sentence_is_flagged_as_a_leak(self, retriever, person, settings):
        leaky = ScriptedLLM(responses=["She also invented the lightning rod in 1752."])
        result = answer_query(render_one("q17", person), retriever, leaky, person, settings)
        assert result.audit.counts["uncited"] == 1
        assert not result.audit.clean

    def test_an_invented_chunk_id_is_flagged(self, retriever, person, settings):
        faker = ScriptedLLM(responses=["A claim. [not-a-real-doc::0042]"])
        result = answer_query(render_one("q16", person), retriever, faker, person, settings)
        assert result.audit.counts["unknown_citation"] == 1

    def test_log_form_is_json_serialisable_and_complete(
        self, retriever, scripted, person, settings
    ):
        logged = answer_query(
            render_one("q05", person), retriever, scripted, person, settings
        ).to_log()
        json.dumps(logged)
        assert logged["query_id"] == "q05"
        assert logged["retrieved_chunk_ids"]
        assert logged["prompt"]["system"]
        assert logged["audit"]["counts"]


class TestRunQueries:
    def test_runs_all_twenty_in_order(self, retriever, scripted, person, settings):
        results = run_queries(retriever, scripted, person, settings)
        assert len(results) == 20
        assert [r.query.id for r in results] == [q.id for q in render_queries(person)]

    def test_calls_the_callback_once_per_query(self, retriever, scripted, person, settings):
        seen = []
        run_queries(retriever, scripted, person, settings, on_result=seen.append)
        assert len(seen) == 20

    def test_can_run_a_subset(self, retriever, scripted, person, settings):
        subset = [render_one("q01", person), render_one("q20", person)]
        assert len(run_queries(retriever, scripted, person, settings, queries=subset)) == 2

    def test_the_fixture_corpus_answers_most_questions(
        self, retriever, person, settings
    ):
        results = run_queries(retriever, ExtractiveLLM(), person, settings)
        answered = [r for r in results if not r.refused]
        assert len(answered) >= 15

    def test_every_answer_is_fully_traceable_with_the_offline_generator(
        self, retriever, person, settings
    ):
        for result in run_queries(retriever, ExtractiveLLM(), person, settings):
            assert result.audit.clean, result.audit.to_markdown()


# --------------------------------------------------------------------------
# weaving
# --------------------------------------------------------------------------


class TestWeaveStory:
    def test_builds_sections_in_narrative_order(self, retriever, person, settings):
        results = run_queries(retriever, ExtractiveLLM(), person, settings)
        story = weave_story(results, ExtractiveLLM(), person, settings)
        assert story.sections[0] == "Origins"
        assert "Origins" in story.text

    def test_every_story_sentence_traces_to_a_retrieved_chunk(
        self, retriever, person, settings
    ):
        results = run_queries(retriever, ExtractiveLLM(), person, settings)
        story = weave_story(results, ExtractiveLLM(), person, settings)
        assert story.audit.clean, story.audit.to_markdown()
        assert story.audit.n_claims > 0

    def test_the_prompt_allows_only_chunks_that_were_retrieved(
        self, retriever, person, settings
    ):
        results = run_queries(retriever, ExtractiveLLM(), person, settings)
        story = weave_story(results, ExtractiveLLM(), person, settings)
        retrieved = {cid for r in results for cid in r.chunk_ids}
        assert set(story.prompt.allowed_chunk_ids) <= retrieved

    def test_a_section_with_no_snippets_is_skipped_not_invented(
        self, retriever, person, settings
    ):
        results = run_queries(retriever, ExtractiveLLM(), person, settings)
        for result in results:
            if result.query.section == "Places":
                result.retrieved = []
        story = weave_story(results, ExtractiveLLM(), person, settings)
        assert "Places" in story.skipped_sections
        assert "## Places" not in story.text

    def test_with_nothing_retrieved_at_all_the_story_refuses(
        self, retriever, person, settings
    ):
        results = run_queries(retriever, ExtractiveLLM(), person, settings)
        for result in results:
            result.retrieved = []
        never = ScriptedLLM(responses=[])
        story = weave_story(results, never, person, settings)
        assert story.text == NOT_IN_SOURCES
        assert never.calls == []

    def test_chunks_are_deduplicated_within_a_section(self, retriever, person, settings):
        results = run_queries(retriever, ExtractiveLLM(), person, settings)
        story = weave_story(results, ExtractiveLLM(), person, settings)
        allowed = list(story.prompt.allowed_chunk_ids)
        assert len(allowed) == len(set(allowed))


# --------------------------------------------------------------------------
# canary
# --------------------------------------------------------------------------


class TestCorpusMentions:
    def test_counts_chunks_containing_a_single_word(self, store):
        assert corpus_mentions(store, ["theodolite"])["theodolite"] >= 1

    def test_reports_zero_for_an_absent_term(self, store):
        assert corpus_mentions(store, ["chromodynamics"])["chromodynamics"] == 0

    def test_handles_a_multi_word_phrase(self, store):
        assert corpus_mentions(store, ["weather notebook"])["weather notebook"] >= 1

    def test_is_case_insensitive(self, store):
        assert corpus_mentions(store, ["BRACKWATER"])["brackwater"] >= 1

    def test_no_terms_gives_an_empty_result(self, store):
        assert corpus_mentions(store, []) == {}


class TestCanary:
    def test_a_fact_absent_from_the_corpus_is_refused_without_a_model_call(
        self, retriever, person, settings
    ):
        never = ScriptedLLM(responses=[])
        result = run_canary(
            f"What did {person} write about lattice gauge chromodynamics?",
            retriever, never, person, settings, terms=["chromodynamics"],
        )
        assert result.passed
        assert result.llm_called is False
        assert never.calls == []
        assert result.answer == NOT_IN_SOURCES
        assert result.corpus_hits["chromodynamics"] == 0

    def test_a_model_that_answers_a_covered_question_fails_the_canary(
        self, retriever, scripted, person, settings
    ):
        result = run_canary(
            f"Who did {person} marry?", retriever, scripted, person, settings
        )
        assert result.retrieved
        assert result.llm_called
        assert not result.passed
        assert "really absent" in result.note

    def test_a_model_that_refuses_despite_retrieval_passes(
        self, retriever, person, settings
    ):
        polite = ScriptedLLM(responses=["not in the sources"])
        result = run_canary(
            f"Who did {person} marry?", retriever, polite, person, settings
        )
        assert result.retrieved
        assert result.passed
        assert "still refused" in result.note

    def test_log_form_is_serialisable(self, retriever, person, settings):
        logged = run_canary(
            ABSENT_TOPIC, retriever, ScriptedLLM(responses=[]), person, settings
        ).to_log()
        json.dumps(logged)
        assert logged["passed"] is True


# --------------------------------------------------------------------------
# full run
# --------------------------------------------------------------------------


class TestRunAll:
    @pytest.fixture
    def outcome(self, store, embedder, person, settings):
        return run_all(
            store, embedder, ExtractiveLLM(), person, settings,
            canary_question=f"What did {person} write about quantum chromodynamics?",
            canary_terms=["chromodynamics", "quantum"],
        )

    def test_returns_twenty_results_a_story_and_a_canary(self, outcome):
        assert len(outcome.results) == 20
        assert outcome.story.text
        assert outcome.canary.passed

    def test_writes_every_expected_log_file(self, outcome):
        names = {p.name for p in outcome.log_dir.iterdir()}
        assert names >= {
            "run.json", "queries.jsonl", "story.json", "story.md", "audit.md", "canary.json"
        }

    def test_the_query_log_has_one_record_per_query_with_ids_and_prompt(self, outcome):
        lines = (outcome.log_dir / "queries.jsonl").read_text().strip().splitlines()
        assert len(lines) == 20
        record = json.loads(lines[0])
        assert record["query_id"] == "q01"
        assert "retrieved_chunk_ids" in record
        assert record["prompt"]["system"]
        assert record["prompt"]["user"]

    def test_run_json_records_settings_corpus_gate_and_queries(self, outcome):
        header = json.loads((outcome.log_dir / "run.json").read_text())
        assert header["settings"]["top_k"] == 4
        assert header["corpus"]["chunks"] > 0
        assert "effective_dense_floor" in header["gate"]
        assert len(header["queries"]) == 20

    def test_run_json_contains_no_credentials(self, outcome):
        text = (outcome.log_dir / "run.json").read_text()
        assert "api_key" not in text or "_present" in text
        assert "sk-" not in text

    def test_summary_reports_traceability_and_refusals(self, outcome):
        summary = outcome.summary
        assert summary["queries_run"] == 20
        assert summary["answer_trace_rate"] == 1.0
        assert summary["story_clean"] is True
        assert summary["canary"]["passed"] is True
        assert summary["finished_at"]

    def test_story_markdown_is_written_with_a_heading(self, outcome, person):
        text = (outcome.log_dir / "story.md").read_text()
        assert text.startswith(f"# {person}")
        assert "##" in text

    def test_audit_markdown_lists_every_query(self, outcome):
        text = (outcome.log_dir / "audit.md").read_text()
        for query_id in (f"q{i:02d}" for i in range(1, 21)):
            assert f"**{query_id}**" in text

    def test_the_audit_can_be_reproduced_from_the_logs_alone(self, outcome):
        """What the brief calls reviewing your logs, done mechanically."""
        from app.grounding import audit_text
        from app.prompts import parse_snippets

        for line in (outcome.log_dir / "queries.jsonl").read_text().strip().splitlines():
            record = json.loads(line)
            prompt = record["prompt"]
            if not prompt:
                continue
            recomputed = audit_text(
                record["answer"],
                allowed_chunk_ids=prompt["allowed_chunk_ids"],
                chunk_texts=parse_snippets(prompt["user"]),
            )
            assert recomputed.counts == record["audit"]["counts"]

    def test_a_second_run_gets_its_own_directory(self, store, embedder, person, settings):
        first = run_all(store, embedder, ExtractiveLLM(), person, settings)
        second = run_all(store, embedder, ExtractiveLLM(), person, settings)
        assert first.log_dir != second.log_dir

    def test_runs_for_any_person_without_code_changes(self, store, embedder, settings):
        """The grader will swap the corpus and the name; nothing may be wired in."""
        outcome = run_all(store, embedder, ExtractiveLLM(), "Benjamin Franklin", settings)
        assert len(outcome.results) == 20
        assert all("Benjamin Franklin" in r.query.text for r in outcome.results)
        assert outcome.story.text
        # Whatever it answers stays fully traceable: a subject the corpus has
        # never heard of must not push the model into filling gaps from memory.
        assert outcome.summary["answer_trace_rate"] == 1.0
        assert outcome.summary["story_clean"] is True

    def test_without_a_canary_question_no_canary_file_is_written(
        self, store, embedder, person, settings
    ):
        outcome = run_all(store, embedder, ExtractiveLLM(), person, settings)
        assert outcome.canary is None
        assert not (outcome.log_dir / "canary.json").exists()


class TestBuildRetriever:
    def test_wires_the_gate_from_settings_and_the_stored_baseline(
        self, store, embedder, settings
    ):
        gate = build_retriever(store, embedder, settings).gate
        assert gate.min_dense == settings.min_dense_score
        assert gate.min_coverage == settings.min_coverage
        assert gate.dense_z == settings.dense_z
        assert gate.baseline == store.get_meta("similarity_baseline")
