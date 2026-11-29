"""Tests for the HTTP API, including upload safety and the job runner."""

from __future__ import annotations

import io
import json
import time
import zipfile

import pytest
from fastapi.testclient import TestClient

from app.server import _safe_member_name, create_app
from tests.conftest import JSON_PAGES, MAIN_BIO, write_corpus


@pytest.fixture
def client(settings):
    app = create_app(settings)
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def ingested_client(settings, corpus_dir):
    """A client whose index is already populated."""
    from app.embeddings import HashEmbedder
    from app.pipeline import ingest
    from app.store import ChunkStore

    with ChunkStore(settings.index_path) as store:
        ingest(store, HashEmbedder(dim=256), [corpus_dir], settings=settings)
    app = create_app(settings)
    with TestClient(app) as test_client:
        yield test_client


def wait_for_job(client, job_id, timeout=60.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        body = client.get(f"/api/jobs/{job_id}").json()
        if body["state"] in {"done", "error"}:
            return body
        time.sleep(0.05)
    raise AssertionError("job did not finish in time")


class TestStaticAndHealth:
    def test_root_serves_the_page(self, client):
        response = client.get("/")
        assert response.status_code == 200
        assert "BioWeaver" in response.text

    def test_health_endpoint(self, client):
        assert client.get("/healthz").json() == {"ok": True}

    def test_stylesheet_and_script_are_served(self, client):
        assert client.get("/static/style.css").status_code == 200
        assert client.get("/static/app.js").status_code == 200


class TestStatus:
    def test_reports_an_empty_corpus_before_ingest(self, client):
        body = client.get("/api/status").json()
        assert body["corpus"]["documents"] == 0
        assert body["corpus"]["chunks"] == 0

    def test_exposes_the_gate_so_the_floor_is_visible(self, client):
        assert "effective_dense_floor" in client.get("/api/status").json()["gate"]

    def test_never_exposes_credentials(self, settings):
        settings.anthropic_api_key = "sk-ant-should-not-appear"
        with TestClient(create_app(settings)) as client:
            text = client.get("/api/status").text
        assert "sk-ant-should-not-appear" not in text
        assert json.loads(text)["settings"]["anthropic_api_key_present"] is True

    def test_status_works_even_when_a_hosted_provider_has_no_key(self, settings):
        settings.embed_provider = "voyage"
        settings.voyage_api_key = ""
        with TestClient(create_app(settings)) as client:
            assert client.get("/api/status").status_code == 200

    def test_reports_the_corpus_after_ingest(self, ingested_client):
        body = ingested_client.get("/api/status").json()
        assert body["corpus"]["documents"] == 8
        assert body["corpus"]["chunks"] > 20


class TestUpload:
    def test_accepts_a_text_page(self, client, settings):
        response = client.post(
            "/api/upload", files={"files": ("page.txt", MAIN_BIO, "text/plain")}
        )
        assert response.json()["written"] == 1
        assert (settings.corpus_dir / "page.txt").is_file()

    def test_accepts_a_json_page(self, client):
        payload = json.dumps({"title": "T", "text": MAIN_BIO})
        response = client.post(
            "/api/upload", files={"files": ("page.json", payload, "application/json")}
        )
        assert response.json()["written"] == 1

    def test_rejects_unsupported_types(self, client):
        body = client.post(
            "/api/upload", files={"files": ("virus.exe", b"MZ", "application/octet-stream")}
        ).json()
        assert body["written"] == 0
        assert any("unsupported" in s for s in body["skipped"])

    def test_accepts_a_zip_of_pages(self, client, settings):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            for name, title, url, text in JSON_PAGES:
                archive.writestr(name, json.dumps({"title": title, "url": url, "text": text}))
        body = client.post(
            "/api/upload", files={"files": ("corpus.zip", buffer.getvalue(), "application/zip")}
        ).json()
        assert body["written"] == len(JSON_PAGES)
        assert len(list(settings.corpus_dir.glob("*.json"))) == len(JSON_PAGES)

    def test_zip_slip_members_are_dropped(self, client, settings, tmp_path):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("../../escaped.txt", "nope")
            archive.writestr("/absolute.txt", "nope")
            archive.writestr("fine.txt", "Marlowe kept the light.")
        body = client.post(
            "/api/upload", files={"files": ("evil.zip", buffer.getvalue(), "application/zip")}
        ).json()
        assert body["written"] == 1
        assert not (settings.corpus_dir.parent.parent / "escaped.txt").exists()
        assert not (tmp_path / "escaped.txt").exists()

    def test_a_corrupt_zip_is_reported_not_fatal(self, client):
        body = client.post(
            "/api/upload", files={"files": ("broken.zip", b"not a zip", "application/zip")}
        ).json()
        assert body["written"] == 0
        assert any("not a valid zip" in s for s in body["skipped"])

    def test_filenames_are_sanitised(self, client, settings):
        client.post(
            "/api/upload",
            files={"files": ("../../Étrange Name!.txt", "Marlowe text", "text/plain")},
        )
        names = [p.name for p in settings.corpus_dir.iterdir()]
        assert names == ["etrange-name.txt"]

    def test_a_repeated_filename_does_not_overwrite(self, client, settings):
        for _ in range(3):
            client.post("/api/upload", files={"files": ("page.txt", "Marlowe", "text/plain")})
        assert len(list(settings.corpus_dir.glob("page*.txt"))) == 3


class TestIngestEndpoint:
    def test_ingests_the_uploaded_corpus(self, client, settings):
        write_corpus(settings.corpus_dir)
        job = client.post("/api/ingest", json={"force": False}).json()["job"]
        finished = wait_for_job(client, job["id"])
        assert finished["state"] == "done", finished
        assert finished["result"]["ingest"]["documents_written"] == 8
        assert finished["result"]["corpus"]["chunks"] > 20

    def test_reports_progress_while_running(self, client, settings):
        write_corpus(settings.corpus_dir)
        job = client.post("/api/ingest", json={"force": False}).json()["job"]
        finished = wait_for_job(client, job["id"])
        assert finished["progress"]["total"] == 8

    def test_reset_empties_the_index(self, ingested_client):
        body = ingested_client.post("/api/reset").json()
        assert body["ok"] is True
        assert ingested_client.get("/api/status").json()["corpus"]["chunks"] == 0

    def test_reset_leaves_the_uploaded_pages_alone_by_default(self, ingested_client, settings):
        before = len(list(settings.corpus_dir.glob("*")))
        assert ingested_client.post("/api/reset").json()["pages_removed"] == 0
        assert len(list(settings.corpus_dir.glob("*"))) == before

    def test_reset_with_corpus_deletes_the_uploaded_pages(self, ingested_client, settings):
        before = len([p for p in settings.corpus_dir.rglob("*") if p.is_file()])
        assert before > 0
        body = ingested_client.post("/api/reset", json={"corpus": True}).json()
        assert body["pages_removed"] == before
        assert [p for p in settings.corpus_dir.rglob("*") if p.is_file()] == []
        assert ingested_client.get("/api/status").json()["corpus"]["documents"] == 0

    def test_a_new_subject_starts_from_an_empty_corpus(self, ingested_client, settings):
        """Pages left over from one person must not be cited for the next."""
        ingested_client.post("/api/reset", json={"corpus": True})
        ingested_client.post(
            "/api/upload", files={"files": ("page.txt", "Ada Lovelace wrote the notes.",
                                            "text/plain")}
        )
        names = [p.name for p in settings.corpus_dir.iterdir()]
        assert names == ["page.txt"]

    def test_clearing_an_already_empty_corpus_is_fine(self, client):
        assert client.post("/api/reset", json={"corpus": True}).json()["pages_removed"] == 0


class TestRunEndpoint:
    def test_refuses_to_run_on_an_empty_index(self, client):
        response = client.post("/api/run", json={"person": "Edda Marlowe"})
        assert response.status_code == 400
        assert "empty" in response.json()["detail"]

    def test_rejects_an_implausible_person_name(self, ingested_client):
        assert ingested_client.post("/api/run", json={"person": "x"}).status_code == 422

    def test_runs_the_twenty_queries_and_returns_the_story(self, ingested_client, person):
        job = ingested_client.post(
            "/api/run",
            json={
                "person": person,
                "canary_question": f"What did {person} write about chromodynamics?",
                "canary_terms": ["chromodynamics"],
                "top_k": 4,
            },
        ).json()["job"]
        result = wait_for_job(ingested_client, job["id"])["result"]
        assert len(result["answers"]) == 20
        assert result["story"]
        assert result["summary"]["queries_run"] == 20
        assert result["canary"]["passed"] is True

    def test_each_answer_carries_its_chunk_ids_prompt_and_audit(self, ingested_client, person):
        job = ingested_client.post("/api/run", json={"person": person}).json()["job"]
        result = wait_for_job(ingested_client, job["id"])["result"]
        answered = [a for a in result["answers"] if not a["refused"]]
        assert answered
        first = answered[0]
        assert first["chunk_ids"]
        assert first["prompt"]["user"]
        assert first["audit"]["counts"]

    def test_per_run_overrides_are_applied(self, ingested_client, person):
        job = ingested_client.post(
            "/api/run", json={"person": person, "top_k": 1}
        ).json()["job"]
        result = wait_for_job(ingested_client, job["id"])["result"]
        assert all(len(a["chunk_ids"]) <= 1 for a in result["answers"])

    def test_an_invalid_top_k_is_rejected(self, ingested_client, person):
        assert ingested_client.post(
            "/api/run", json={"person": person, "top_k": 99}
        ).status_code == 422

    def test_a_job_failure_is_surfaced_rather_than_hidden(self, settings, corpus_dir):
        from app.embeddings import HashEmbedder
        from app.pipeline import ingest
        from app.store import ChunkStore

        with ChunkStore(settings.index_path) as store:
            ingest(store, HashEmbedder(dim=256), [corpus_dir], settings=settings)
        settings.llm_provider = "anthropic"  # no key, so the job must fail loudly
        settings.anthropic_api_key = ""
        with TestClient(create_app(settings)) as client:
            job = client.post("/api/run", json={"person": "Edda Marlowe"}).json()["job"]
            finished = wait_for_job(client, job["id"])
        assert finished["state"] == "error"
        assert "API key" in finished["error"]

    def test_unknown_job_is_a_404(self, client):
        assert client.get("/api/jobs/doesnotexist").status_code == 404


class TestCanaryEndpoint:
    def test_passes_for_an_absent_fact(self, ingested_client, person):
        body = ingested_client.post(
            "/api/canary",
            json={
                "person": person,
                "question": "What did she write about quantum chromodynamics?",
                "terms": ["chromodynamics"],
            },
        ).json()
        assert body["passed"] is True
        assert body["corpus_hits"]["chromodynamics"] == 0
        assert body["retrieved_chunk_ids"] == []

    def test_fails_when_the_corpus_does_cover_the_question(self, ingested_client, person):
        body = ingested_client.post(
            "/api/canary", json={"person": person, "question": "Who did she marry?"}
        ).json()
        assert body["retrieved_chunk_ids"]
        assert body["passed"] is False

    def test_requires_a_populated_index(self, client):
        assert client.post(
            "/api/canary", json={"person": "Edda Marlowe", "question": "anything?"}
        ).status_code == 400


class TestChunksEndpoint:
    def test_returns_text_for_a_known_chunk(self, ingested_client, person):
        job = ingested_client.post("/api/run", json={"person": person}).json()["job"]
        result = wait_for_job(ingested_client, job["id"])["result"]
        chunk_id = next(a["chunk_ids"][0] for a in result["answers"] if a["chunk_ids"])
        body = ingested_client.get("/api/chunks", params={"ids": chunk_id}).json()
        assert body["chunks"][chunk_id]["text"]
        assert body["missing"] == []

    def test_reports_unknown_ids_as_missing(self, ingested_client):
        body = ingested_client.get("/api/chunks", params={"ids": "ghost::0001"}).json()
        assert body["chunks"] == {}
        assert body["missing"] == ["ghost::0001"]

    def test_no_ids_returns_nothing(self, ingested_client):
        assert ingested_client.get("/api/chunks").json() == {"chunks": {}}


class TestRunLogEndpoints:
    @pytest.fixture
    def run_id(self, ingested_client, person):
        job = ingested_client.post(
            "/api/run", json={"person": person, "canary_question": "about chromodynamics?"}
        ).json()["job"]
        return wait_for_job(ingested_client, job["id"])["result"]["run_id"]

    def test_lists_runs(self, ingested_client, run_id):
        assert run_id in ingested_client.get("/api/runs").json()["runs"]

    def test_returns_the_header_queries_and_story(self, ingested_client, run_id):
        body = ingested_client.get(f"/api/runs/{run_id}").json()
        assert body["run"]["person"]
        assert len(body["queries"]) == 20
        assert body["story"]["text"]
        assert "audit.md" in body["files"]

    def test_serves_markdown_files_as_text(self, ingested_client, run_id):
        response = ingested_client.get(f"/api/runs/{run_id}/files/story.md")
        assert response.status_code == 200
        assert response.text.startswith("#")

    def test_serves_jsonl_as_a_json_array(self, ingested_client, run_id):
        body = ingested_client.get(f"/api/runs/{run_id}/files/queries.jsonl").json()
        assert isinstance(body, list)
        assert len(body) == 20

    def test_unknown_run_is_a_404(self, ingested_client):
        assert ingested_client.get("/api/runs/not-a-run").status_code == 404

    def test_unknown_file_is_a_404(self, ingested_client, run_id):
        assert ingested_client.get(f"/api/runs/{run_id}/files/nope.txt").status_code == 404

    def test_path_traversal_in_a_run_id_is_refused(self, ingested_client):
        assert ingested_client.get("/api/runs/..%2F..%2Fetc/").status_code in {307, 404}

    def test_path_traversal_in_a_filename_is_refused(self, ingested_client, run_id):
        response = ingested_client.get(f"/api/runs/{run_id}/files/..%2F..%2Frun.json")
        assert response.status_code == 404


class TestSafeMemberName:
    @pytest.mark.parametrize(
        "name",
        ["../escape.txt", "/abs.txt", "a/../../b.txt", "dir/", "", "notes.exe", "image.png"],
    )
    def test_rejects_unsafe_or_unsupported(self, name):
        assert _safe_member_name(name) is None

    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            ("page.txt", "page.txt"),
            ("nested/dir/Page One.MD", "page-one.md"),
            ("Édda.json", "edda.json"),
        ],
    )
    def test_flattens_and_slugifies_safe_names(self, name, expected):
        assert _safe_member_name(name) == expected


class TestSubjectMismatch:
    """Asking about one person against another person's corpus must be refused.

    A real run produced a complete, perfectly cited biography of Benjamin
    Franklin in answer to twenty questions about Rabbi Yonason Sacks, because
    the Franklin pages were still in the index.
    """

    def test_a_run_for_the_wrong_person_is_refused_with_a_reason(self, ingested_client):
        response = ingested_client.post("/api/run", json={"person": "Benjamin Franklin"})
        assert response.status_code == 400
        detail = response.json()["detail"]
        assert "none of the" in detail
        assert "Benjamin Franklin" in detail
        assert "Start over" in detail

    def test_the_right_person_still_runs(self, ingested_client, person):
        job = ingested_client.post("/api/run", json={"person": person}).json()["job"]
        result = wait_for_job(ingested_client, job["id"])["result"]
        assert len(result["answers"]) == 20
        assert result["summary"]["subject_coverage"]["documents_mentioning_subject"] > 0

    def test_status_reports_the_chunking_mode(self, ingested_client):
        body = ingested_client.get("/api/status").json()
        assert body["settings"]["chunk_mode"] == "paragraph"

    def test_the_run_header_records_subject_coverage(self, ingested_client, person):
        job = ingested_client.post("/api/run", json={"person": person}).json()["job"]
        run_id = wait_for_job(ingested_client, job["id"])["result"]["run_id"]
        header = ingested_client.get(f"/api/runs/{run_id}").json()["run"]
        coverage = header["subject_coverage"]
        assert coverage["subject"] == person
        assert coverage["documents"] == coverage["documents_mentioning_subject"]


class TestDemoSeeding:
    """The shipped demo index and the working index must stay separate files.

    They were one file briefly: the demo was committed at data/index.sqlite3,
    which is also where the app writes. Ingesting anything locally rewrote the
    committed demo, and the next push shipped whatever had last been tested
    instead of the demo corpus.
    """

    def _demo_file(self, tmp_path, corpus_dir, settings):
        """A real index, built elsewhere, standing in for the shipped one."""
        from app.embeddings import HashEmbedder
        from app.pipeline import ingest
        from app.store import ChunkStore

        path = tmp_path / "demo" / "index.sqlite3"
        path.parent.mkdir(parents=True, exist_ok=True)
        with ChunkStore(path) as store:
            ingest(store, HashEmbedder(dim=256), [corpus_dir], settings=settings)
        return path

    def test_seeds_an_empty_index(self, tmp_path, settings, corpus_dir):
        from app.server import seed_index_if_empty
        from app.store import ChunkStore

        demo = self._demo_file(tmp_path, corpus_dir, settings)
        seeded = settings.with_overrides(demo_index=demo)
        assert seed_index_if_empty(seeded) is True
        with ChunkStore(seeded.index_path) as store:
            assert store.count_chunks() > 0

    def test_leaves_a_populated_index_alone(self, tmp_path, settings, corpus_dir):
        """Seeding over a loaded corpus would mix two people in one index."""
        from app.embeddings import HashEmbedder
        from app.pipeline import ingest
        from app.server import seed_index_if_empty
        from app.store import ChunkStore

        demo = self._demo_file(tmp_path, corpus_dir, settings)
        seeded = settings.with_overrides(demo_index=demo)
        with ChunkStore(seeded.index_path) as store:
            ingest(store, HashEmbedder(dim=256), [corpus_dir], settings=seeded)
            before = store.count_chunks()
        assert seed_index_if_empty(seeded) is False
        with ChunkStore(seeded.index_path) as store:
            assert store.count_chunks() == before

    def test_no_demo_configured_is_a_no_op(self, settings):
        from app.server import seed_index_if_empty

        assert seed_index_if_empty(settings.with_overrides(demo_index=None)) is False

    def test_a_missing_demo_file_is_a_no_op(self, settings, tmp_path):
        from app.server import seed_index_if_empty

        absent = settings.with_overrides(demo_index=tmp_path / "nope" / "index.sqlite3")
        assert seed_index_if_empty(absent) is False

    def test_restore_puts_the_demo_back_over_a_loaded_corpus(
        self, tmp_path, settings, corpus_dir
    ):
        demo = self._demo_file(tmp_path, corpus_dir, settings)
        seeded = settings.with_overrides(demo_index=demo)
        with TestClient(create_app(seeded)) as c:
            assert c.get("/api/status").json()["demo"]["available"] is True
            before = c.get("/api/status").json()["corpus"]["chunks"]
            assert before > 0
            c.post("/api/reset", json={"corpus": True})
            assert c.get("/api/status").json()["corpus"]["chunks"] == 0
            assert c.post("/api/demo/restore").status_code == 200
            assert c.get("/api/status").json()["corpus"]["chunks"] == before

    def test_restore_404s_when_nothing_shipped(self, settings):
        with TestClient(create_app(settings.with_overrides(demo_index=None))) as c:
            assert c.get("/api/status").json()["demo"]["available"] is False
            assert c.post("/api/demo/restore").status_code == 404

    def test_reset_does_not_reseed(self, tmp_path, settings, corpus_dir):
        """Clearing to upload your own person must leave the index empty."""
        demo = self._demo_file(tmp_path, corpus_dir, settings)
        with TestClient(create_app(settings.with_overrides(demo_index=demo))) as c:
            c.post("/api/reset", json={"corpus": True})
            assert c.get("/api/status").json()["corpus"]["chunks"] == 0
