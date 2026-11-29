"""FastAPI app: JSON API plus the single-page UI.

Long jobs (ingesting 500 pages, running 20 queries against a real model) take
minutes, which is longer than most hosting proxies will hold a request open.
So ``/api/ingest`` and ``/api/run`` start a background job and return an ID,
and the browser polls ``/api/jobs/{id}`` for progress. State lives in this
process: one instance, one user, which is what this app is for.

Uploads are deliberately strict. Only known text extensions are accepted, and
zip members with absolute paths or ``..`` segments are dropped rather than
written, because the obvious way to hand over 500 pages is a zip file and the
obvious way to get burned by one is path traversal.
"""

from __future__ import annotations

import io
import json
import shutil
import threading
import traceback
import uuid
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import Settings
from .embeddings import get_embedder
from .llm import get_llm
from .pipeline import SUPPORTED_SUFFIXES, build_retriever, ingest, run_all, run_canary
from .runlog import RunLog
from .store import ChunkStore
from .textutil import slugify

__all__ = ["app", "create_app", "JobManager"]

MAX_UPLOAD_BYTES = 200 * 1024 * 1024
MAX_ZIP_MEMBERS = 5000
STATIC_DIR = Path(__file__).parent / "static"

_write_lock = threading.Lock()


# --------------------------------------------------------------------------
# jobs
# --------------------------------------------------------------------------


@dataclass
class Job:
    id: str
    kind: str
    state: str = "queued"  # queued | running | done | error
    progress: dict = field(default_factory=lambda: {"current": 0, "total": 0, "label": ""})
    result: Any = None
    error: str = ""

    def public(self) -> dict:
        return {
            "id": self.id,
            "kind": self.kind,
            "state": self.state,
            "progress": self.progress,
            "result": self.result,
            "error": self.error,
        }


class JobManager:
    """A very small background job runner: one thread per job, state in memory."""

    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def start(self, kind: str, target: Callable[[Job], Any]) -> Job:
        job = Job(id=uuid.uuid4().hex[:12], kind=kind)
        with self._lock:
            self._jobs[job.id] = job

        def runner() -> None:
            job.state = "running"
            try:
                job.result = target(job)
                job.state = "done"
            except Exception as exc:  # noqa: BLE001 - surfaced to the client
                job.state = "error"
                job.error = f"{type(exc).__name__}: {exc}"
                traceback.print_exc()

        threading.Thread(target=runner, name=f"job-{kind}-{job.id}", daemon=True).start()
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def recent(self, limit: int = 20) -> list[dict]:
        with self._lock:
            jobs = list(self._jobs.values())
        return [
            {"id": j.id, "kind": j.kind, "state": j.state, "progress": j.progress}
            for j in jobs[-limit:]
        ]


# --------------------------------------------------------------------------
# request models
# --------------------------------------------------------------------------


class RunRequest(BaseModel):
    person: str = Field(min_length=2, max_length=120)
    canary_question: str = ""
    canary_terms: list[str] = Field(default_factory=list)
    top_k: int | None = Field(default=None, ge=1, le=20)
    min_dense_score: float | None = None
    min_coverage: float | None = None


class CanaryRequest(BaseModel):
    person: str = Field(min_length=2, max_length=120)
    question: str = Field(min_length=3, max_length=500)
    terms: list[str] = Field(default_factory=list)


class IngestRequest(BaseModel):
    force: bool = False


class ResetRequest(BaseModel):
    """What to clear. The index always goes; the uploaded pages are optional."""

    corpus: bool = False


# --------------------------------------------------------------------------
# app
# --------------------------------------------------------------------------


def _safe_member_name(name: str) -> str | None:
    """Flatten a zip member to a safe filename, or ``None`` to skip it."""
    if not name or name.endswith("/"):
        return None
    path = Path(name)
    if path.is_absolute() or any(part == ".." for part in path.parts):
        return None
    if path.suffix.lower() not in SUPPORTED_SUFFIXES:
        return None
    stem = slugify(path.stem, max_length=70)
    return f"{stem}{path.suffix.lower()}"


def seed_index_if_empty(settings: Settings) -> bool:
    """Copy the shipped demo index in, if there is one and nothing is loaded.

    A deployment with no persistent disk starts empty on every restart, so
    without this a visitor meets "the index is empty: upload a corpus and
    ingest first" and has to do setup before seeing anything work.

    The demo lives at its own path and is only ever read. Serving it *as* the
    working index is what this replaces: the two were one file, so ingesting
    anything locally rewrote the committed demo, and a later push shipped
    whatever had last been tested.

    Only called at startup. "Start over" must leave the index genuinely empty,
    or clearing the corpus to upload your own person would quietly reinstate
    somebody else's pages alongside it -- the contamination the subject check
    exists to catch.
    """
    source = settings.demo_index
    if source is None:
        return False
    source = Path(source)
    if not source.is_file():
        return False
    destination = settings.index_path
    try:
        if destination.is_file():
            with ChunkStore(destination) as store:
                if store.count_chunks() > 0:
                    return False
    except Exception:  # noqa: BLE001 - an unreadable index is one worth replacing
        pass
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
    return True


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    settings.ensure_dirs()
    seed_index_if_empty(settings)
    jobs = JobManager()
    api = FastAPI(title="BioWeaver", version="1.0.0", docs_url="/api/docs")
    api.state.settings = settings
    api.state.jobs = jobs

    def current() -> Settings:
        return api.state.settings

    def open_store() -> ChunkStore:
        return ChunkStore(current().index_path)

    # -- UI ---------------------------------------------------------------

    if STATIC_DIR.is_dir():
        api.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @api.get("/", include_in_schema=False)
    def index():
        page = STATIC_DIR / "index.html"
        if not page.is_file():  # pragma: no cover - only if static is missing
            return PlainTextResponse("UI not installed; the JSON API is at /api/status")
        return FileResponse(str(page))

    @api.get("/healthz", include_in_schema=False)
    def healthz():
        return {"ok": True}

    # -- status -----------------------------------------------------------

    @api.get("/api/status")
    def status():
        settings_now = current()
        with open_store() as store:
            stats = store.stats()
            retriever_gate = build_retriever(
                store, _safe_embedder(settings_now), settings_now
            ).gate.describe()
        corpus_files = (
            sum(1 for p in settings_now.corpus_dir.rglob("*") if p.is_file())
            if settings_now.corpus_dir.is_dir()
            else 0
        )
        return {
            "corpus": stats,
            "corpus_files_on_disk": corpus_files,
            "demo": _demo_info(settings_now),
            "gate": retriever_gate,
            "settings": settings_now.public(),
            "chunking": stats.get("chunking") if isinstance(stats, dict) else None,
            "runs": RunLog.list_runs(settings_now.logs_dir)[:50],
            "jobs": jobs.recent(),
        }

    @api.post("/api/demo/restore")
    def demo_restore():
        """Put the shipped demo corpus back, over whatever is loaded now.

        Without this the demo is a one-way door: index your own pages and the
        only way back is a restart, which on a host with no persistent disk is
        the one thing a visitor cannot do.
        """
        settings_now = current()
        if settings_now.demo_index is None or not Path(settings_now.demo_index).is_file():
            raise HTTPException(404, "this deployment did not ship a demo corpus")
        destination = settings_now.index_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(settings_now.demo_index), destination)
        with open_store() as store:
            stats = store.stats()
        return {"restored": True, "corpus": stats}

    def _demo_info(settings_now: Settings) -> dict:
        """What the shipped demo is, read from a file beside its index.

        The demo used to be described by env vars (DEFAULT_PERSON and the
        rest), which meant a deployment could ship a corpus and still not know
        whose it was: set DEMO_INDEX but forget DEFAULT_PERSON and the UI
        announced that the demo was missing while 633 of its documents sat
        loaded in the index. A corpus that travels with its own description
        cannot disagree with itself.

        ``loaded`` is a cheap surname probe, not the full subject report,
        because status is polled while a job runs.
        """
        info = {"available": False, "loaded": False, "person": "",
                "canary": "", "canary_terms": [], "blurb": "",
                "pages": None, "chunks": None}
        source = settings_now.demo_index
        if source is None or not Path(source).is_file():
            return info
        info["available"] = True
        meta_path = Path(source).with_name("demo.json")
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                meta = {}
            info["person"] = str(meta.get("person", "")).strip()
            info["canary"] = str(meta.get("canary", "")).strip()
            terms = meta.get("canary_terms") or []
            info["canary_terms"] = [str(x).strip() for x in terms if str(x).strip()]
            info["blurb"] = str(meta.get("blurb", "")).strip()
        if not info["person"]:
            return info
        from .corpus import surname

        needle = surname(info["person"]) or info["person"]
        if len(needle) < 3:
            return info
        try:
            with open_store() as store:
                info["loaded"] = store.text_contains(needle)
        except Exception:  # noqa: BLE001 - a status hint must never 500
            pass
        # Counts from the shipped file, not from whatever is loaded now, so the
        # demo advertises its own size even while another corpus is indexed.
        try:
            with ChunkStore(Path(source)) as shipped:
                stats = shipped.stats()
            info["pages"] = stats.get("documents")
            info["chunks"] = stats.get("chunks")
        except Exception:  # noqa: BLE001
            pass
        return info

    def _safe_embedder(settings_now: Settings):
        """The configured embedder, falling back to offline rather than 500ing."""
        try:
            return get_embedder(settings_now)
        except Exception:  # noqa: BLE001 - status must work without keys
            from .embeddings import HashEmbedder

            return HashEmbedder()

    # -- corpus -----------------------------------------------------------

    @api.post("/api/upload")
    async def upload(files: list[UploadFile]):
        """Accept text pages or a zip of them, writing into the corpus directory."""
        settings_now = current()
        target = settings_now.corpus_dir
        target.mkdir(parents=True, exist_ok=True)
        written = 0
        skipped: list[str] = []
        total_bytes = 0

        for upload_file in files:
            payload = await upload_file.read()
            total_bytes += len(payload)
            if total_bytes > MAX_UPLOAD_BYTES:
                raise HTTPException(413, f"upload exceeds {MAX_UPLOAD_BYTES // 1048576} MB")
            name = Path(upload_file.filename or "upload").name

            if name.lower().endswith(".zip"):
                try:
                    archive = zipfile.ZipFile(io.BytesIO(payload))
                except zipfile.BadZipFile:
                    skipped.append(f"{name}: not a valid zip")
                    continue
                for index, member in enumerate(archive.namelist()):
                    if index >= MAX_ZIP_MEMBERS:
                        skipped.append(f"{name}: stopped at {MAX_ZIP_MEMBERS} members")
                        break
                    safe = _safe_member_name(member)
                    if safe is None:
                        skipped.append(member)
                        continue
                    destination = _unique_path(target, safe)
                    with archive.open(member) as source:
                        destination.write_bytes(source.read())
                    written += 1
                continue

            if Path(name).suffix.lower() not in SUPPORTED_SUFFIXES:
                skipped.append(f"{name}: unsupported type")
                continue
            destination = _unique_path(
                target, f"{slugify(Path(name).stem, max_length=70)}{Path(name).suffix.lower()}"
            )
            destination.write_bytes(payload)
            written += 1

        return {"written": written, "skipped": skipped[:50], "corpus_dir": str(target)}

    @api.post("/api/ingest")
    def start_ingest(request: IngestRequest):
        settings_now = current()

        def work(job: Job):
            embedder = get_embedder(settings_now)

            def progress(title: str, index: int, total: int) -> None:
                job.progress = {"current": index, "total": total, "label": title[:120]}

            with _write_lock, open_store() as store:
                report = ingest(
                    store,
                    embedder,
                    [settings_now.corpus_dir],
                    settings=settings_now,
                    force=request.force,
                    progress=progress,
                )
                return {"ingest": report.to_log(), "corpus": store.stats()}

        return {"job": jobs.start("ingest", work).public()}

    @api.post("/api/reset")
    def reset(request: ResetRequest | None = None):
        """Empty the index, and optionally the uploaded pages with it.

        Starting a new subject means starting from an empty corpus: pages left
        over from the last person would be retrieved and cited for this one,
        which is exactly the contamination the relevance gate cannot see.
        """
        request = request or ResetRequest()
        removed = 0
        settings_now = current()
        with _write_lock, open_store() as store:
            store.clear()
            if request.corpus and settings_now.corpus_dir.is_dir():
                for path in sorted(settings_now.corpus_dir.rglob("*")):
                    if path.is_file():
                        path.unlink()
                        removed += 1
        return {"ok": True, "index_cleared": True, "pages_removed": removed}

    # -- running ----------------------------------------------------------

    @api.post("/api/run")
    def start_run(request: RunRequest):
        settings_now = current()
        overrides: dict = {}
        if request.top_k:
            overrides["top_k"] = request.top_k
        if request.min_dense_score is not None:
            overrides["min_dense_score"] = request.min_dense_score
        if request.min_coverage is not None:
            overrides["min_coverage"] = request.min_coverage
        effective = settings_now.with_overrides(**overrides) if overrides else settings_now

        with open_store() as store:
            if store.count_chunks() == 0:
                raise HTTPException(400, "the index is empty: upload a corpus and ingest first")
            probe = build_retriever(
                store, _safe_embedder(effective), effective, subject=request.person
            )
            coverage = probe.corpus_subject_report()
        if coverage["documents"] and not coverage["documents_mentioning_subject"]:
            raise HTTPException(
                400,
                f"none of the {coverage['documents']} page(s) in the index mention "
                f"{request.person!r}. This corpus is about somebody else: press "
                "'Start over', then upload pages for this person and ingest again.",
            )

        def work(job: Job):
            embedder = get_embedder(effective)
            llm = get_llm(effective)
            done = 0

            def on_result(result) -> None:
                nonlocal done
                done += 1
                job.progress = {
                    "current": done,
                    "total": 20,
                    "label": f"{result.query.id}: {result.query.text[:90]}",
                }

            with open_store() as store:
                outcome = run_all(
                    store,
                    embedder,
                    llm,
                    request.person,
                    effective,
                    canary_question=request.canary_question,
                    canary_terms=request.canary_terms,
                    on_result=on_result,
                )
            job.progress = {"current": 20, "total": 20, "label": "weaving the story"}
            return {
                "run_id": outcome.run_id,
                "person": outcome.person,
                "summary": outcome.summary,
                "story": outcome.story.text if outcome.story else "",
                "story_audit": outcome.story.audit.to_log() if outcome.story and outcome.story.audit else None,
                "answers": [
                    {
                        "query_id": r.query.id,
                        "section": r.query.section,
                        "question": r.query.text,
                        "answer": r.answer,
                        "refused": r.refused,
                        "llm_called": r.llm_called,
                        "chunk_ids": r.chunk_ids,
                        "retrieved": [i.to_log() for i in r.retrieved],
                        "audit": r.audit.to_log() if r.audit else None,
                        "prompt": r.prompt.to_log() if r.prompt else None,
                    }
                    for r in outcome.results
                ],
                "canary": outcome.canary.to_log() if outcome.canary else None,
                "log_dir": str(outcome.log_dir),
            }

        return {"job": jobs.start("run", work).public()}

    @api.post("/api/canary")
    def canary(request: CanaryRequest):
        settings_now = current()
        embedder = get_embedder(settings_now)
        llm = get_llm(settings_now)
        with open_store() as store:
            if store.count_chunks() == 0:
                raise HTTPException(400, "the index is empty: upload a corpus and ingest first")
            retriever = build_retriever(
                store, embedder, settings_now, subject=request.person
            )
            result = run_canary(
                request.question, retriever, llm, request.person, settings_now,
                terms=request.terms,
            )
        return result.to_log()

    @api.get("/api/chunks")
    def get_chunks(ids: str = ""):
        """Look up chunk text by ID.

        This is what makes a citation in the UI clickable: the reader can go
        from any sentence straight to the exact passage it claims to come from.
        """
        wanted = [part.strip() for part in ids.split(",") if part.strip()][:50]
        if not wanted:
            return {"chunks": {}}
        with open_store() as store:
            found = store.get_chunks(wanted)
        return {
            "chunks": {
                cid: {
                    "text": row["text"],
                    "title": row.get("title", ""),
                    "source_url": row.get("source_url", ""),
                    "doc_id": row["doc_id"],
                    "ordinal": row["ordinal"],
                    "char_start": row["char_start"],
                    "char_end": row["char_end"],
                }
                for cid, row in found.items()
            },
            "missing": [cid for cid in wanted if cid not in found],
        }

    @api.get("/api/jobs/{job_id}")
    def job_status(job_id: str):
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "no such job")
        return job.public()

    # -- logs -------------------------------------------------------------

    @api.get("/api/runs")
    def list_runs():
        return {"runs": RunLog.list_runs(current().logs_dir)}

    @api.get("/api/runs/{run_id}")
    def get_run(run_id: str):
        log = _require_run(current(), run_id)
        return {
            "run": log.read_header(),
            "queries": list(log.iter_query_records()),
            "story": log.read_story(),
            "files": log.files(),
        }

    @api.get("/api/runs/{run_id}/files/{name}")
    def get_run_file(run_id: str, name: str):
        log = _require_run(current(), run_id)
        safe = Path(name).name
        path = log.dir / safe
        if not path.is_file():
            raise HTTPException(404, "no such file")
        if safe.endswith((".json", ".jsonl")):
            # .jsonl comes back as a JSON array, so the browser can render the
            # whole query log without the client parsing lines itself.
            return JSONResponse(content=_read_json(path))
        return PlainTextResponse(path.read_text(encoding="utf-8"))

    return api


def _unique_path(directory: Path, name: str) -> Path:
    """A path in ``directory`` that does not exist yet."""
    candidate = directory / name
    if not candidate.exists():
        return candidate
    stem, suffix = Path(name).stem, Path(name).suffix
    for counter in range(1, 10000):
        candidate = directory / f"{stem}-{counter}{suffix}"
        if not candidate.exists():
            return candidate
    raise HTTPException(507, "too many files with that name")  # pragma: no cover


def _require_run(settings: Settings, run_id: str) -> RunLog:
    safe = Path(run_id).name
    directory = settings.logs_dir / safe
    if not directory.is_dir():
        raise HTTPException(404, "no such run")
    return RunLog(settings.logs_dir, safe)


def _read_json(path: Path):
    import json

    text = path.read_text(encoding="utf-8")
    if path.name.endswith(".jsonl"):
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    return json.loads(text)


app = create_app()
