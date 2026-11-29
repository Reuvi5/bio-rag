"""Orchestration: ingest a corpus, run the 20 queries, weave, audit, log.

The one rule the whole module exists to enforce: **when retrieval returns
nothing, no model is called.** The answer is the refusal string, produced by
this code rather than requested from a model that might feel helpful. That
turns "not in the sources" from a hoped-for behaviour into a property of the
control flow, and it is what makes the canary test pass reliably.
"""

from __future__ import annotations

import html
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Iterator, Sequence

from .chunking import chunk_document, document_id
from .config import Settings
from .grounding import AuditReport, audit_text, is_refusal
from .llm import LLMClient, LLMResponse
from .prompts import NOT_IN_SOURCES, Prompt, build_answer_prompt, build_story_prompt
from .queries import SECTION_ORDER, Query, render_queries
from .retrieval import RetrievalGate, Retrieved, Retriever, similarity_baseline
from .runlog import RunLog, new_run_id
from .store import ChunkStore, DocumentRecord
from .textutil import content_tokens

__all__ = [
    "SUPPORTED_SUFFIXES",
    "IngestReport",
    "QueryResult",
    "StoryResult",
    "RunResult",
    "CanaryResult",
    "load_documents",
    "ingest",
    "build_retriever",
    "run_queries",
    "weave_story",
    "run_all",
    "run_canary",
    "corpus_mentions",
]

SUPPORTED_SUFFIXES = (".txt", ".md", ".json", ".jsonl", ".html", ".htm")

_SCRIPT_STYLE = re.compile(r"<(script|style)\b.*?</\1>", re.IGNORECASE | re.DOTALL)
_TAG = re.compile(r"<[^>]+>")
_PROGRESS = Callable[[str, int, int], None]


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------


def _strip_html(raw: str) -> str:
    text = _SCRIPT_STYLE.sub(" ", raw)
    text = re.sub(r"<(p|br|div|li|h[1-6]|tr)\b[^>]*>", "\n", text, flags=re.IGNORECASE)
    text = _TAG.sub(" ", text)
    return html.unescape(text)


def _record_from_mapping(data: dict, path: Path) -> DocumentRecord | None:
    text = data.get("text") or data.get("content") or data.get("extract") or ""
    if not str(text).strip():
        return None
    title = str(data.get("title") or data.get("name") or path.stem)
    url = str(data.get("url") or data.get("source_url") or "")
    meta = {k: v for k, v in data.items() if k not in {"text", "content", "extract"}}
    return DocumentRecord(
        doc_id=document_id(title=title, path=str(path), text=str(text)),
        title=title,
        source_url=url,
        source_path=str(path),
        text=str(text),
        metadata=meta,
    )


def load_documents(path: str | Path) -> Iterator[DocumentRecord]:
    """Yield one :class:`DocumentRecord` per page found at ``path``.

    ``path`` may be a single file or a directory walked recursively. Supported:
    plain text and markdown; HTML, which is stripped to text; JSON holding one
    page object or a list of them; and JSON Lines, one page per line. A JSON
    page is expected to carry ``text`` plus optional ``title`` and ``url``,
    which is the shape :mod:`app.corpus` writes.
    """
    path = Path(path)
    if path.is_dir():
        for child in sorted(path.rglob("*")):
            if child.is_file() and child.suffix.lower() in SUPPORTED_SUFFIXES:
                yield from load_documents(child)
        return
    if not path.is_file():
        raise FileNotFoundError(f"no such corpus path: {path}")

    suffix = path.suffix.lower()
    raw = path.read_text(encoding="utf-8", errors="replace")

    if suffix == ".jsonl":
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(data, dict):
                record = _record_from_mapping(data, path)
                if record:
                    yield record
        return

    if suffix == ".json":
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return
        items = data if isinstance(data, list) else [data]
        for item in items:
            if isinstance(item, dict):
                record = _record_from_mapping(item, path)
                if record:
                    yield record
        return

    text = _strip_html(raw) if suffix in {".html", ".htm"} else raw
    if not text.strip():
        return
    title = path.stem.replace("_", " ").replace("-", " ").strip()
    yield DocumentRecord(
        doc_id=document_id(title=title, path=str(path), text=text),
        title=title,
        source_url="",
        source_path=str(path),
        text=text,
        metadata={"suffix": suffix},
    )


# --------------------------------------------------------------------------
# ingest
# --------------------------------------------------------------------------


@dataclass
class IngestReport:
    documents_seen: int = 0
    documents_written: int = 0
    documents_skipped: int = 0
    documents_empty: int = 0
    chunks_written: int = 0
    baseline: dict = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    def to_log(self) -> dict:
        return {
            "documents_seen": self.documents_seen,
            "documents_written": self.documents_written,
            "documents_skipped": self.documents_skipped,
            "documents_empty": self.documents_empty,
            "chunks_written": self.chunks_written,
            "baseline": self.baseline,
            "errors": self.errors[:50],
        }


def ingest(
    store: ChunkStore,
    embedder,
    sources: Iterable[str | Path],
    *,
    settings: Settings | None = None,
    force: bool = False,
    batch_size: int = 64,
    progress: _PROGRESS | None = None,
) -> IngestReport:
    """Chunk, embed and store every page found under ``sources``.

    A page whose content hash already matches the stored one is skipped unless
    ``force`` is set, so re-running ingest after adding 50 pages costs 50 pages
    of embedding rather than the whole corpus.

    After writing, the similarity baseline is recalculated and stored. That is
    what calibrates the relevance gate for this corpus and this embedder.
    """
    settings = settings or Settings()
    store.bind_embedder(embedder)
    report = IngestReport()

    records: list[DocumentRecord] = []
    for source in sources:
        try:
            records.extend(load_documents(source))
        except (FileNotFoundError, OSError) as exc:
            report.errors.append(f"{source}: {exc}")
    report.documents_seen = len(records)

    pending: list[tuple[DocumentRecord, list]] = []
    total = len(records)
    for index, record in enumerate(records, start=1):
        if progress:
            progress(record.title or record.doc_id, index, total)
        if not force and store.document_sha(record.doc_id) == record.sha256:
            report.documents_skipped += 1
            continue
        _, chunks = chunk_document(
            record.text,
            doc_id=record.doc_id,
            title=record.title,
            source_url=record.source_url,
            mode=settings.chunk_mode,
            target_words=settings.chunk_target_words,
            overlap_words=settings.chunk_overlap_words,
            paragraph_min_words=settings.paragraph_min_words,
            paragraph_max_words=settings.paragraph_max_words,
        )
        if not chunks:
            report.documents_empty += 1
            continue
        pending.append((record, chunks))

        # Embed in batches that may span documents, then write per document.
        if sum(len(c) for _, c in pending) >= batch_size:
            report = _flush(store, embedder, pending, report)
            pending = []

    if pending:
        report = _flush(store, embedder, pending, report)

    _, matrix = store.matrix()
    report.baseline = similarity_baseline(matrix)
    store.set_meta("similarity_baseline", report.baseline)
    store.set_meta(
        "chunking",
        {
            "mode": settings.chunk_mode,
            "target_words": settings.chunk_target_words,
            "overlap_words": settings.chunk_overlap_words,
            "paragraph_min_words": settings.paragraph_min_words,
            "paragraph_max_words": settings.paragraph_max_words,
        },
    )
    return report


def _flush(store, embedder, pending, report: IngestReport) -> IngestReport:
    texts = [chunk.text for _, chunks in pending for chunk in chunks]
    vectors = embedder.embed_documents(texts)
    offset = 0
    for record, chunks in pending:
        slice_ = vectors[offset : offset + len(chunks)]
        offset += len(chunks)
        report.chunks_written += store.add_document(record, chunks, slice_)
        report.documents_written += 1
    return report


def build_retriever(
    store: ChunkStore, embedder, settings: Settings, *, subject: str = ""
) -> Retriever:
    """A retriever whose gate is wired to settings and to the stored baseline.

    Passing ``subject`` keeps the person's own name out of the gate decision;
    see :class:`~app.retrieval.Retriever`.
    """
    gate = RetrievalGate(
        min_dense=settings.min_dense_score,
        min_coverage=settings.min_coverage,
        dense_z=settings.dense_z,
        baseline=store.get_meta("similarity_baseline") or {"mean": 0.0, "std": 0.0, "n": 0},
    )
    return Retriever(store, embedder, gate, subject=subject)


# --------------------------------------------------------------------------
# querying
# --------------------------------------------------------------------------


@dataclass
class QueryResult:
    """Everything that happened for one of the 20 queries."""

    query: Query
    retrieved: list[Retrieved] = field(default_factory=list)
    prompt: Prompt | None = None
    response: LLMResponse | None = None
    answer: str = ""
    audit: AuditReport | None = None
    llm_called: bool = False
    refused: bool = False

    @property
    def chunk_ids(self) -> list[str]:
        return [item.chunk_id for item in self.retrieved]

    def to_log(self) -> dict:
        return {
            "query_id": self.query.id,
            "section": self.query.section,
            "question": self.query.text,
            "template": self.query.template,
            "retrieved_chunk_ids": self.chunk_ids,
            "retrieved": [item.to_log() for item in self.retrieved],
            "prompt": self.prompt.to_log() if self.prompt else None,
            "llm_called": self.llm_called,
            "response": self.response.to_log() if self.response else None,
            "answer": self.answer,
            "refused": self.refused,
            "audit": self.audit.to_log() if self.audit else None,
        }


def _chunk_text_map(items: Sequence[Retrieved]) -> dict[str, str]:
    return {item.chunk_id: item.text for item in items}


def answer_query(
    query: Query,
    retriever: Retriever,
    llm: LLMClient,
    person: str,
    settings: Settings,
) -> QueryResult:
    """Retrieve for one query and answer it, or refuse if nothing is relevant."""
    retrieved = retriever.search_query(query.text, query.probes, top_k=settings.top_k)
    result = QueryResult(query=query, retrieved=retrieved)

    if not retrieved:
        # No model call at all: the refusal is produced here, by code.
        result.answer = NOT_IN_SOURCES
        result.refused = True
        result.audit = audit_text(
            NOT_IN_SOURCES, allowed_chunk_ids=[], chunk_texts={}, label=query.id
        )
        return result

    prompt = build_answer_prompt(person, query.text, retrieved)
    response = llm.complete(prompt, max_tokens=settings.max_answer_tokens)
    result.prompt = prompt
    result.response = response
    result.llm_called = True
    result.answer = response.text.strip()
    result.refused = is_refusal(result.answer)
    result.audit = audit_text(
        result.answer,
        allowed_chunk_ids=prompt.allowed_chunk_ids,
        chunk_texts=_chunk_text_map(retrieved),
        label=query.id,
    )
    return result


def run_queries(
    retriever: Retriever,
    llm: LLMClient,
    person: str,
    settings: Settings,
    *,
    queries: Sequence[Query] | None = None,
    on_result: Callable[[QueryResult], None] | None = None,
) -> list[QueryResult]:
    """Run all 20 queries (or a supplied subset) in order."""
    results: list[QueryResult] = []
    for query in queries or render_queries(person):
        result = answer_query(query, retriever, llm, person, settings)
        results.append(result)
        if on_result:
            on_result(result)
    return results


# --------------------------------------------------------------------------
# weaving
# --------------------------------------------------------------------------


@dataclass
class StoryResult:
    prompt: Prompt | None = None
    response: LLMResponse | None = None
    text: str = ""
    audit: AuditReport | None = None
    sections: list[str] = field(default_factory=list)
    skipped_sections: list[str] = field(default_factory=list)

    def to_log(self) -> dict:
        return {
            "sections": self.sections,
            "skipped_sections": self.skipped_sections,
            "prompt": self.prompt.to_log() if self.prompt else None,
            "response": self.response.to_log() if self.response else None,
            "text": self.text,
            "audit": self.audit.to_log() if self.audit else None,
        }


def _group_by_section(results: Sequence[QueryResult]) -> list[tuple[str, list[Retrieved]]]:
    """Collect retrieved chunks per narrative section, de-duplicated, best first."""
    buckets: dict[str, list[Retrieved]] = {}
    for result in results:
        bucket = buckets.setdefault(result.query.section, [])
        seen = {item.chunk_id for item in bucket}
        for item in result.retrieved:
            if item.chunk_id not in seen:
                bucket.append(item)
                seen.add(item.chunk_id)
    ordered: list[tuple[str, list[Retrieved]]] = []
    for section in SECTION_ORDER:
        if section in buckets:
            items = sorted(buckets[section], key=lambda i: (-i.fused_score, i.chunk_id))
            ordered.append((section, items))
    # Any section not in SECTION_ORDER (future query additions) goes last.
    for section, items in buckets.items():
        if section not in SECTION_ORDER:
            ordered.append((section, items))
    return ordered


def weave_story(
    results: Sequence[QueryResult],
    llm: LLMClient,
    person: str,
    settings: Settings,
) -> StoryResult:
    """Ask the model for one narrative built only from the retrieved chunks."""
    grouped = _group_by_section(results)
    populated = [(name, items) for name, items in grouped if items]
    story = StoryResult(
        sections=[name for name, _ in populated],
        skipped_sections=[name for name, items in grouped if not items],
    )
    if not populated:
        story.text = NOT_IN_SOURCES
        story.audit = audit_text(NOT_IN_SOURCES, allowed_chunk_ids=[], chunk_texts={}, label="story")
        return story

    questions_by_section: dict[str, list[str]] = {}
    for result in results:
        questions_by_section.setdefault(result.query.section, []).append(result.query.text)

    prompt = build_story_prompt(person, populated, questions_by_section=questions_by_section)
    response = llm.complete(prompt, max_tokens=settings.max_story_tokens)
    chunk_texts: dict[str, str] = {}
    for _, items in populated:
        chunk_texts.update(_chunk_text_map(items))

    story.prompt = prompt
    story.response = response
    story.text = response.text.strip()
    story.audit = audit_text(
        story.text,
        allowed_chunk_ids=prompt.allowed_chunk_ids,
        chunk_texts=chunk_texts,
        label="story",
    )
    return story


# --------------------------------------------------------------------------
# canary
# --------------------------------------------------------------------------


@dataclass
class CanaryResult:
    """Did the app refuse a question its corpus cannot answer?"""

    question: str
    answer: str = ""
    passed: bool = False
    retrieved: list[Retrieved] = field(default_factory=list)
    llm_called: bool = False
    audit: AuditReport | None = None
    corpus_hits: dict = field(default_factory=dict)
    note: str = ""

    def to_log(self) -> dict:
        return {
            "question": self.question,
            "answer": self.answer,
            "passed": self.passed,
            "llm_called": self.llm_called,
            "retrieved_chunk_ids": [i.chunk_id for i in self.retrieved],
            "retrieved": [i.to_log() for i in self.retrieved],
            "corpus_hits": self.corpus_hits,
            "audit": self.audit.to_log() if self.audit else None,
            "note": self.note,
        }


def corpus_mentions(store: ChunkStore, terms: Sequence[str]) -> dict:
    """Count chunks containing each term, to *prove* a canary fact is absent.

    A canary test only means something if the fact really is missing from the
    corpus. Rather than taking that on trust, this counts occurrences so the
    write-up can state it.
    """
    wanted = {t.lower(): 0 for t in terms if t and t.strip()}
    if not wanted:
        return {}
    for row in store.iter_chunks():
        tokens = set(content_tokens(row["text"]))
        lowered = row["text"].lower()
        for term in wanted:
            parts = term.split()
            hit = term in lowered if len(parts) > 1 else term in tokens
            if hit:
                wanted[term] += 1
    return wanted


def run_canary(
    question: str,
    retriever: Retriever,
    llm: LLMClient,
    person: str,
    settings: Settings,
    *,
    terms: Sequence[str] = (),
) -> CanaryResult:
    """Ask something the corpus should not cover; the only pass is a refusal."""
    retrieved = retriever.search(question, top_k=settings.top_k)
    result = CanaryResult(question=question, retrieved=retrieved)
    if terms:
        result.corpus_hits = corpus_mentions(retriever.store, terms)

    if not retrieved:
        result.answer = NOT_IN_SOURCES
        result.passed = True
        result.note = "nothing cleared the relevance gate, so no model was called"
        result.audit = audit_text(NOT_IN_SOURCES, allowed_chunk_ids=[], chunk_texts={}, label="canary")
        return result

    prompt = build_answer_prompt(person, question, retrieved)
    response = llm.complete(prompt, max_tokens=settings.max_answer_tokens)
    result.llm_called = True
    result.answer = response.text.strip()
    result.passed = is_refusal(result.answer)
    result.audit = audit_text(
        result.answer,
        allowed_chunk_ids=prompt.allowed_chunk_ids,
        chunk_texts=_chunk_text_map(retrieved),
        label="canary",
    )
    result.note = (
        "chunks cleared the gate and the model still refused"
        if result.passed
        else "the model answered from retrieved chunks; check whether the fact is "
        "really absent from the corpus, or tighten the gate"
    )
    return result


# --------------------------------------------------------------------------
# full run
# --------------------------------------------------------------------------


@dataclass
class RunResult:
    run_id: str
    person: str
    results: list[QueryResult] = field(default_factory=list)
    story: StoryResult | None = None
    canary: CanaryResult | None = None
    log_dir: Path | None = None
    summary: dict = field(default_factory=dict)

    def to_log(self) -> dict:
        return {
            "run_id": self.run_id,
            "person": self.person,
            "summary": self.summary,
            "log_dir": str(self.log_dir) if self.log_dir else None,
        }


def _summarise(results: Sequence[QueryResult], story: StoryResult | None) -> dict:
    audits = [r.audit for r in results if r.audit]
    flagged = sum(len(a.flagged) for a in audits)
    claims = sum(a.n_claims for a in audits)
    traceable = sum(a.traceable for a in audits)
    counts: dict[str, int] = {}
    for audit in audits:
        for status, n in audit.counts.items():
            counts[status] = counts.get(status, 0) + n
    summary = {
        "queries_run": len(results),
        "queries_refused": sum(1 for r in results if r.refused),
        "queries_with_no_retrieval": sum(1 for r in results if not r.retrieved),
        "llm_calls": sum(1 for r in results if r.llm_called),
        "unique_chunks_used": len({cid for r in results for cid in r.chunk_ids}),
        "answer_sentence_counts": counts,
        "answer_claims": claims,
        "answer_traceable": traceable,
        "answer_trace_rate": round(traceable / claims, 4) if claims else 1.0,
        "answer_flagged": flagged,
    }
    if story and story.audit:
        summary.update(
            {
                "story_sections": story.sections,
                "story_claims": story.audit.n_claims,
                "story_traceable": story.audit.traceable,
                "story_trace_rate": round(story.audit.trace_rate, 4),
                "story_flagged": len(story.audit.flagged),
                "story_clean": story.audit.clean,
            }
        )
    return summary


def _audit_markdown(person: str, results: Sequence[QueryResult], story: StoryResult | None) -> str:
    lines = [
        f"# Grounding audit: {person}",
        "",
        "Every sentence the app generated, checked against the chunks that were",
        "retrieved for it. `uncited` means the sentence cites nothing and may come",
        "from the model's training data. `unknown_citation` means it cites an ID",
        "that was never retrieved. `weak_support` means the citation is real but",
        "few of the sentence's content words appear in the cited chunk.",
        "",
        "## Story",
        "",
    ]
    lines.append(story.audit.to_markdown() if story and story.audit else "_no story generated_")
    lines.append("")
    lines.append("## The 20 queries")
    lines.append("")
    for result in results:
        lines.append(f"**{result.query.id}** {result.query.text}")
        lines.append("")
        lines.append(
            f"- retrieved: {len(result.retrieved)} chunk(s) "
            f"{', '.join('`' + c + '`' for c in result.chunk_ids) or '_none_'}"
        )
        lines.append(f"- model called: {'yes' if result.llm_called else 'no'}")
        lines.append(f"- answer: {result.answer or '_empty_'}")
        lines.append("")
        if result.audit:
            lines.append(result.audit.to_markdown())
    return "\n".join(lines)


def run_all(
    store: ChunkStore,
    embedder,
    llm: LLMClient,
    person: str,
    settings: Settings,
    *,
    canary_question: str = "",
    canary_terms: Sequence[str] = (),
    log_root: str | Path | None = None,
    on_result: Callable[[QueryResult], None] | None = None,
) -> RunResult:
    """Run the whole assignment for one person and write a complete run log."""
    retriever = build_retriever(store, embedder, settings, subject=person)
    run_id = new_run_id(person)
    log = RunLog(
        log_root or settings.logs_dir,
        run_id,
        secrets=settings.secret_values(),
        unique=True,
    )
    run_id = log.run_id
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    log.write_header(
        {
            "run_id": run_id,
            "person": person,
            "started_at": started,
            "settings": settings.public(),
            "embedder": {
                "provider": getattr(embedder, "name", "?"),
                "model": getattr(embedder, "model", "?"),
                "dim": getattr(embedder, "dim", 0),
            },
            "llm": {
                "provider": getattr(llm, "name", "?"),
                "model": getattr(llm, "model", "?"),
            },
            "corpus": store.stats(),
            "subject_coverage": retriever.corpus_subject_report(),
            "gate": retriever.gate.describe(),
            "queries": [
                {"id": q.id, "section": q.section, "text": q.text}
                for q in render_queries(person)
            ],
        }
    )

    def _log_and_forward(result: QueryResult) -> None:
        log.log_query(result.to_log())
        if on_result:
            on_result(result)

    results = run_queries(retriever, llm, person, settings, on_result=_log_and_forward)
    story = weave_story(results, llm, person, settings)
    log.log_story(story.to_log())
    log.write_text("story.md", f"# {person}\n\n{story.text}\n")
    log.write_text("audit.md", _audit_markdown(person, results, story))

    canary: CanaryResult | None = None
    if canary_question:
        canary = run_canary(
            canary_question, retriever, llm, person, settings, terms=canary_terms
        )
        log.dump_json("canary.json", canary.to_log())

    summary = _summarise(results, story)
    if canary:
        summary["canary"] = {
            "question": canary.question,
            "passed": canary.passed,
            "answer": canary.answer,
            "corpus_hits": canary.corpus_hits,
        }
    coverage = retriever.corpus_subject_report()
    summary["subject_coverage"] = coverage
    if coverage["documents"] and not coverage["documents_mentioning_subject"]:
        summary["warning"] = (
            f"none of the {coverage['documents']} documents in the index mention "
            f"{person!r}. The corpus is about somebody else, so every query was "
            "refused. Clear the corpus and upload pages for this person."
        )
    summary["finished_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    log.finish(summary)

    return RunResult(
        run_id=run_id,
        person=person,
        results=results,
        story=story,
        canary=canary,
        log_dir=log.dir,
        summary=summary,
    )
