"""Command line interface.

    python -m app.cli fetch  --person "Benjamin Franklin" --pages 500
    python -m app.cli ingest
    python -m app.cli run    --person "Benjamin Franklin" \
                             --canary "What did Franklin say about the Gulf Stream?"
    python -m app.cli canary --person "Benjamin Franklin" --question "..."
    python -m app.cli verify --run 2026-11-24T18-05-11Z-benjamin-franklin
    python -m app.cli stats
    python -m app.cli reset
    python -m app.cli serve
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import Settings
from .corpus import CorpusFetcher, prune_corpus
from .embeddings import get_embedder
from .grounding import audit_text
from .gutenberg import GutenbergFetcher, paginate_local_book
from .wikisource import WikisourceFetcher
from .llm import get_llm
from .pipeline import build_retriever, ingest, run_all, run_canary
from .prompts import parse_snippets
from .runlog import RunLog
from .store import ChunkStore


def _settings(args) -> Settings:
    settings = Settings.from_env()
    if getattr(args, "data", None):
        settings.data_dir = Path(args.data)
    if getattr(args, "top_k", None):
        settings.top_k = args.top_k
    settings.ensure_dirs()
    return settings


def _open_store(settings: Settings) -> ChunkStore:
    return ChunkStore(settings.index_path)


# --------------------------------------------------------------------------
# commands
# --------------------------------------------------------------------------


def cmd_fetch(args) -> int:
    settings = _settings(args)
    out = Path(args.out) if args.out else settings.corpus_dir
    fetcher = CorpusFetcher(
        out,
        delay=args.delay,
        min_mentions=args.min_mentions,
        min_full_name=args.min_full_name,
        min_density=args.min_density,
    )

    def progress(done: int, target: int, title: str) -> None:
        print(f"  [{done:>4}/{target}] {title[:90]}", flush=True)

    print(f"Fetching up to {args.pages} pages about {args.person} into {out}")
    report = fetcher.fetch_corpus(
        args.person, target_pages=args.pages, max_hops=args.hops, on_page=progress
    )
    print(json.dumps(report.to_dict(), indent=2))
    if report.total_pages < args.pages:
        print(
            f"\nWARNING: {report.total_pages} pages, below the {args.pages} target. "
            "Try --hops 3 or --min-mentions 1.",
            file=sys.stderr,
        )
    return 0


def cmd_gutenberg(args) -> int:
    settings = _settings(args)
    out = Path(args.out) if args.out else settings.corpus_dir
    ids = [int(i) for i in (args.ids or "").replace(",", " ").split() if i.strip().isdigit()]
    fetcher = GutenbergFetcher(
        out, delay=args.delay, page_words=args.page_words
    )

    def progress(done: int, target: int, label: str) -> None:
        print(f"  [{done:>4}/{target}] {label[:90]}", flush=True)

    print(f"Fetching up to {args.pages} Gutenberg pages about {args.person} into {out}")
    report = fetcher.fetch_corpus(
        args.person,
        target_pages=args.pages,
        book_ids=ids,
        max_books=args.max_books,
        on_page=progress,
    )
    print(json.dumps(report.to_dict(), indent=2))
    if report.titles:
        print("\nBooks used:")
        for title in report.titles:
            print(f"  - {title}")
    return 0


def cmd_wikisource(args) -> int:
    settings = _settings(args)
    out = Path(args.out) if args.out else settings.corpus_dir
    fetcher = WikisourceFetcher(out, delay=args.delay, page_words=args.page_words)

    def progress(done: int, target: int, label: str) -> None:
        print(f"  [{done:>4}/{target}] {label[:90]}", flush=True)

    print(f"Fetching up to {args.pages} Wikisource pages by {args.person} into {out}")
    report = fetcher.fetch_corpus(args.person, target_pages=args.pages, on_page=progress)
    print(json.dumps(report.to_dict(), indent=2))
    if report.titles:
        print("\nWorks used:")
        for title in report.titles:
            print(f"  - {title}")
    return 0


def cmd_paginate(args) -> int:
    settings = _settings(args)
    out = Path(args.out) if args.out else settings.corpus_dir
    total = 0
    for name in args.file:
        path = Path(name)
        if not path.is_file():
            print(f"  missing: {path}", file=sys.stderr)
            continue
        book, pages = paginate_local_book(
            path, out, page_words=args.page_words, min_page_chars=args.min_page_chars
        )
        total += pages
        author = ", ".join(book.authors) or "unknown author"
        print(f"  {pages:>4} pages  {book.title} ({author})")
    print(f"\nwrote {total} pages into {out}")
    return 0


def cmd_prune(args) -> int:
    settings = _settings(args)
    corpus = Path(args.path) if args.path else settings.corpus_dir
    report = prune_corpus(
        corpus,
        args.person,
        min_mentions=args.min_mentions,
        min_full_name=args.min_full_name,
        min_density=args.min_density,
        min_chars=args.min_chars,
        dry_run=args.dry_run,
    )
    print(json.dumps(report.to_dict(), indent=2))
    verb = "would move" if args.dry_run else "moved"
    print(
        f"\nchecked {report.checked}, kept {report.kept}, {verb} "
        f"{len(report.rejected)} to {report.destination}"
    )
    if args.dry_run:
        print("Dry run: nothing was moved. Re-run without --dry-run to apply.")
    return 0


def cmd_ingest(args) -> int:
    settings = _settings(args)
    paths = [Path(p) for p in (args.path or [settings.corpus_dir])]
    embedder = get_embedder(settings)
    with _open_store(settings) as store:
        def progress(title: str, index: int, total: int) -> None:
            if index % 25 == 0 or index == total:
                print(f"  [{index:>4}/{total}] {title[:80]}", flush=True)

        print(f"Ingesting {', '.join(str(p) for p in paths)} with {embedder.name}")
        report = ingest(
            store, embedder, paths, settings=settings, force=args.force, progress=progress
        )
        print(json.dumps(report.to_log(), indent=2))
        print(json.dumps(store.stats(), indent=2, default=str))
    return 0


def cmd_run(args) -> int:
    settings = _settings(args)
    embedder = get_embedder(settings)
    llm = get_llm(settings)
    terms = [t.strip() for t in (args.canary_terms or "").split(",") if t.strip()]
    with _open_store(settings) as store:
        if store.count_chunks() == 0:
            print("Index is empty. Run `ingest` first.", file=sys.stderr)
            return 2
        print(
            f"Running 20 queries for {args.person} "
            f"({store.count_documents()} docs, {store.count_chunks()} chunks, "
            f"embed={embedder.name}, llm={llm.name})"
        )

        def show(result) -> None:
            mark = "--" if result.refused else "ok"
            print(f"  {mark} {result.query.id} {len(result.retrieved)} chunk(s)", flush=True)

        result = run_all(
            store,
            embedder,
            llm,
            args.person,
            settings,
            canary_question=args.canary or "",
            canary_terms=terms,
            on_result=show,
        )
    print("\n" + json.dumps(result.summary, indent=2))
    print(f"\nLogs: {result.log_dir}")
    if args.print_story and result.story:
        print("\n" + "=" * 72 + f"\n{args.person}\n" + "=" * 72)
        print(result.story.text)
    return 0


def cmd_canary(args) -> int:
    settings = _settings(args)
    embedder = get_embedder(settings)
    llm = get_llm(settings)
    terms = [t.strip() for t in (args.terms or "").split(",") if t.strip()]
    with _open_store(settings) as store:
        retriever = build_retriever(store, embedder, settings)
        result = run_canary(
            args.question, retriever, llm, args.person, settings, terms=terms
        )
    print(json.dumps(result.to_log(), indent=2))
    print(f"\ncanary: {'PASS' if result.passed else 'FAIL'} -- {result.note}")
    return 0 if result.passed else 1


def cmd_verify(args) -> int:
    """Re-derive the audit from the log files alone.

    Nothing from the live index is used: the chunk text comes back out of the
    logged prompt. If these numbers match ``run.json``, the logs are
    self-consistent and a marker can reproduce the review independently.
    """
    settings = _settings(args)
    run_id = args.run or (RunLog.list_runs(settings.logs_dir) or [None])[0]
    if not run_id:
        print(f"No runs found under {settings.logs_dir}", file=sys.stderr)
        return 2
    log = RunLog(settings.logs_dir, run_id)
    header = log.read_header()
    print(f"# Verifying {run_id}\n")
    print(f"person: {header.get('person')}")
    print(f"corpus: {json.dumps(header.get('corpus', {}), default=str)}\n")

    totals = {"claims": 0, "traceable": 0, "flagged": 0, "mismatch": 0}
    for record in log.iter_query_records():
        prompt = record.get("prompt") or {}
        chunk_texts = parse_snippets(prompt.get("user", ""))
        allowed = prompt.get("allowed_chunk_ids") or []
        report = audit_text(
            record.get("answer", ""),
            allowed_chunk_ids=allowed,
            chunk_texts=chunk_texts or None,
            label=record.get("query_id", "?"),
        )
        logged = (record.get("audit") or {}).get("counts", {})
        if logged and logged != report.counts:
            totals["mismatch"] += 1
            print(f"MISMATCH {record.get('query_id')}: logged {logged} vs recomputed {report.counts}")
        totals["claims"] += report.n_claims
        totals["traceable"] += report.traceable
        totals["flagged"] += len(report.flagged)
        for sentence in report.flagged:
            print(f"  flag [{record.get('query_id')}] {sentence.status}: {sentence.text[:140]}")

    story = log.read_story()
    story_prompt = (story.get("prompt") or {}) if story else {}
    if story_prompt:
        story_report = audit_text(
            story.get("text", ""),
            allowed_chunk_ids=story_prompt.get("allowed_chunk_ids") or [],
            chunk_texts=parse_snippets(story_prompt.get("user", "")) or None,
            label="story",
        )
        print("\n" + story_report.to_markdown())
        for sentence in story_report.flagged:
            print(f"  flag [story] {sentence.status}: {sentence.text[:140]}")

    rate = totals["traceable"] / totals["claims"] if totals["claims"] else 1.0
    print(
        f"\nanswers: {totals['traceable']}/{totals['claims']} claims traceable "
        f"({rate * 100:.1f}%), {totals['flagged']} flagged, "
        f"{totals['mismatch']} record(s) disagreeing with the stored audit"
    )
    return 0 if totals["mismatch"] == 0 else 1


def cmd_stats(args) -> int:
    """Index contents, and the configuration actually in force.

    The second half is the one people need: it reports which providers
    resolved and whether a key was found, without ever printing the key, so a
    stray quote or a misplaced line in .env shows up here rather than as a
    failed API call twenty queries into a run.
    """
    settings = _settings(args)
    public = settings.public()

    print("== configuration ==")
    print(f"  chunking    : {public['chunk_mode']} "
          f"(merge under {public['paragraph_min_words']} words, "
          f"split over {public['paragraph_max_words']})")
    print(f"  embeddings  : {public['embed_provider']}"
          f"{' ' + public['embed_model'] if public['embed_model'] else ''}"
          f"{' via ' + public['embed_base_url'] if public['embed_base_url'] else ''}")
    print(f"  generation  : {public['llm_provider']}"
          f"{' ' + public['llm_model'] if public['llm_model'] else ''}"
          f"{' via ' + public['llm_base_url'] if public['llm_base_url'] else ''}")
    for label, field in (
        ("anthropic", "anthropic_api_key_present"),
        ("openai", "openai_api_key_present"),
        ("voyage", "voyage_api_key_present"),
    ):
        print(f"  {label + ' key':12}: {'found' if public[field] else 'not set'}")

    needs_key = {"openai": "openai", "anthropic": "anthropic"}
    problems: list[str] = []
    llm_needs = needs_key.get(settings.llm_provider.lower())
    if llm_needs and not public[f"{llm_needs}_api_key_present"] and not settings.llm_base_url:
        problems.append(
            f"generation is set to {settings.llm_provider} but no "
            f"{llm_needs.upper()}_API_KEY was found in .env"
        )
    embed_needs = {"openai": "openai", "voyage": "voyage"}.get(
        settings.embed_provider.lower()
    )
    if embed_needs and not public[f"{embed_needs}_api_key_present"] and not settings.embed_base_url:
        problems.append(
            f"embeddings are set to {settings.embed_provider} but no "
            f"{embed_needs.upper()}_API_KEY was found in .env"
        )

    print("\n== index ==")
    with _open_store(settings) as store:
        stats = store.stats()
        print(f"  documents   : {stats['documents']}")
        print(f"  chunks      : {stats['chunks']}")
        print(f"  words       : {stats['words']:,}")
        stored = stats.get("embedding")
        if stored:
            print(f"  built with  : {stored['provider']} {stored['model']} ({stored['dim']}d)")
            live_provider = settings.embed_provider.lower()
            if stats["chunks"] and stored["provider"] != live_provider:
                problems.append(
                    f"the index was built with {stored['provider']} embeddings but "
                    f"{live_provider} is configured now; run `reset` then `ingest`"
                )
        corpus_files = (
            sum(1 for p in settings.corpus_dir.rglob("*") if p.is_file())
            if settings.corpus_dir.is_dir()
            else 0
        )
        print(f"  pages on disk: {corpus_files}")
        runs = RunLog.list_runs(settings.logs_dir)
        print(f"  past runs   : {len(runs)}")
        for run in runs[:5]:
            print(f"      {run}")

    if problems:
        print("\n== problems ==")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    print("\nready" if stats["chunks"] else "\nno chunks yet: upload pages, then `ingest`")
    return 0


def cmd_reset(args) -> int:
    settings = _settings(args)
    with _open_store(settings) as store:
        store.clear()
    if not args.corpus:
        print(f"Cleared {settings.index_path}. Corpus files on disk were left alone.")
        print("Pass --corpus to delete the pages too, before ingesting another person.")
        return 0
    # The web app has always been able to do this and the CLI could not, so
    # paginating a second book on top of the first silently doubled the corpus:
    # 663 pages became 1327, every page of the first book still in it.
    removed = 0
    if settings.corpus_dir.is_dir():
        for path in sorted(settings.corpus_dir.rglob("*")):
            if path.is_file():
                path.unlink()
                removed += 1
    print(f"Cleared {settings.index_path} and deleted {removed} corpus page(s).")
    return 0


def cmd_serve(args) -> int:
    import uvicorn

    uvicorn.run("app.server:app", host=args.host, port=args.port, reload=args.reload)
    return 0


# --------------------------------------------------------------------------
# parser
# --------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bioweaver", description=__doc__)
    parser.add_argument("--data", help="data directory (default: $BIOWEAVER_DATA or ./data)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("fetch", help="download a corpus about one person from Wikipedia")
    p.add_argument("--person", required=True)
    p.add_argument("--pages", type=int, default=500)
    p.add_argument("--hops", type=int, default=2)
    p.add_argument("--delay", type=float, default=0.2)
    p.add_argument("--min-mentions", dest="min_mentions", type=int, default=2,
                   help="surname mentions required to keep a page (default 2)")
    p.add_argument("--min-full-name", dest="min_full_name", type=int, default=2,
                   help="full-name mentions required to keep a page (default 2); "
                        "this is what keeps out pages that merely share a surname")
    p.add_argument("--min-density", dest="min_density", type=float, default=0.0,
                   help="surname mentions per 1000 words required (default 0, off); "
                        "2.0 trades a few real pages for much better precision")
    p.add_argument("--out")
    p.set_defaults(func=cmd_fetch)

    p = sub.add_parser("gutenberg",
                       help="add pages from public-domain books by or about the person")
    p.add_argument("--person", required=True)
    p.add_argument("--pages", type=int, default=300)
    p.add_argument("--page-words", dest="page_words", type=int, default=700)
    p.add_argument("--max-books", dest="max_books", type=int, default=24)
    p.add_argument("--ids", help="explicit Gutenberg ebook IDs, comma separated")
    p.add_argument("--delay", type=float, default=0.5)
    p.add_argument("--out")
    p.set_defaults(func=cmd_gutenberg)

    p = sub.add_parser("wikisource",
                       help="add pages from the person's own writings on Wikisource")
    p.add_argument("--person", required=True)
    p.add_argument("--pages", type=int, default=300)
    p.add_argument("--page-words", dest="page_words", type=int, default=700)
    p.add_argument("--delay", type=float, default=0.2)
    p.add_argument("--out")
    p.set_defaults(func=cmd_wikisource)

    p = sub.add_parser("paginate",
                       help="split a downloaded book file into corpus pages")
    p.add_argument("--file", action="append", required=True,
                   help="path to a Gutenberg .txt file (repeatable)")
    p.add_argument("--page-words", dest="page_words", type=int, default=700)
    p.add_argument("--min-page-chars", dest="min_page_chars", type=int, default=400)
    p.add_argument("--out")
    p.set_defaults(func=cmd_paginate)

    p = sub.add_parser("prune",
                       help="re-check a downloaded corpus and set aside off-topic pages")
    p.add_argument("--person", required=True)
    p.add_argument("--path", help="corpus directory (default: data/corpus)")
    p.add_argument("--min-mentions", dest="min_mentions", type=int, default=2)
    p.add_argument("--min-full-name", dest="min_full_name", type=int, default=2)
    p.add_argument("--min-density", dest="min_density", type=float, default=0.0)
    p.add_argument("--min-chars", dest="min_chars", type=int, default=1200)
    p.add_argument("--dry-run", dest="dry_run", action="store_true",
                   help="report what would be moved without moving it")
    p.set_defaults(func=cmd_prune)

    p = sub.add_parser("ingest", help="chunk, embed and store a corpus")
    p.add_argument("--path", action="append", help="file or directory (repeatable)")
    p.add_argument("--force", action="store_true", help="re-embed unchanged documents")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("run", help="run the 20 queries and weave the story")
    p.add_argument("--person", required=True)
    p.add_argument("--canary", help="a true fact absent from the corpus")
    p.add_argument("--canary-terms", dest="canary_terms", help="comma-separated keywords to count")
    p.add_argument("--top-k", dest="top_k", type=int)
    p.add_argument("--print-story", action="store_true")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("canary", help="run a single canary question")
    p.add_argument("--person", required=True)
    p.add_argument("--question", required=True)
    p.add_argument("--terms", help="comma-separated keywords to count in the corpus")
    p.set_defaults(func=cmd_canary)

    p = sub.add_parser("verify", help="re-derive the audit from the log files alone")
    p.add_argument("--run", help="run id (default: most recent)")
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("stats", help="index and run statistics")
    p.set_defaults(func=cmd_stats)

    p = sub.add_parser("reset", help="empty the index")
    p.add_argument(
        "--corpus",
        action="store_true",
        help="delete the corpus pages too (needed before ingesting another person)",
    )
    p.set_defaults(func=cmd_reset)

    p = sub.add_parser("serve", help="run the web app")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--reload", action="store_true")
    p.set_defaults(func=cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
