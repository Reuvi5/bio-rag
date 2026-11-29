"""Corpus pages from Wikisource: the subject's own writings.

This exists because the obvious source for primary texts turned out to be the
unreliable one. Project Gutenberg answers automated downloads with 503 and, at
time of writing, was returning 503 to browsers too. Wikisource holds much of
the same public-domain material, runs on the same Wikimedia infrastructure and
the same MediaWiki API as the Wikipedia crawl in :mod:`app.corpus`, and so is
reachable wherever that crawl already works.

Provenance comes from the ``Author:`` namespace. Every Wikisource author page
lists that author's works, which gives a generic, person-agnostic way to find
primary texts: no titles and no IDs are hard-coded, and the subject stays a
runtime argument. As with :mod:`app.gutenberg`, pages from these works are not
filtered on how often the subject's name appears -- being listed on their own
author page is the relevance test, and a memoir says "I", not "Benjamin
Franklin".
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence
from urllib.parse import quote

from .corpus import DEFAULT_USER_AGENT, FetchReport, keep_title
from .gutenberg import DEFAULT_PAGE_WORDS, paginate
from .textutil import slugify

__all__ = [
    "WIKISOURCE_ENDPOINT",
    "is_reference_work",
    "Work",
    "WikisourceFetcher",
    "wikisource_url",
]

WIKISOURCE_ENDPOINT = "https://en.wikisource.org/w/api.php"

# Author pages cite the reference works their biography came from, and those
# get linked alongside the author's own writing. Six pages of a dictionary of
# English literature is not a primary source for anybody's life.
_REFERENCE_WORK = (
    "dictionary", "encyclopedia", "encyclopaedia", "cyclopaedia", "cyclopedia",
    "gazetteer", "who's who", "men of the time", "appletons'", "national biography",
    "biographical sketches", "bibliography",
)


def is_reference_work(title: str) -> bool:
    """True for a reference work linked as a source rather than as a work."""
    lowered = (title or "").lower()
    return any(marker in lowered for marker in _REFERENCE_WORK)


def wikisource_url(title: str) -> str:
    return f"https://en.wikisource.org/wiki/{quote(title.replace(' ', '_'))}"


@dataclass
class Work:
    """One Wikisource text, possibly one chapter of a larger work."""

    title: str
    text: str = ""
    parent: str = ""

    @property
    def url(self) -> str:
        return wikisource_url(self.title)


def _default_get_json(params: dict, *, attempts: int = 3) -> dict:
    """Call the API, retrying transient failures.

    A long crawl hits DNS and connection hiccups ("nodename nor servname
    provided") that have nothing to do with the page being requested, and
    without a retry each one costs a page.
    """
    import httpx

    last: Exception | None = None
    for attempt in range(attempts):
        try:
            response = httpx.get(
                WIKISOURCE_ENDPOINT,
                params={**params, "format": "json", "formatversion": "2"},
                headers={"User-Agent": DEFAULT_USER_AGENT, "Accept": "application/json"},
                timeout=45.0,
                follow_redirects=True,
            )
            response.raise_for_status()
            return response.json()
        except Exception as exc:  # noqa: BLE001 - retried below
            last = exc
            if attempt < attempts - 1:
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"{last}")


class WikisourceFetcher:
    """Fetch an author's own writings from Wikisource.

    Args:
        out_dir: the corpus directory; filenames are prefixed ``wikisource-``
            so they cannot collide with the other sources.
        get_json: MediaWiki API caller, injected by the tests.
        delay: seconds between requests.
        page_words: target words per corpus page, for splitting long texts.
        min_page_chars: pages shorter than this are dropped as front matter.
        container_chars: a work page shorter than this is treated as a
            container, and its edition links are followed too.
        stub_patience: how many too-short children of one work to tolerate
            before abandoning the rest of them.
    """

    def __init__(
        self,
        out_dir: str | Path,
        *,
        get_json: Callable[[dict], dict] | None = None,
        delay: float = 0.2,
        page_words: int = DEFAULT_PAGE_WORDS,
        min_page_chars: int = 400,
        container_chars: int = 6000,
        stub_patience: int = 8,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.get_json = get_json or _default_get_json
        self.delay = delay
        self.page_words = page_words
        self.min_page_chars = min_page_chars
        self.container_chars = container_chars
        self.stub_patience = stub_patience

    def _sleep(self) -> None:
        if self.delay:
            time.sleep(self.delay)

    # -- catalogue ---------------------------------------------------------

    def author_works(self, person: str, *, limit: int = 300) -> list[str]:
        """Main-namespace works listed on ``Author:<person>``."""
        titles: list[str] = []
        params = {
            "action": "query",
            "prop": "links",
            "titles": f"Author:{person}",
            "plnamespace": 0,
            "pllimit": "max",
        }
        while len(titles) < limit:
            data = self.get_json(params)
            self._sleep()
            for page in data.get("query", {}).get("pages", []) or []:
                if page.get("missing"):
                    return []
                for link in page.get("links", []) or []:
                    name = link.get("title", "")
                    if keep_title(name) and not is_reference_work(name):
                        titles.append(name)
            cont = data.get("continue")
            if not cont:
                break
            params = {**params, **cont}
        return list(dict.fromkeys(titles))[:limit]

    def subpages(self, title: str, *, limit: int = 150) -> list[str]:
        """Chapter subpages of a work, e.g. ``"Some Work/Chapter 3"``.

        Wikisource splits long texts this way, which is convenient: each
        chapter is already a page-sized unit.
        """
        titles: list[str] = []
        params = {
            "action": "query",
            "list": "allpages",
            "apprefix": f"{title}/",
            "apnamespace": 0,
            "aplimit": "max",
        }
        while len(titles) < limit:
            data = self.get_json(params)
            self._sleep()
            for page in data.get("query", {}).get("allpages", []) or []:
                name = page.get("title", "")
                if name and not is_reference_work(name):
                    titles.append(name)
            cont = data.get("continue")
            if not cont:
                break
            params = {**params, **cont}
        return list(dict.fromkeys(titles))[:limit]

    def editions(self, title: str, *, limit: int = 60) -> list[str]:
        """Main-namespace links from a page whose titles extend its own.

        Wikisource puts a work with several published editions behind a
        "versions" page: the editions are separate titles like ``"Some Work
        (1793)"``, not subpages, so a subpage search finds nothing and the
        container itself holds almost no text. That is how the single most
        important text in a corpus can come back as one page. Only links whose
        title begins with the work's own title are followed, so this cannot
        wander off into unrelated pages.
        """
        data = self.get_json(
            {
                "action": "query",
                "prop": "links",
                "titles": title,
                "plnamespace": 0,
                "pllimit": "max",
            }
        )
        self._sleep()
        prefix = title.lower()
        out: list[str] = []
        for page in data.get("query", {}).get("pages", []) or []:
            for link in page.get("links", []) or []:
                name = link.get("title", "")
                lowered = name.lower()
                if (
                    lowered != prefix
                    and lowered.startswith(prefix)
                    and keep_title(name)
                    and not is_reference_work(name)
                ):
                    out.append(name)
        return list(dict.fromkeys(out))[:limit]

    def fetch_text(self, title: str) -> str:
        """Plain-text extract of one Wikisource page."""
        data = self.get_json(
            {
                "action": "query",
                "prop": "extracts",
                "explaintext": 1,
                "redirects": 1,
                "titles": title,
            }
        )
        self._sleep()
        for page in data.get("query", {}).get("pages", []) or []:
            if page.get("missing"):
                continue
            return page.get("extract") or ""
        return ""

    # -- disk --------------------------------------------------------------

    def existing_titles(self) -> set[str]:
        out: set[str] = set()
        for path in self.out_dir.glob("wikisource-*.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                continue
            if isinstance(data, dict) and data.get("work_title"):
                out.add(data["work_title"])
        return out

    def save_pages(self, work: Work, pages: Sequence[str]) -> int:
        stem = f"wikisource-{slugify(work.title, max_length=60)}"
        for index, text in enumerate(pages, start=1):
            label = (
                work.title
                if len(pages) == 1
                else f"{work.title} (part {index} of {len(pages)})"
            )
            (self.out_dir / f"{stem}-{index:04d}.json").write_text(
                json.dumps(
                    {
                        "title": label,
                        "url": work.url,
                        "text": text,
                        "source": "wikisource",
                        "work_title": work.title,
                        "parent": work.parent,
                        "relation": "by",
                        "part": index,
                        "parts": len(pages),
                    },
                    ensure_ascii=False,
                    indent=1,
                ),
                encoding="utf-8",
            )
        return len(pages)

    # -- crawl -------------------------------------------------------------

    def fetch_corpus(
        self,
        person: str,
        *,
        target_pages: int = 300,
        extra_titles: Sequence[str] = (),
        on_page: Callable[[int, int, str], None] | None = None,
    ) -> FetchReport:
        """Fetch the author's works, and their chapters, up to ``target_pages``.

        Resumable: a work already saved in this directory is not fetched again.
        """
        report = FetchReport(requested=target_pages)
        done = self.existing_titles()
        report.reused = sum(1 for _ in self.out_dir.glob("wikisource-*.json"))
        if report.reused and on_page:
            on_page(report.reused, target_pages, f"reusing {report.reused} saved pages")

        try:
            works = list(extra_titles) + [
                t for t in self.author_works(person) if t not in extra_titles
            ]
        except Exception as exc:  # noqa: BLE001 - reportable, not fatal
            report.errors.append(f"author lookup failed: {exc}")
            return report

        if not works:
            report.errors.append(
                f"no Wikisource author page or works found for {person!r}; check the "
                "spelling against https://en.wikisource.org/wiki/Author:"
                + person.replace(" ", "_")
            )
            return report

        written = report.reused
        queue: list[Work] = [Work(title=t) for t in works]
        seen: set[str] = set(works)
        stubs: dict[str, int] = {}

        while queue and written < target_pages:
            work = queue.pop(0)
            if work.title in done:
                continue
            try:
                work.text = self.fetch_text(work.title)
            except Exception as exc:  # noqa: BLE001 - one bad page must not stop a crawl
                report.errors.append(f"{work.title}: {exc}")
                continue

            # A container page -- a table of contents, or a "versions" page
            # listing editions -- holds little text of its own; the writing is
            # in its children. Chapters appear as subpages; editions appear as
            # sibling titles extending this one.
            if not work.parent:
                children: list[str] = []
                try:
                    children += self.subpages(work.title)
                except Exception as exc:  # noqa: BLE001
                    report.errors.append(f"subpages({work.title}): {exc}")
                if len(work.text) < self.container_chars:
                    try:
                        children += self.editions(work.title)
                    except Exception as exc:  # noqa: BLE001
                        report.errors.append(f"editions({work.title}): {exc}")
                budget = max(0, target_pages * 3 - len(queue))
                if len(children) > budget:
                    report.errors.append(
                        f"{work.title}: {len(children)} children, taking the first "
                        f"{budget} to keep the crawl bounded"
                    )
                for child in children[:budget]:
                    if child not in seen and not is_reference_work(child):
                        seen.add(child)
                        queue.append(Work(title=child, parent=work.title))

            if len(work.text) < self.min_page_chars:
                report.rejected_short += 1
                stubs[work.parent] = stubs.get(work.parent, 0) + 1
                if work.parent and stubs[work.parent] >= self.stub_patience:
                    # Every child so far has been a fragment: this is a
                    # reference work's entry list, not a text. Drop the rest
                    # rather than making a request per entry, which is what
                    # exhausted DNS on a real run.
                    dropped = [w for w in queue if w.parent == work.parent]
                    if dropped:
                        queue = [w for w in queue if w.parent != work.parent]
                        report.errors.append(
                            f"{work.parent}: abandoned after {stubs[work.parent]} "
                            f"short children, skipping {len(dropped)} more"
                        )
                continue

            pages = [
                p
                for p in paginate(work.text, self.page_words)
                if len(p) >= self.min_page_chars
            ]
            if not pages:
                report.rejected_short += 1
                continue
            pages = pages[: max(1, target_pages - written)]
            count = self.save_pages(work, pages)
            done.add(work.title)
            report.fetched += count
            written += count
            report.titles.append(f"{work.title} ({count} page{'s' if count != 1 else ''})")
            if on_page:
                on_page(written, target_pages, f"{work.title} -> {count}")

        return report
