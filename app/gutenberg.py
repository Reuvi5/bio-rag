"""Build corpus pages from Project Gutenberg.

Wikipedia gives a corpus breadth: hundreds of short articles around a life.
What it does not give is depth. A summary article does not contain a funny
anecdote, a first job described from the inside, or an admission of a serious
mistake -- which is exactly what queries 7 through 11 ask for. A memoir or a
collected-letters volume is nothing but that material.

So this module takes public-domain books *by* or *about* the subject, strips
the Gutenberg boilerplate, and splits each into page-sized documents that the
normal loader ingests alongside the Wikipedia pages.

Books are found through Gutendex, a free JSON API over the Gutenberg catalogue,
so the subject is still just a name: no book IDs are hard-coded anywhere.

One deliberate difference from :mod:`app.corpus`: pages from these books are
*not* filtered on how often the subject's name appears. Relevance here comes
from provenance -- the book is by them or about them, checked once at the book
level -- and applying a name filter per page would throw away most of an
autobiography, where the author says "I" rather than their own full name.

Both HTTP calls are injectable, so the whole module is tested without network.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence

from .corpus import DEFAULT_USER_AGENT, FetchReport, full_name_regex, name_tokens, surname
from .textutil import slugify

__all__ = [
    "Book",
    "GutenbergFetcher",
    "strip_boilerplate",
    "paginate",
    "parse_header",
    "paginate_local_book",
    "book_is_about",
    "GUTENDEX_ENDPOINT",
    "GUTENBERG_TEXT_URL",
    "DEFAULT_PAGE_WORDS",
]

GUTENDEX_ENDPOINT = "https://gutendex.com/books"
# Gutenberg's own canonical plain-text path. Used when book IDs are given
# explicitly, so that route needs no catalogue at all: Gutendex is a small
# volunteer-run service and it does time out.
GUTENBERG_TEXT_URL = "https://www.gutenberg.org/cache/epub/{id}/pg{id}.txt"
DEFAULT_PAGE_WORDS = 700

# "Title: ..." and "Author: ..." lines sit above the licence header in every
# Gutenberg plain-text file, which is how a book downloaded by ID gets its
# metadata without a catalogue lookup.
_HEADER_FIELD = re.compile(r"^(Title|Author):[ \t]*(.+?)[ \t]*$", re.M)

# Gutenberg wraps every text in a licence header and footer. The markers have
# changed over the years, so several spellings are matched.
_START_MARKERS = (
    re.compile(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.I),
    re.compile(r"\*END\*THE SMALL PRINT.*?$", re.I | re.M),
)
_END_MARKERS = (
    re.compile(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.I),
    re.compile(r"End of (?:the )?Project Gutenberg(?:'s)? EBook", re.I),
)
_TRANSCRIBER = re.compile(r"^\s*\[?(?:Transcriber|Illustration)[^\]]*\]?\s*$", re.I | re.M)


@dataclass
class Book:
    """A Gutenberg book that passed the provenance check."""

    id: int
    title: str
    authors: tuple[str, ...] = ()
    text_url: str = ""
    relation: str = ""  # "by" or "about"

    @property
    def url(self) -> str:
        return f"https://www.gutenberg.org/ebooks/{self.id}"


def parse_header(raw: str) -> tuple[str, tuple[str, ...]]:
    """``(title, authors)`` from a Gutenberg plain-text file's own header.

    Only the lines above the licence marker are considered, so a "Title:" that
    happens to appear in the body cannot be mistaken for the book's.
    """
    if not raw:
        return "", ()
    head = raw[:4000]
    for marker in _START_MARKERS:
        match = marker.search(raw)
        if match:
            head = raw[: match.start()]
            break
    title, authors = "", []
    for field, value in _HEADER_FIELD.findall(head):
        if field == "Title" and not title:
            title = value.strip()
        elif field == "Author":
            authors.append(value.strip())
    return title, tuple(authors)


def strip_boilerplate(text: str) -> str:
    """Remove the Gutenberg licence header and footer.

    Falls back to the whole text when no marker is found, since a missing
    marker should cost us a few lines of licence text, not the whole book.
    """
    if not text:
        return ""
    body = text
    for marker in _START_MARKERS:
        match = marker.search(body)
        if match:
            body = body[match.end() :]
            break
    for marker in _END_MARKERS:
        match = marker.search(body)
        if match:
            body = body[: match.start()]
            break
    body = _TRANSCRIBER.sub("", body)
    return body.strip()


def paginate(text: str, page_words: int = DEFAULT_PAGE_WORDS) -> list[str]:
    """Split a book into page-sized documents on paragraph boundaries.

    These are corpus *pages*, not retrieval chunks: they become documents that
    :mod:`app.chunking` then chunks as usual. Paragraphs are never split, so a
    page always reads as continuous prose.
    """
    if page_words < 1:
        raise ValueError("page_words must be >= 1")
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text or "") if p.strip()]
    pages: list[str] = []
    current: list[str] = []
    count = 0
    for paragraph in paragraphs:
        words = len(paragraph.split())
        if current and count + words > page_words:
            pages.append("\n\n".join(current))
            current, count = [], 0
        current.append(paragraph)
        count += words
    if current:
        pages.append("\n\n".join(current))
    return pages


def book_is_about(title: str, authors: Iterable[str], person: str) -> str:
    """``"by"``, ``"about"`` or ``""`` -- how the book relates to ``person``.

    Authorship is checked first: every word of the person's name must appear in
    an author string, which handles the catalogue's "Franklin, Benjamin" order.
    Failing that, the title must contain the full name, which admits a
    biography without admitting every book that merely shares a surname.
    """
    tokens = [t.lower() for t in name_tokens(person)]
    if not tokens:
        return ""
    for author in authors or ():
        lowered = (author or "").lower()
        if all(token in lowered for token in tokens):
            return "by"
    pattern = full_name_regex(person)
    heading = title or ""
    if pattern is not None:
        if pattern.search(heading):
            return "about"
    elif surname(person) and surname(person) in heading.lower():
        return "about"
    return ""


def _default_get_json(url: str, params: dict, *, attempts: int = 3) -> dict:
    import httpx

    last: Exception | None = None
    for attempt in range(attempts):
        try:
            response = httpx.get(
                url,
                params=params,
                headers={"User-Agent": DEFAULT_USER_AGENT, "Accept": "application/json"},
                timeout=90.0,
                follow_redirects=True,
            )
            response.raise_for_status()
            return response.json()
        except Exception as exc:  # noqa: BLE001 - retried below
            last = exc
            if attempt < attempts - 1:
                time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"{last}")


def _default_get_text(url: str) -> str:
    import httpx

    response = httpx.get(
        url,
        headers={"User-Agent": DEFAULT_USER_AGENT},
        timeout=120.0,
        follow_redirects=True,
    )
    response.raise_for_status()
    response.encoding = response.encoding or "utf-8"
    return response.text


class GutenbergFetcher:
    """Turn public-domain books by or about one person into corpus pages.

    Args:
        out_dir: where page JSON files are written (the same corpus directory
            the Wikipedia fetcher uses; filenames are prefixed so the two
            sources cannot collide).
        get_json: ``(url, params) -> dict``, for the catalogue search.
        get_text: ``(url) -> str``, for a book's plain text.
        delay: seconds between requests.
        page_words: target words per corpus page.
        min_page_chars: pages shorter than this are dropped as front matter.
    """

    def __init__(
        self,
        out_dir: str | Path,
        *,
        get_json: Callable[[str, dict], dict] | None = None,
        get_text: Callable[[str], str] | None = None,
        delay: float = 0.5,
        page_words: int = DEFAULT_PAGE_WORDS,
        min_page_chars: int = 400,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.get_json = get_json or _default_get_json
        self.get_text = get_text or _default_get_text
        self.delay = delay
        self.page_words = page_words
        self.min_page_chars = min_page_chars

    # -- helpers -----------------------------------------------------------

    def _sleep(self) -> None:
        if self.delay:
            time.sleep(self.delay)

    @staticmethod
    def _plain_text_url(formats: dict) -> str:
        """The best plain-text download URL in a Gutendex ``formats`` map."""
        candidates = [
            (mime, url)
            for mime, url in (formats or {}).items()
            if mime.startswith("text/plain") and not str(url).endswith(".zip")
        ]
        for mime, url in candidates:
            if "utf-8" in mime.lower():
                return url
        return candidates[0][1] if candidates else ""

    def _book_from_record(self, record: dict, person: str) -> Book | None:
        title = str(record.get("title", "")).strip()
        authors = tuple(
            str(a.get("name", "")) for a in record.get("authors", []) if isinstance(a, dict)
        )
        relation = book_is_about(title, authors, person)
        if not relation:
            return None
        text_url = self._plain_text_url(record.get("formats", {}))
        if not text_url:
            return None
        return Book(
            id=int(record.get("id", 0)),
            title=title,
            authors=authors,
            text_url=text_url,
            relation=relation,
        )

    # -- catalogue ---------------------------------------------------------

    def search_books(self, person: str, *, limit: int = 24) -> list[Book]:
        """Books by or about ``person``, newest-catalogue-order first.

        Gutendex paginates; this follows ``next`` until ``limit`` books have
        passed the provenance check or the results run out.
        """
        books: list[Book] = []
        url, params = GUTENDEX_ENDPOINT, {"search": person}
        seen_ids: set[int] = set()
        for _page in range(5):
            data = self.get_json(url, params)
            self._sleep()
            for record in data.get("results", []) or []:
                book = self._book_from_record(record, person)
                if book and book.id not in seen_ids:
                    seen_ids.add(book.id)
                    books.append(book)
                    if len(books) >= limit:
                        return books
            next_url = data.get("next")
            if not next_url:
                break
            url, params = next_url, {}
        return books

    def books_by_id(self, ids: Sequence[int], person: str) -> list[Book]:
        """Build books straight from Gutenberg IDs, with no catalogue lookup.

        The user asked for these specific editions, so there is no provenance
        check to run, and the title and author come out of the file's own
        header once it is downloaded. This path therefore works when Gutendex
        is slow or down -- which, being a small volunteer-run service, it
        sometimes is.
        """
        return [
            Book(
                id=int(book_id),
                title="",
                authors=(),
                text_url=GUTENBERG_TEXT_URL.format(id=int(book_id)),
                relation="requested",
            )
            for book_id in ids
        ]

    # -- disk --------------------------------------------------------------

    def existing_book_ids(self) -> set[int]:
        """Book IDs already paginated into this corpus directory."""
        out: set[int] = set()
        for path in self.out_dir.glob("gutenberg-*.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                continue
            if isinstance(data, dict) and data.get("book_id"):
                out.add(int(data["book_id"]))
        return out

    def save_page(self, book: Book, index: int, total: int, text: str) -> Path:
        label = f"{book.title} (part {index} of {total})"
        path = self.out_dir / f"gutenberg-{book.id}-{index:04d}.json"
        path.write_text(
            json.dumps(
                {
                    "title": label,
                    "url": book.url,
                    "text": text,
                    "source": "gutenberg",
                    "book_id": book.id,
                    "book_title": book.title,
                    "authors": list(book.authors),
                    "relation": book.relation,
                    "part": index,
                    "parts": total,
                },
                ensure_ascii=False,
                indent=1,
            ),
            encoding="utf-8",
        )
        return path

    # -- crawl -------------------------------------------------------------

    def fetch_book(self, book: Book) -> list[str]:
        """Download one book, fill in any missing metadata, and return its pages."""
        raw = self.get_text(book.text_url)
        self._sleep()
        if not book.title or not book.authors:
            header_title, header_authors = parse_header(raw)
            book.title = book.title or header_title or f"Gutenberg ebook {book.id}"
            book.authors = book.authors or header_authors
        body = strip_boilerplate(raw)
        return [p for p in paginate(body, self.page_words) if len(p) >= self.min_page_chars]

    def fetch_corpus(
        self,
        person: str,
        *,
        target_pages: int = 300,
        book_ids: Sequence[int] = (),
        max_books: int = 24,
        on_page: Callable[[int, int, str], None] | None = None,
    ) -> FetchReport:
        """Fetch books until ``target_pages`` pages have been written.

        Books already paginated into this directory are skipped, so the command
        is resumable in the same way the Wikipedia crawl is.
        """
        report = FetchReport(requested=target_pages)
        done_ids = self.existing_book_ids()
        report.reused = sum(1 for _ in self.out_dir.glob("gutenberg-*.json"))
        if report.reused and on_page:
            on_page(report.reused, target_pages, f"reusing {report.reused} saved pages")

        books = list(self.books_by_id(book_ids, person)) if book_ids else []
        if len(books) < max_books:
            try:
                books += [
                    b
                    for b in self.search_books(person, limit=max_books)
                    if b.id not in {x.id for x in books}
                ]
            except Exception as exc:  # noqa: BLE001 - reportable, not fatal
                report.errors.append(
                    f"catalogue search failed: {exc}. Gutendex is a small volunteer "
                    "service and times out; pass --ids with Gutenberg ebook numbers "
                    "to skip the catalogue entirely."
                )
                # Explicit IDs need no catalogue, so carry on with those.
                if not books:
                    return report

        if not books:
            report.errors.append(
                f"no Project Gutenberg books found by or about {person!r}"
            )
            return report

        # Books *by* the subject first: a memoir or a volume of letters answers
        # the harder questions in their own words, which is the whole reason
        # for reaching past Wikipedia.
        books.sort(key=lambda b: (b.relation != "by", b.id))

        written = report.reused
        for book in books:
            if written >= target_pages:
                break
            if book.id in done_ids:
                continue
            try:
                pages = self.fetch_book(book)
            except Exception as exc:  # noqa: BLE001 - one bad book must not stop the run
                report.errors.append(f"{book.title} (#{book.id}): {exc}")
                continue
            if not pages:
                report.rejected_short += 1
                report.errors.append(f"{book.title} (#{book.id}): no usable pages")
                continue
            for index, page_text in enumerate(pages, start=1):
                if written >= target_pages:
                    break
                self.save_page(book, index, len(pages), page_text)
                report.fetched += 1
                written += 1
            report.titles.append(f"{book.title} ({len(pages)} pages)")
            if on_page:
                on_page(written, target_pages, f"{book.title} -> {len(pages)} pages")

        return report


# --------------------------------------------------------------------------
# local files
# --------------------------------------------------------------------------

_EBOOK_NUMBER = re.compile(r"\[eBook #(\d+)\]", re.I)


def paginate_local_book(
    path: str | Path,
    out_dir: str | Path,
    *,
    page_words: int = DEFAULT_PAGE_WORDS,
    min_page_chars: int = 400,
    title: str = "",
    book_id: int | None = None,
) -> tuple[Book, int]:
    """Turn a Gutenberg text file already on disk into corpus pages.

    Project Gutenberg answers automated downloads with 503 and asks robots to
    use its mirrors. Downloading the file in a browser and pointing this at it
    sidesteps the question entirely, and is the one route that cannot be
    rate-limited, blocked or timed out.

    The title, author and ebook number come from the file's own header when it
    has one. Returns ``(book, pages_written)``.
    """
    path = Path(path)
    raw = path.read_text(encoding="utf-8", errors="replace")
    header_title, authors = parse_header(raw)
    number = book_id
    if number is None:
        match = _EBOOK_NUMBER.search(raw[:6000])
        number = int(match.group(1)) if match else 0

    book = Book(
        id=number,
        title=title or header_title or path.stem.replace("_", " ").replace("-", " "),
        authors=authors,
        text_url=(
            f"https://www.gutenberg.org/ebooks/{number}" if number else f"file://{path.name}"
        ),
        relation="local",
    )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pages = [
        p
        for p in paginate(strip_boilerplate(raw), page_words)
        if len(p) >= min_page_chars
    ]
    stem = f"gutenberg-{number}" if number else f"book-{slugify(book.title, max_length=40)}"
    for index, text in enumerate(pages, start=1):
        label = f"{book.title} (part {index} of {len(pages)})"
        (out_dir / f"{stem}-{index:04d}.json").write_text(
            json.dumps(
                {
                    "title": label,
                    "url": book.text_url,
                    "text": text,
                    "source": "gutenberg",
                    "book_id": number,
                    "book_title": book.title,
                    "authors": list(authors),
                    "relation": book.relation,
                    "part": index,
                    "parts": len(pages),
                },
                ensure_ascii=False,
                indent=1,
            ),
            encoding="utf-8",
        )
    return book, len(pages)
