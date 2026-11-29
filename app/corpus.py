"""Build a corpus of 500+ pages about one person from Wikipedia.

Strategy: find the person's own article, walk its outgoing links one or two
hops, and keep only pages that actually talk about the person -- measured by
how often their surname appears, not by whether the link happened to exist.
Without that filter a link crawl drifts into articles about 18th-century
printing presses and the corpus stops being "pages about one person".

The HTTP layer is a single injectable callable, so the crawl logic is unit
tested without touching the network. Fetching is resumable: a page already on
disk is not downloaded again, so an interrupted run continues where it stopped.

Wikimedia asks for a descriptive User-Agent. Set ``CORPUS_USER_AGENT`` to
something with your contact details before running a large crawl.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence
from urllib.parse import quote

from .textutil import slugify

__all__ = [
    "Page",
    "FetchReport",
    "CorpusFetcher",
    "surname",
    "name_tokens",
    "full_name_regex",
    "count_mentions",
    "mention_density",
    "is_relevant",
    "keep_title",
    "wiki_url",
    "page_filename",
    "prune_corpus",
    "PruneReport",
    "DEFAULT_USER_AGENT",
    "API_ENDPOINT",
]

API_ENDPOINT = "https://en.wikipedia.org/w/api.php"
DEFAULT_USER_AGENT = os.environ.get(
    "CORPUS_USER_AGENT",
    "BioWeaver/1.0 (student coursework; set CORPUS_USER_AGENT with your contact)",
)

_SKIP_PREFIXES = (
    "list of", "lists of", "index of", "outline of", "timeline of",
    "category:", "file:", "template:", "portal:", "help:", "wikipedia:",
    "talk:", "draft:", "module:", "mediawiki:", "special:", "book:",
)
_SKIP_SUFFIXES = ("(disambiguation)",)
_YEAR_ONLY = re.compile(r"^\d{1,4}(?:\s*(?:BC|AD))?$", re.IGNORECASE)
_NAME_SUFFIX = {"jr", "jr.", "sr", "sr.", "i", "ii", "iii", "iv", "phd", "md"}
# Titles a user types but the sources often omit: a page about Rabbi Yonason
# Sacks may simply say "Yonason Sacks", and a full-name test built from the
# typed string would then never match.
_NAME_PREFIX = {
    "mr", "mrs", "ms", "miss", "dr", "prof", "professor", "rev", "reverend",
    "rabbi", "rav", "fr", "father", "sir", "dame", "lord", "lady", "saint", "st",
    "president", "senator", "governor", "captain", "capt", "colonel", "col",
    "general", "gen", "major", "sgt", "sergeant", "king", "queen", "pope",
    "sheikh", "imam", "swami", "the",
}


def surname(person: str) -> str:
    """Best guess at the surname, used as the relevance keyword.

    Handles trailing generational suffixes ("Martin Luther King Jr." -> king)
    and single-word names ("Voltaire" -> voltaire).
    """
    parts = [p for p in re.split(r"[\s,]+", (person or "").strip()) if p]
    if not parts:
        return ""
    while len(parts) > 1 and parts[-1].lower().strip(".") in {
        s.strip(".") for s in _NAME_SUFFIX
    }:
        parts.pop()
    return parts[-1].lower().strip(".'\"")


def keep_title(title: str) -> bool:
    """Reject navigation pages, non-article namespaces and bare years."""
    if not title or not title.strip():
        return False
    lowered = title.strip().lower()
    if lowered.startswith(_SKIP_PREFIXES) or lowered.endswith(_SKIP_SUFFIXES):
        return False
    return not _YEAR_ONLY.match(lowered)


def name_tokens(person: str) -> list[str]:
    """The name's words, with honorifics and generational suffixes dropped."""
    parts = [p for p in re.split(r"[\s,]+", (person or "").strip()) if p]
    while len(parts) > 1 and parts[0].lower().strip(".") in _NAME_PREFIX:
        parts.pop(0)
    while len(parts) > 1 and parts[-1].lower().strip(".") in {
        s.strip(".") for s in _NAME_SUFFIX
    }:
        parts.pop()
    return [p.strip(".'\"") for p in parts if p.strip(".'\"")]


def full_name_regex(person: str) -> re.Pattern | None:
    """Pattern matching the person's full name, or ``None`` for a single name."""
    parts = name_tokens(person)
    if len(parts) < 2:
        return None
    joined = r"\s+".join(re.escape(p) for p in parts)
    return re.compile(rf"\b{joined}\b", re.IGNORECASE)


def count_mentions(text: str, person: str) -> tuple[int, int]:
    """``(full-name mentions, surname mentions)`` in ``text``.

    The two counts answer different questions. The surname alone says very
    little: "Franklin" is also a first name, a county, a bank, a plumbing
    franchise and a character in Grand Theft Auto V, all of which a
    surname-only filter happily admits. The full name is the signal that the
    page is about *this* person.
    """
    if not text:
        return 0, 0
    key = surname(person)
    surname_count = (
        len(re.findall(rf"\b{re.escape(key)}\b", text, flags=re.IGNORECASE)) if key else 0
    )
    pattern = full_name_regex(person)
    full_count = len(pattern.findall(text)) if pattern else surname_count
    return full_count, surname_count


def mention_density(text: str, person: str) -> float:
    """Surname mentions per 1000 words.

    Catches the page that names the person a couple of times in ten thousand
    words of something else. Measured on a real Franklin crawl, a floor of
    2.0 per 1000 cut the residual false positives from ten to two, at the cost
    of six pages that were genuinely about him -- which is why it is available
    but off by default.
    """
    words = len((text or "").split())
    if not words:
        return 0.0
    _full, surname_count = count_mentions(text, person)
    return surname_count / words * 1000.0


def is_relevant(
    text: str,
    person: str,
    *,
    min_mentions: int = 2,
    min_full_name: int = 2,
    min_density: float = 0.0,
) -> bool:
    """True if the page is about ``person`` rather than merely containing a word.

    Every enabled test must pass: the full name at least ``min_full_name``
    times, the surname at least ``min_mentions`` times, and -- when
    ``min_density`` is above zero -- that many surname mentions per 1000 words.
    For a one-word name ("Voltaire") the two counts coincide and the surname
    test governs.

    The defaults come from measuring a real 363-page Franklin crawl rather
    than from taste. Requiring the full name twice is what earns the
    precision; raising the *surname* bar instead cost 61 pages that were
    genuinely about him to remove 3 that were not.
    """
    if not person or not text:
        return False
    full_count, surname_count = count_mentions(text, person)
    if full_count < min_full_name or surname_count < min_mentions:
        return False
    return min_density <= 0.0 or mention_density(text, person) >= min_density


def wiki_url(title: str) -> str:
    return f"https://en.wikipedia.org/wiki/{quote(title.replace(' ', '_'))}"


def page_filename(title: str) -> str:
    return f"{slugify(title, max_length=70)}.json"


@dataclass
class Page:
    """One fetched page, as written to disk."""

    title: str
    url: str
    text: str
    mentions: int = 0
    full_name_mentions: int = 0
    hop: int = 0

    def to_dict(self) -> dict:
        return {
            "title": self.title,
            "url": self.url,
            "text": self.text,
            "mentions": self.mentions,
            "full_name_mentions": self.full_name_mentions,
            "hop": self.hop,
            "source": "wikipedia",
        }


@dataclass
class FetchReport:
    requested: int = 0
    fetched: int = 0
    reused: int = 0
    rejected_irrelevant: int = 0
    rejected_short: int = 0
    rejected_title: int = 0
    errors: list[str] = field(default_factory=list)
    titles: list[str] = field(default_factory=list)

    @property
    def total_pages(self) -> int:
        return self.fetched + self.reused

    def to_dict(self) -> dict:
        return {
            "requested": self.requested,
            "fetched": self.fetched,
            "reused": self.reused,
            "total_pages": self.total_pages,
            "rejected_irrelevant": self.rejected_irrelevant,
            "rejected_short": self.rejected_short,
            "rejected_title": self.rejected_title,
            "errors": self.errors[:50],
        }


def _default_get_json(params: dict) -> dict:
    import httpx

    response = httpx.get(
        API_ENDPOINT,
        params={**params, "format": "json", "formatversion": "2"},
        headers={"User-Agent": DEFAULT_USER_AGENT, "Accept": "application/json"},
        timeout=45.0,
        follow_redirects=True,
    )
    response.raise_for_status()
    return response.json()


class CorpusFetcher:
    """Crawl Wikipedia for pages about one person.

    Args:
        out_dir: where page JSON files are written.
        get_json: callable taking MediaWiki API params and returning parsed
            JSON. Defaults to a polite httpx call; tests inject a fake.
        delay: seconds to wait between requests.
        min_chars: pages shorter than this are discarded as stubs.
        min_mentions: surname mentions required to accept a page.
        min_full_name: full-name mentions required to accept a page. This is
            the test that keeps a corpus about one person from filling up with
            pages that merely share a surname with them.
    """

    def __init__(
        self,
        out_dir: str | Path,
        *,
        get_json: Callable[[dict], dict] | None = None,
        delay: float = 0.2,
        min_chars: int = 1200,
        min_mentions: int = 2,
        min_full_name: int = 2,
        min_density: float = 0.0,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.get_json = get_json or _default_get_json
        self.delay = delay
        self.min_chars = min_chars
        self.min_mentions = min_mentions
        self.min_full_name = min_full_name
        self.min_density = min_density

    # -- API wrappers ------------------------------------------------------

    def _sleep(self) -> None:
        if self.delay:
            time.sleep(self.delay)

    def find_seed_title(self, person: str) -> str | None:
        """The title of the person's own article."""
        data = self.get_json(
            {"action": "query", "list": "search", "srsearch": person, "srlimit": 5}
        )
        self._sleep()
        for hit in data.get("query", {}).get("search", []):
            title = hit.get("title", "")
            if keep_title(title):
                return title
        return None

    def links_from(self, title: str, *, limit: int = 500) -> list[str]:
        """Article-namespace outgoing links, paginated through continuations."""
        titles: list[str] = []
        params = {
            "action": "query",
            "prop": "links",
            "titles": title,
            "plnamespace": 0,
            "pllimit": "max",
        }
        while len(titles) < limit:
            data = self.get_json(params)
            self._sleep()
            for page in data.get("query", {}).get("pages", []) or []:
                for link in page.get("links", []) or []:
                    name = link.get("title", "")
                    if keep_title(name):
                        titles.append(name)
            cont = data.get("continue")
            if not cont:
                break
            params = {**params, **cont}
        return list(dict.fromkeys(titles))[:limit]

    def fetch_page(self, title: str) -> Page | None:
        """Full plain-text extract of one article."""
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
            text = page.get("extract") or ""
            if not text.strip():
                continue
            resolved = page.get("title", title)
            return Page(title=resolved, url=wiki_url(resolved), text=text)
        return None

    # -- disk --------------------------------------------------------------

    def existing_titles(self) -> set[str]:
        out: set[str] = set()
        for path in self.out_dir.glob("*.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                continue
            if isinstance(data, dict) and data.get("title"):
                out.add(data["title"])
        return out

    def save(self, page: Page) -> Path:
        path = self.out_dir / page_filename(page.title)
        path.write_text(
            json.dumps(page.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8"
        )
        return path

    # -- crawl -------------------------------------------------------------

    def _accept(self, page: Page, person: str, report: FetchReport) -> bool:
        if len(page.text) < self.min_chars:
            report.rejected_short += 1
            return False
        page.full_name_mentions, page.mentions = count_mentions(page.text, person)
        if not is_relevant(
            page.text,
            person,
            min_mentions=self.min_mentions,
            min_full_name=self.min_full_name,
            min_density=self.min_density,
        ):
            report.rejected_irrelevant += 1
            return False
        return True

    def fetch_corpus(
        self,
        person: str,
        *,
        target_pages: int = 500,
        max_hops: int = 2,
        seed_titles: Sequence[str] = (),
        extra_titles: Iterable[str] = (),
        on_page: Callable[[int, int, str], None] | None = None,
    ) -> FetchReport:
        """Fetch up to ``target_pages`` relevant pages about ``person``.

        Hop 0 is the person's own article, hop 1 its outgoing links, hop 2 the
        links of the most relevant hop-1 pages. Already-downloaded pages count
        toward the target and are not re-fetched.
        """
        report = FetchReport(requested=target_pages)
        have = self.existing_titles()
        # Titles already dealt with, whether as a link we queued or as the
        # title a redirect resolved to. Both must be tracked: the API follows
        # redirects, so a link called "Whitfield Bell Jr" comes back as
        # "Whitfield Bell Jr." Recording only the resolved title lets the page
        # be fetched again under its other name, overwriting the same file but
        # counting twice toward the target -- which is why a crawl reporting
        # 379 pages left only 363 on disk.
        seen = set(have)
        report.reused = len(have)
        if report.reused and on_page:
            on_page(report.total_pages, target_pages, f"reusing {report.reused} saved pages")

        seeds = list(seed_titles)
        if not seeds:
            found = self.find_seed_title(person)
            if not found:
                report.errors.append(f"no Wikipedia article found for {person!r}")
                return report
            seeds = [found]

        frontier: list[tuple[str, int]] = [(t, 0) for t in seeds]
        frontier += [(t, 1) for t in extra_titles if keep_title(t)]
        queued = {t for t, _ in frontier}
        relevant_titles: list[tuple[int, str]] = []

        hop = 0
        while frontier and report.total_pages < target_pages and hop <= max_hops:
            next_frontier: list[tuple[str, int]] = []
            for title, title_hop in frontier:
                if report.total_pages >= target_pages:
                    break
                if title in seen:
                    continue
                seen.add(title)
                if not keep_title(title):
                    report.rejected_title += 1
                    continue
                try:
                    page = self.fetch_page(title)
                except Exception as exc:  # noqa: BLE001 - one bad page must not stop a crawl
                    report.errors.append(f"{title}: {exc}")
                    continue
                if page is None:
                    report.errors.append(f"{title}: no extract")
                    continue
                # The resolved title may differ from the one we asked for, and
                # may already be on disk under that name.
                seen.add(page.title)
                if page.title in have:
                    continue
                page.hop = title_hop
                if not self._accept(page, person, report):
                    continue
                self.save(page)
                have.add(page.title)
                report.fetched += 1
                report.titles.append(page.title)
                relevant_titles.append((page.full_name_mentions, page.title))
                if on_page:
                    on_page(report.total_pages, target_pages, page.title)

            hop += 1
            if hop > max_hops or report.total_pages >= target_pages:
                break

            # Expand from the pages most densely about the person, ranked by
            # full-name mentions rather than surname mentions. Ranking by
            # surname sends the crawl through pages that merely carry the name:
            # expanding from "Benjamin Franklin College" is what drags in a
            # dozen Yale buildings, and from a Franklin memorial, the
            # Pennsylvania state forest system.
            relevant_titles.sort(reverse=True)
            for _, title in relevant_titles[:40]:
                try:
                    links = self.links_from(title)
                except Exception as exc:  # noqa: BLE001
                    report.errors.append(f"links({title}): {exc}")
                    continue
                for link in links:
                    if link not in queued and link not in seen:
                        queued.add(link)
                        next_frontier.append((link, hop))
                if len(next_frontier) > target_pages * 4:
                    break
            relevant_titles = []
            frontier = next_frontier

        return report


# --------------------------------------------------------------------------
# pruning an existing corpus
# --------------------------------------------------------------------------


@dataclass
class PruneReport:
    """What a re-check of an already-downloaded corpus found."""

    checked: int = 0
    kept: int = 0
    moved: int = 0
    unreadable: int = 0
    rejected: list[dict] = field(default_factory=list)
    destination: str = ""

    def to_dict(self) -> dict:
        return {
            "checked": self.checked,
            "kept": self.kept,
            "moved": self.moved,
            "unreadable": self.unreadable,
            "destination": self.destination,
            "rejected": self.rejected[:200],
        }


def prune_corpus(
    corpus_dir: str | Path,
    person: str,
    *,
    min_mentions: int = 2,
    min_full_name: int = 2,
    min_density: float = 0.0,
    min_chars: int = 1200,
    rejected_dir: str | Path | None = None,
    dry_run: bool = False,
) -> PruneReport:
    """Re-check saved pages against the relevance rule and set aside failures.

    A corpus fetched under a looser rule does not need re-crawling: the text is
    already on disk, so the filter can simply be applied again. Rejected pages
    are *moved*, not deleted, into a sibling directory that ingest does not
    read -- reversible, and it leaves the evidence in place for a write-up that
    has to say what was excluded and why.
    """
    corpus_dir = Path(corpus_dir)
    target = Path(rejected_dir) if rejected_dir else corpus_dir.parent / "corpus_rejected"
    report = PruneReport(destination=str(target))

    for path in sorted(corpus_dir.glob("*.json")):
        report.checked += 1
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            text = str(data.get("text", ""))
            title = str(data.get("title", path.stem))
        except (json.JSONDecodeError, OSError) as exc:
            report.unreadable += 1
            report.rejected.append({"file": path.name, "reason": f"unreadable: {exc}"})
            continue

        full_count, surname_count = count_mentions(text, person)
        reason = ""
        if len(text) < min_chars:
            reason = f"too short ({len(text)} chars)"
        elif full_count < min_full_name:
            reason = f"full name appears {full_count} time(s)"
        elif surname_count < min_mentions:
            reason = f"surname appears {surname_count} time(s)"
        elif min_density > 0.0 and mention_density(text, person) < min_density:
            reason = f"mention density {mention_density(text, person):.2f} per 1000 words"

        if not reason:
            report.kept += 1
            continue

        report.rejected.append(
            {
                "file": path.name,
                "title": title,
                "reason": reason,
                "full_name_mentions": full_count,
                "surname_mentions": surname_count,
                "density_per_1000": round(mention_density(text, person), 3),
            }
        )
        if dry_run:
            continue
        target.mkdir(parents=True, exist_ok=True)
        destination = target / path.name
        counter = 1
        while destination.exists():
            destination = target / f"{path.stem}-{counter}{path.suffix}"
            counter += 1
        path.replace(destination)
        report.moved += 1

    return report
