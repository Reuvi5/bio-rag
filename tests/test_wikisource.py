"""Tests for the Wikisource source, with a fake MediaWiki API.

No network. Under test: finding works through the ``Author:`` namespace,
walking chapter subpages, paginating long texts, and resumability.
"""

from __future__ import annotations

import json

import pytest

from app.wikisource import (
    WikisourceFetcher,
    Work,
    is_reference_work,
    wikisource_url,
)

PERSON = "Edda Marlowe"


def prose(paragraphs: int = 8, words: int = 120) -> str:
    return "\n\n".join(
        f"Paragraph {i} of the work " + "word " * words for i in range(paragraphs)
    )


class FakeWikisource:
    """A small in-memory Wikisource."""

    def __init__(self, author_links=None, pages=None, subpages=None, missing_author=False,
                 links=None):
        self.author_links = author_links or []
        self.pages = pages or {}
        self.subpages = subpages or {}
        self.missing_author = missing_author
        # Outgoing links per ordinary page, for "versions" pages that list
        # editions as sibling titles.
        self.links = links or {}
        self.calls: list[dict] = []

    def __call__(self, params: dict) -> dict:
        self.calls.append(params)
        if params.get("prop") == "links":
            title = params["titles"]
            if title.startswith("Author:"):
                if self.missing_author:
                    return {"query": {"pages": [{"title": title, "missing": True}]}}
                names = self.author_links
            else:
                names = self.links.get(title, [])
            return {
                "query": {
                    "pages": [{"title": title, "links": [{"title": t} for t in names]}]
                }
            }
        if params.get("list") == "allpages":
            prefix = params["apprefix"]
            parent = prefix.rstrip("/")
            return {
                "query": {
                    "allpages": [{"title": t} for t in self.subpages.get(parent, [])]
                }
            }
        if params.get("prop") == "extracts":
            title = params["titles"]
            if title not in self.pages:
                return {"query": {"pages": [{"title": title, "missing": True}]}}
            return {"query": {"pages": [{"title": title, "extract": self.pages[title]}]}}
        return {}


@pytest.fixture
def wiki():
    return FakeWikisource(
        author_links=["The Memoir of Edda Marlowe", "On Lighthouse Lenses", "List of keepers"],
        pages={
            "The Memoir of Edda Marlowe": "A short table of contents.",
            "The Memoir of Edda Marlowe/Chapter 1": prose(),
            "The Memoir of Edda Marlowe/Chapter 2": prose(),
            "On Lighthouse Lenses": prose(4),
        },
        subpages={
            "The Memoir of Edda Marlowe": [
                "The Memoir of Edda Marlowe/Chapter 1",
                "The Memoir of Edda Marlowe/Chapter 2",
            ]
        },
    )


@pytest.fixture
def fetcher(tmp_path, wiki):
    return WikisourceFetcher(
        tmp_path, get_json=wiki, delay=0, page_words=250, min_page_chars=50
    )


class TestUrls:
    def test_url_uses_underscores_and_encoding(self):
        assert wikisource_url("On Lighthouse Lenses").endswith("On_Lighthouse_Lenses")
        assert "%27" in wikisource_url("Marlowe's Memoir")

    def test_work_url_is_derived_from_the_title(self):
        assert Work(title="On Lighthouse Lenses").url == wikisource_url("On Lighthouse Lenses")


class TestAuthorWorks:
    def test_lists_works_from_the_author_page(self, fetcher):
        works = fetcher.author_works(PERSON)
        assert "The Memoir of Edda Marlowe" in works
        assert "On Lighthouse Lenses" in works

    def test_queries_the_author_namespace(self, fetcher, wiki):
        fetcher.author_works(PERSON)
        assert wiki.calls[0]["titles"] == f"Author:{PERSON}"
        assert wiki.calls[0]["plnamespace"] == 0

    def test_filters_navigation_pages(self, fetcher):
        assert "List of keepers" not in fetcher.author_works(PERSON)

    def test_a_missing_author_page_gives_no_works(self, tmp_path):
        wiki = FakeWikisource(missing_author=True)
        assert WikisourceFetcher(tmp_path, get_json=wiki, delay=0).author_works(PERSON) == []

    def test_deduplicates(self, tmp_path):
        wiki = FakeWikisource(author_links=["A Work", "A Work", "A Work"])
        assert WikisourceFetcher(tmp_path, get_json=wiki, delay=0).author_works(PERSON) == [
            "A Work"
        ]

    def test_follows_continuations(self, tmp_path):
        class Paged(FakeWikisource):
            def __call__(self, params):
                data = super().__call__(params)
                if params.get("prop") == "links" and "plcontinue" not in params:
                    data["continue"] = {"plcontinue": "x"}
                return data

        wiki = Paged(author_links=["A Work"])
        fetcher = WikisourceFetcher(tmp_path, get_json=wiki, delay=0)
        assert fetcher.author_works(PERSON) == ["A Work"]
        assert sum(1 for c in wiki.calls if c.get("prop") == "links") == 2


class TestSubpages:
    def test_lists_chapter_subpages(self, fetcher):
        children = fetcher.subpages("The Memoir of Edda Marlowe")
        assert children == [
            "The Memoir of Edda Marlowe/Chapter 1",
            "The Memoir of Edda Marlowe/Chapter 2",
        ]

    def test_queries_with_a_trailing_slash_prefix(self, fetcher, wiki):
        fetcher.subpages("Some Work")
        call = next(c for c in wiki.calls if c.get("list") == "allpages")
        assert call["apprefix"] == "Some Work/"

    def test_a_work_without_subpages_returns_nothing(self, fetcher):
        assert fetcher.subpages("On Lighthouse Lenses") == []


class TestFetchText:
    def test_returns_the_plain_text_extract(self, fetcher):
        assert "Paragraph 0" in fetcher.fetch_text("On Lighthouse Lenses")

    def test_a_missing_page_returns_empty(self, fetcher):
        assert fetcher.fetch_text("Nothing Here") == ""


class TestFetchCorpus:
    def test_writes_pages_for_chapters_and_standalone_works(self, fetcher, tmp_path):
        report = fetcher.fetch_corpus(PERSON, target_pages=50)
        assert report.fetched > 0
        titles = {
            json.loads(p.read_text())["work_title"] for p in tmp_path.glob("wikisource-*.json")
        }
        assert "The Memoir of Edda Marlowe/Chapter 1" in titles
        assert "On Lighthouse Lenses" in titles

    def test_skips_a_table_of_contents_page_as_too_short(self, fetcher, tmp_path):
        report = fetcher.fetch_corpus(PERSON, target_pages=50)
        titles = {
            json.loads(p.read_text())["work_title"] for p in tmp_path.glob("wikisource-*.json")
        }
        assert "The Memoir of Edda Marlowe" not in titles
        assert report.rejected_short >= 1

    def test_records_provenance_and_the_parent_work(self, fetcher, tmp_path):
        fetcher.fetch_corpus(PERSON, target_pages=50)
        chapter = next(
            json.loads(p.read_text())
            for p in sorted(tmp_path.glob("wikisource-*.json"))
            if "Chapter 1" in json.loads(p.read_text())["work_title"]
        )
        assert chapter["source"] == "wikisource"
        assert chapter["relation"] == "by"
        assert chapter["parent"] == "The Memoir of Edda Marlowe"
        assert chapter["url"].startswith("https://en.wikisource.org/wiki/")

    def test_long_texts_are_split_into_several_pages(self, tmp_path, wiki):
        fetcher = WikisourceFetcher(
            tmp_path, get_json=wiki, delay=0, page_words=200, min_page_chars=50
        )
        fetcher.fetch_corpus(PERSON, target_pages=50)
        parts = [
            json.loads(p.read_text())
            for p in tmp_path.glob("wikisource-*.json")
            if "Chapter 1" in json.loads(p.read_text())["work_title"]
        ]
        assert len(parts) > 1
        assert {p["part"] for p in parts} == set(range(1, len(parts) + 1))

    def test_a_single_page_work_is_not_labelled_part_1_of_1(self, fetcher, tmp_path):
        fetcher.fetch_corpus(PERSON, target_pages=50)
        singles = [
            json.loads(p.read_text())
            for p in tmp_path.glob("wikisource-*.json")
            if json.loads(p.read_text())["parts"] == 1
        ]
        assert all("part 1 of 1" not in s["title"] for s in singles)

    def test_stops_at_the_target(self, fetcher):
        assert fetcher.fetch_corpus(PERSON, target_pages=2).fetched == 2

    def test_is_resumable(self, fetcher, wiki):
        first = fetcher.fetch_corpus(PERSON, target_pages=50)
        requests = len(wiki.calls)
        again = fetcher.fetch_corpus(PERSON, target_pages=50)
        assert again.reused == first.fetched
        assert again.fetched == 0
        assert len(wiki.calls) < requests * 2

    def test_extra_titles_are_fetched_first(self, tmp_path, wiki):
        wiki.pages["A Hand Picked Work"] = prose(4)
        fetcher = WikisourceFetcher(
            tmp_path, get_json=wiki, delay=0, page_words=250, min_page_chars=50
        )
        fetcher.fetch_corpus(PERSON, target_pages=1, extra_titles=["A Hand Picked Work"])
        titles = {
            json.loads(p.read_text())["work_title"] for p in tmp_path.glob("wikisource-*.json")
        }
        assert titles == {"A Hand Picked Work"}

    def test_no_author_page_is_reported_with_a_link_to_check(self, tmp_path):
        wiki = FakeWikisource(missing_author=True)
        fetcher = WikisourceFetcher(tmp_path, get_json=wiki, delay=0)
        report = fetcher.fetch_corpus(PERSON, target_pages=10)
        assert report.fetched == 0
        assert any("no Wikisource author page" in e for e in report.errors)
        assert any("Edda_Marlowe" in e for e in report.errors)

    def test_an_author_lookup_failure_is_reported_not_raised(self, tmp_path):
        def boom(params):
            raise RuntimeError("wikisource unreachable")

        report = WikisourceFetcher(tmp_path, get_json=boom, delay=0).fetch_corpus(
            PERSON, target_pages=10
        )
        assert any("author lookup failed" in e for e in report.errors)

    def test_one_failing_page_does_not_stop_the_crawl(self, tmp_path, wiki):
        class Flaky(FakeWikisource):
            def __call__(self, params):
                if params.get("prop") == "extracts" and params["titles"] == "On Lighthouse Lenses":
                    raise RuntimeError("boom")
                return super().__call__(params)

        flaky = Flaky(
            author_links=wiki.author_links, pages=wiki.pages, subpages=wiki.subpages
        )
        fetcher = WikisourceFetcher(
            tmp_path, get_json=flaky, delay=0, page_words=250, min_page_chars=50
        )
        report = fetcher.fetch_corpus(PERSON, target_pages=50)
        assert report.fetched > 0
        assert any("boom" in e for e in report.errors)

    def test_report_serialises(self, fetcher):
        json.dumps(fetcher.fetch_corpus(PERSON, target_pages=5).to_dict())


class TestIngestCompatibility:
    def test_pages_load_through_the_normal_loader(self, fetcher, tmp_path):
        from app.pipeline import load_documents

        report = fetcher.fetch_corpus(PERSON, target_pages=50)
        docs = list(load_documents(tmp_path))
        assert len(docs) == report.fetched
        assert all(d.source_url.startswith("https://en.wikisource.org") for d in docs)

    def test_filenames_cannot_collide_with_the_other_sources(self, fetcher, tmp_path):
        fetcher.fetch_corpus(PERSON, target_pages=50)
        assert all(p.name.startswith("wikisource-") for p in tmp_path.glob("*.json"))

    def test_document_ids_are_distinct(self, fetcher, tmp_path):
        from app.pipeline import load_documents

        fetcher.fetch_corpus(PERSON, target_pages=50)
        ids = [d.doc_id for d in load_documents(tmp_path)]
        assert len(ids) == len(set(ids))


class TestReferenceWorkFilter:
    @pytest.mark.parametrize(
        "title",
        [
            "A Short Biographical Dictionary of English Literature",
            "Appletons' Cyclopaedia of American Biography",
            "Dictionary of National Biography, 1885-1900",
            "Who's Who in America",
            "Encyclopaedia Britannica",
            "Bibliography of Benjamin Franklin",
        ],
    )
    def test_reference_works_are_recognised(self, title):
        assert is_reference_work(title)

    @pytest.mark.parametrize(
        "title",
        [
            "The Autobiography of Benjamin Franklin",
            "Silence Dogood, No. 1",
            "Experiments and Observations on Electricity",
            "Last Will and Testament of Benjamin Franklin",
        ],
    )
    def test_real_works_are_not(self, title):
        assert not is_reference_work(title)

    def test_they_are_dropped_from_the_author_page(self, tmp_path):
        wiki = FakeWikisource(
            author_links=["A Real Work", "A Short Biographical Dictionary of English Literature"]
        )
        works = WikisourceFetcher(tmp_path, get_json=wiki, delay=0).author_works(PERSON)
        assert works == ["A Real Work"]

    def test_they_are_never_fetched(self, tmp_path):
        wiki = FakeWikisource(
            author_links=["Appletons' Cyclopaedia of American Biography"],
            pages={"Appletons' Cyclopaedia of American Biography": prose(20)},
        )
        fetcher = WikisourceFetcher(
            tmp_path, get_json=wiki, delay=0, page_words=250, min_page_chars=50
        )
        report = fetcher.fetch_corpus(PERSON, target_pages=50)
        assert report.fetched == 0
        assert list(tmp_path.glob("wikisource-*.json")) == []


class TestVersionsPages:
    """The bug that made the most important text in the corpus one page.

    Wikisource puts a work with several published editions behind a "versions"
    page. The editions are sibling titles, not subpages, so a subpage search
    finds nothing and the container itself holds a few lines of text.
    """

    @pytest.fixture
    def wiki(self):
        return FakeWikisource(
            author_links=["The Memoir of Edda Marlowe"],
            pages={
                # A versions page: a couple of lines, no chapters of its own.
                "The Memoir of Edda Marlowe": "There are several editions of this work. "
                * 6,
                "The Memoir of Edda Marlowe (1793)": prose(10),
                "The Memoir of Edda Marlowe (1868)": prose(10),
            },
            subpages={},
            links={
                "The Memoir of Edda Marlowe": [
                    "The Memoir of Edda Marlowe",
                    "The Memoir of Edda Marlowe (1793)",
                    "The Memoir of Edda Marlowe (1868)",
                    "An Unrelated Page",
                ]
            },
        )

    @pytest.fixture
    def fetcher(self, tmp_path, wiki):
        fetcher = WikisourceFetcher(
            tmp_path, get_json=wiki, delay=0, page_words=250, min_page_chars=50
        )
        # The container is short; editions are followed below this size.
        fetcher.container_chars = 6000
        return fetcher

    def test_editions_lists_titles_that_extend_the_work_title(self, fetcher):
        editions = fetcher.editions("The Memoir of Edda Marlowe")
        assert editions == [
            "The Memoir of Edda Marlowe (1793)",
            "The Memoir of Edda Marlowe (1868)",
        ]

    def test_editions_excludes_the_container_itself(self, fetcher):
        assert "The Memoir of Edda Marlowe" not in fetcher.editions("The Memoir of Edda Marlowe")

    def test_the_editions_are_fetched_and_paginated(self, fetcher, tmp_path):
        report = fetcher.fetch_corpus(PERSON, target_pages=100)
        titles = {
            json.loads(p.read_text())["work_title"]
            for p in tmp_path.glob("wikisource-*.json")
        }
        assert "The Memoir of Edda Marlowe (1793)" in titles
        assert "The Memoir of Edda Marlowe (1868)" in titles
        assert report.fetched > 2

    def test_editions_record_the_container_as_their_parent(self, fetcher, tmp_path):
        fetcher.fetch_corpus(PERSON, target_pages=100)
        edition = next(
            json.loads(p.read_text())
            for p in tmp_path.glob("wikisource-*.json")
            if "(1793)" in json.loads(p.read_text())["work_title"]
        )
        assert edition["parent"] == "The Memoir of Edda Marlowe"

    def test_editions_excludes_unrelated_links(self, fetcher):
        assert "An Unrelated Page" not in fetcher.editions("The Memoir of Edda Marlowe")

    def test_a_long_work_page_does_not_trigger_an_edition_lookup(self, tmp_path):
        wiki = FakeWikisource(
            author_links=["A Complete Work"],
            pages={"A Complete Work": prose(40, words=200)},
        )
        fetcher = WikisourceFetcher(
            tmp_path, get_json=wiki, delay=0, page_words=250, min_page_chars=50
        )
        fetcher.fetch_corpus(PERSON, target_pages=100)
        link_calls = [
            c for c in wiki.calls
            if c.get("prop") == "links" and not str(c.get("titles", "")).startswith("Author:")
        ]
        assert link_calls == []

    def test_an_edition_lookup_failure_is_reported_not_fatal(self, tmp_path, wiki):
        class Flaky(FakeWikisource):
            def __call__(self, params):
                if (
                    params.get("prop") == "links"
                    and not str(params.get("titles", "")).startswith("Author:")
                ):
                    raise RuntimeError("links unavailable")
                return super().__call__(params)

        flaky = Flaky(author_links=wiki.author_links, pages=wiki.pages, subpages={})
        fetcher = WikisourceFetcher(
            tmp_path, get_json=flaky, delay=0, page_words=250, min_page_chars=50
        )
        report = fetcher.fetch_corpus(PERSON, target_pages=50)
        assert any("editions(" in e for e in report.errors)


class TestRunawayProtection:
    """The 519-rejection run: a reference work's entry list is not a text.

    One real crawl followed `A Dictionary of Music and Musicians` into its
    subpages and made a request per entry -- `/Adagio`, `/Accordion`,
    `/Acciaccatura` -- rejecting 519 of them as too short and exhausting DNS
    along the way.
    """

    def _dictionary_wiki(self, entries=300, parent="A Treasury of Short Entries"):
        subpage_titles = [f"{parent}/Entry {i}" for i in range(entries)]
        pages = {parent: "A list of entries. " * 5}
        pages.update({t: "tiny" for t in subpage_titles})
        return FakeWikisource(
            author_links=[parent, "A Real Work"],
            pages={**pages, "A Real Work": prose(10)},
            subpages={parent: subpage_titles},
        )

    def test_a_work_of_stubs_is_abandoned_early(self, tmp_path):
        wiki = self._dictionary_wiki()
        fetcher = WikisourceFetcher(
            tmp_path, get_json=wiki, delay=0, page_words=250, min_page_chars=50,
            stub_patience=5,
        )
        report = fetcher.fetch_corpus(PERSON, target_pages=50)
        assert report.rejected_short < 20, "should give up long before 300 entries"
        assert any("abandoned after" in e for e in report.errors)

    def test_abandoning_one_work_does_not_lose_the_others(self, tmp_path):
        wiki = self._dictionary_wiki()
        fetcher = WikisourceFetcher(
            tmp_path, get_json=wiki, delay=0, page_words=250, min_page_chars=50,
            stub_patience=5,
        )
        fetcher.fetch_corpus(PERSON, target_pages=50)
        titles = {
            json.loads(p.read_text())["work_title"]
            for p in tmp_path.glob("wikisource-*.json")
        }
        assert "A Real Work" in titles

    def test_request_count_stays_bounded(self, tmp_path):
        wiki = self._dictionary_wiki(entries=500)
        fetcher = WikisourceFetcher(
            tmp_path, get_json=wiki, delay=0, page_words=250, min_page_chars=50,
            stub_patience=5,
        )
        fetcher.fetch_corpus(PERSON, target_pages=20)
        extract_calls = sum(1 for c in wiki.calls if c.get("prop") == "extracts")
        assert extract_calls < 40, f"made {extract_calls} requests"

    def test_reference_work_subpages_are_filtered_by_name(self, tmp_path):
        parent = "A Dictionary of Music and Musicians"
        children = [f"{parent}/Adagio", f"{parent}/Accordion"]
        wiki = FakeWikisource(
            author_links=["A Real Work"],
            pages={"A Real Work": prose(10), parent: "x" * 100,
                   **{c: prose(5) for c in children}},
            subpages={"A Real Work": children},
        )
        fetcher = WikisourceFetcher(
            tmp_path, get_json=wiki, delay=0, page_words=250, min_page_chars=50
        )
        assert fetcher.subpages("A Real Work") == []
        fetcher.fetch_corpus(PERSON, target_pages=50)
        titles = {
            json.loads(p.read_text())["work_title"]
            for p in tmp_path.glob("wikisource-*.json")
        }
        assert titles == {"A Real Work"}

    def test_the_queue_is_capped_relative_to_the_target(self, tmp_path):
        parent = "A Huge Collection"
        children = [f"{parent}/Part {i}" for i in range(500)]
        wiki = FakeWikisource(
            author_links=[parent],
            pages={parent: "contents", **{c: prose(10) for c in children}},
            subpages={parent: children},
        )
        fetcher = WikisourceFetcher(
            tmp_path, get_json=wiki, delay=0, page_words=250, min_page_chars=50
        )
        report = fetcher.fetch_corpus(PERSON, target_pages=5)
        assert report.fetched == 5
        assert any("to keep the crawl bounded" in e for e in report.errors)


class TestRetries:
    def test_a_transient_failure_is_retried(self, monkeypatch, tmp_path):
        import app.wikisource as module

        monkeypatch.setattr("time.sleep", lambda _s: None)
        calls = {"n": 0}

        class Response:
            status_code = 200

            def raise_for_status(self):
                return None

            def json(self):
                return {"query": {"pages": []}}

        def flaky_get(url, params=None, headers=None, timeout=None, follow_redirects=None):
            calls["n"] += 1
            if calls["n"] < 3:
                raise OSError("[Errno 8] nodename nor servname provided, or not known")
            return Response()

        monkeypatch.setattr("httpx.get", flaky_get)
        assert module._default_get_json({"action": "query"}) == {"query": {"pages": []}}
        assert calls["n"] == 3

    def test_persistent_failure_raises_with_the_underlying_reason(self, monkeypatch):
        import app.wikisource as module

        monkeypatch.setattr("time.sleep", lambda _s: None)

        def always_fail(url, **kw):
            raise OSError("nodename nor servname provided")

        monkeypatch.setattr("httpx.get", always_fail)
        with pytest.raises(RuntimeError, match="nodename"):
            module._default_get_json({"action": "query"})
