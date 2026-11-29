"""Tests for the Project Gutenberg source, with a fake HTTP layer.

No network. What is under test is the provenance check (is this book by or
about the subject?), the boilerplate stripping, the pagination, and
resumability.
"""

from __future__ import annotations

import json

import pytest

from app.gutenberg import (
    DEFAULT_PAGE_WORDS,
    GUTENBERG_TEXT_URL,
    Book,
    GutenbergFetcher,
    book_is_about,
    paginate,
    paginate_local_book,
    parse_header,
    strip_boilerplate,
)

PERSON = "Benjamin Franklin"


class TestBookIsAbout:
    def test_catalogue_author_order_counts_as_by(self):
        assert book_is_about("The Autobiography", ["Franklin, Benjamin"], PERSON) == "by"

    def test_natural_author_order_counts_as_by(self):
        assert book_is_about("Autobiography", ["Benjamin Franklin"], PERSON) == "by"

    def test_author_with_dates_still_matches(self):
        assert book_is_about("Letters", ["Franklin, Benjamin, 1706-1790"], PERSON) == "by"

    def test_full_name_in_the_title_counts_as_about(self):
        assert book_is_about("The Life of Benjamin Franklin", ["Weems, Mason"], PERSON) == "about"

    def test_surname_alone_in_the_title_is_rejected(self):
        """The failure this whole change exists to prevent."""
        assert book_is_about("Rosalind Franklin and DNA", ["Sayre, Anne"], PERSON) == ""

    def test_an_unrelated_book_is_rejected(self):
        assert book_is_about("Moby Dick", ["Melville, Herman"], PERSON) == ""

    def test_a_different_franklin_as_author_is_rejected(self):
        assert book_is_about("Essays", ["Franklin, Rosalind"], PERSON) == ""

    def test_a_single_word_subject_falls_back_to_the_surname(self):
        assert book_is_about("The Life of Voltaire", ["Parton, James"], "Voltaire") == "about"
        assert book_is_about("Candide", ["Voltaire"], "Voltaire") == "by"

    def test_empty_person_matches_nothing(self):
        assert book_is_about("Anything", ["Someone"], "") == ""

    def test_missing_authors_are_tolerated(self):
        assert book_is_about("Benjamin Franklin: A Life", None, PERSON) == "about"


class TestStripBoilerplate:
    def test_removes_the_modern_header_and_footer(self):
        raw = (
            "The Project Gutenberg eBook of Something\nLicence waffle here.\n"
            "*** START OF THE PROJECT GUTENBERG EBOOK AUTOBIOGRAPHY ***\n"
            "I was born in Boston.\n"
            "*** END OF THE PROJECT GUTENBERG EBOOK AUTOBIOGRAPHY ***\n"
            "More licence waffle."
        )
        assert strip_boilerplate(raw) == "I was born in Boston."

    def test_handles_the_older_small_print_marker(self):
        raw = (
            "legal text\n*END*THE SMALL PRINT! FOR PUBLIC DOMAIN ETEXTS*Ver.04.29.93*END*\n"
            "The body of the book.\n"
            "End of Project Gutenberg's EBook of Whatever\ntrailing"
        )
        assert "The body of the book." in strip_boilerplate(raw)
        assert "SMALL PRINT" not in strip_boilerplate(raw)

    def test_text_without_markers_is_returned_whole(self):
        assert strip_boilerplate("Just a plain book.") == "Just a plain book."

    def test_removes_transcriber_and_illustration_notes(self):
        raw = "Chapter one.\n[Illustration: a kite]\n[Transcriber's Note: fixed typos]\nMore text."
        out = strip_boilerplate(raw)
        assert "Illustration" not in out
        assert "Transcriber" not in out
        assert "Chapter one." in out

    def test_empty_input(self):
        assert strip_boilerplate("") == ""
        assert strip_boilerplate(None) == ""


class TestPaginate:
    def test_packs_paragraphs_up_to_the_word_budget(self):
        # Ten 100-word paragraphs with a 250-word budget: two fit, a third
        # would overshoot, so pages hold 200 words each rather than being cut
        # mid-paragraph at exactly 250.
        paragraphs = ["word " * 100 for _ in range(10)]
        pages = paginate("\n\n".join(paragraphs), page_words=250)
        assert len(pages) == 5
        assert all(len(p.split()) <= 250 for p in pages)

    def test_never_splits_a_paragraph(self):
        text = "short one.\n\n" + ("long " * 500)
        pages = paginate(text, page_words=100)
        assert any("long long" in p for p in pages)
        assert sum(p.count("long") for p in pages) == 500

    def test_a_paragraph_larger_than_the_budget_becomes_its_own_page(self):
        pages = paginate("word " * 900, page_words=100)
        assert len(pages) == 1

    def test_collapses_blank_line_runs(self):
        pages = paginate("one\n\n\n\n\ntwo", page_words=1000)
        assert pages == ["one\n\ntwo"]

    def test_empty_text_gives_no_pages(self):
        assert paginate("") == []
        assert paginate("   \n\n  ") == []

    def test_nonsense_budget_is_rejected(self):
        with pytest.raises(ValueError):
            paginate("text", page_words=0)

    def test_default_budget_is_a_readable_page(self):
        assert 300 <= DEFAULT_PAGE_WORDS <= 1200


# --------------------------------------------------------------------------
# a fake Gutendex + file server
# --------------------------------------------------------------------------

BODY = (
    "*** START OF THE PROJECT GUTENBERG EBOOK AUTOBIOGRAPHY ***\n\n"
    + "\n\n".join(f"Paragraph {i} " + "word " * 120 for i in range(12))
    + "\n\n*** END OF THE PROJECT GUTENBERG EBOOK AUTOBIOGRAPHY ***\n"
)

CATALOGUE = {
    "results": [
        {
            "id": 20203,
            "title": "The Autobiography of Benjamin Franklin",
            "authors": [{"name": "Franklin, Benjamin, 1706-1790"}],
            "formats": {
                "text/plain; charset=utf-8": "https://example.test/20203.txt",
                "application/zip": "https://example.test/20203.zip",
            },
        },
        {
            "id": 36338,
            "title": "The Life of Benjamin Franklin",
            "authors": [{"name": "Weems, Mason Locke"}],
            "formats": {"text/plain": "https://example.test/36338.txt"},
        },
        {
            "id": 99999,
            "title": "Rosalind Franklin and the Double Helix",
            "authors": [{"name": "Sayre, Anne"}],
            "formats": {"text/plain; charset=utf-8": "https://example.test/99999.txt"},
        },
        {
            "id": 12345,
            "title": "Poor Richard, by Benjamin Franklin",
            "authors": [{"name": "Franklin, Benjamin"}],
            "formats": {"application/pdf": "https://example.test/12345.pdf"},
        },
    ],
    "next": None,
}


class FakeGutenberg:
    def __init__(self, catalogue=None, body=BODY):
        self.catalogue = catalogue if catalogue is not None else CATALOGUE
        self.body = body
        self.json_calls: list[tuple[str, dict]] = []
        self.text_calls: list[str] = []

    def get_json(self, url, params):
        self.json_calls.append((url, dict(params)))
        return self.catalogue

    def get_text(self, url):
        self.text_calls.append(url)
        return self.body


@pytest.fixture
def fake():
    return FakeGutenberg()


@pytest.fixture
def fetcher(tmp_path, fake):
    return GutenbergFetcher(
        tmp_path, get_json=fake.get_json, get_text=fake.get_text, delay=0,
        page_words=250, min_page_chars=50,
    )


class TestSearchBooks:
    def test_keeps_only_books_by_or_about_the_person(self, fetcher):
        books = fetcher.search_books(PERSON)
        assert {b.id for b in books} == {20203, 36338}

    def test_records_how_each_book_relates(self, fetcher):
        by_id = {b.id: b for b in fetcher.search_books(PERSON)}
        assert by_id[20203].relation == "by"
        assert by_id[36338].relation == "about"

    def test_prefers_the_utf8_plain_text_url(self, fetcher):
        book = next(b for b in fetcher.search_books(PERSON) if b.id == 20203)
        assert book.text_url == "https://example.test/20203.txt"

    def test_skips_a_book_with_no_plain_text_download(self, fetcher):
        assert 12345 not in {b.id for b in fetcher.search_books(PERSON)}

    def test_respects_the_limit(self, fetcher):
        assert len(fetcher.search_books(PERSON, limit=1)) == 1

    def test_searches_by_the_person_name(self, fetcher, fake):
        fetcher.search_books(PERSON)
        assert fake.json_calls[0][1]["search"] == PERSON

    def test_follows_pagination(self, tmp_path):
        page_two = {"results": CATALOGUE["results"][1:], "next": None}
        page_one = {"results": CATALOGUE["results"][:1], "next": "https://example.test/next"}
        pages = [page_one, page_two]
        calls = []

        def get_json(url, params):
            calls.append(url)
            return pages[min(len(calls) - 1, 1)]

        fetcher = GutenbergFetcher(tmp_path, get_json=get_json, get_text=lambda u: BODY, delay=0)
        assert {b.id for b in fetcher.search_books(PERSON)} == {20203, 36338}
        assert len(calls) == 2


class TestParseHeader:
    def test_reads_the_title_and_author_from_the_file_header(self):
        raw = (
            "The Project Gutenberg eBook of Autobiography\n\n"
            "Title: Autobiography of Benjamin Franklin\n\n"
            "Author: Benjamin Franklin\n\n"
            "Editor: Frank Woodworth Pine\n\n"
            "*** START OF THE PROJECT GUTENBERG EBOOK AUTOBIOGRAPHY ***\n"
            "Title: not this one, it is in the body\n"
        )
        title, authors = parse_header(raw)
        assert title == "Autobiography of Benjamin Franklin"
        assert authors == ("Benjamin Franklin",)

    def test_ignores_fields_below_the_licence_marker(self):
        raw = (
            "Title: The Real Title\n"
            "*** START OF THE PROJECT GUTENBERG EBOOK X ***\n"
            "Author: Someone In The Body\n"
        )
        assert parse_header(raw) == ("The Real Title", ())

    def test_collects_several_authors(self):
        raw = "Title: T\nAuthor: One Person\nAuthor: Two Person\n*** START OF THE PROJECT GUTENBERG EBOOK X ***\n"
        assert parse_header(raw)[1] == ("One Person", "Two Person")

    def test_missing_header_returns_blanks(self):
        assert parse_header("just text") == ("", ())
        assert parse_header("") == ("", ())


class TestBooksById:
    """The escape hatch for when the catalogue is unreachable."""

    def test_builds_books_without_touching_the_catalogue(self, fetcher, fake):
        books = fetcher.books_by_id([20203, 40236], PERSON)
        assert [b.id for b in books] == [20203, 40236]
        assert fake.json_calls == []

    def test_uses_gutenbergs_own_plain_text_url(self, fetcher):
        book = fetcher.books_by_id([20203], PERSON)[0]
        assert book.text_url == GUTENBERG_TEXT_URL.format(id=20203)

    def test_skips_the_provenance_check(self, fetcher):
        assert fetcher.books_by_id([99999], PERSON)[0].relation == "requested"

    def test_no_ids_means_no_requests(self, fetcher, fake):
        assert fetcher.books_by_id([], PERSON) == []
        assert fake.json_calls == []

    def test_metadata_is_recovered_from_the_downloaded_file(self, tmp_path):
        raw = (
            "Title: Autobiography of Benjamin Franklin\n"
            "Author: Benjamin Franklin\n"
            + BODY
        )
        fetcher = GutenbergFetcher(
            tmp_path, get_json=lambda u, p: {}, get_text=lambda u: raw, delay=0,
            page_words=250, min_page_chars=50,
        )
        book = fetcher.books_by_id([20203], PERSON)[0]
        fetcher.fetch_book(book)
        assert book.title == "Autobiography of Benjamin Franklin"
        assert book.authors == ("Benjamin Franklin",)

    def test_a_file_with_no_header_still_gets_a_usable_title(self, tmp_path):
        fetcher = GutenbergFetcher(
            tmp_path, get_json=lambda u, p: {}, get_text=lambda u: BODY, delay=0,
            page_words=250, min_page_chars=50,
        )
        book = fetcher.books_by_id([777], PERSON)[0]
        fetcher.fetch_book(book)
        assert book.title == "Gutenberg ebook 777"

    def test_explicit_ids_survive_a_catalogue_failure(self, tmp_path):
        """A dead catalogue must not discard the books the user named."""

        def dead_catalogue(url, params):
            raise RuntimeError("The read operation timed out")

        raw = "Title: Memoirs of Benjamin Franklin\nAuthor: Benjamin Franklin\n" + BODY
        fetcher = GutenbergFetcher(
            tmp_path, get_json=dead_catalogue, get_text=lambda u: raw, delay=0,
            page_words=250, min_page_chars=50,
        )
        # max_books left at its default, so the search is attempted and fails.
        report = fetcher.fetch_corpus(PERSON, target_pages=5, book_ids=[40236])
        assert report.fetched == 5
        assert any("catalogue search failed" in e for e in report.errors)
        assert any("--ids" in e for e in report.errors)

    def test_a_catalogue_failure_with_no_explicit_ids_still_reports(self, tmp_path):
        def dead_catalogue(url, params):
            raise RuntimeError("The read operation timed out")

        fetcher = GutenbergFetcher(
            tmp_path, get_json=dead_catalogue, get_text=lambda u: BODY, delay=0
        )
        report = fetcher.fetch_corpus(PERSON, target_pages=5)
        assert report.fetched == 0
        assert any("catalogue search failed" in e for e in report.errors)

    def test_explicit_ids_work_when_the_catalogue_is_down(self, tmp_path):
        def dead_catalogue(url, params):
            raise RuntimeError("The read operation timed out")

        raw = "Title: Memoirs of Benjamin Franklin\nAuthor: Benjamin Franklin\n" + BODY
        fetcher = GutenbergFetcher(
            tmp_path, get_json=dead_catalogue, get_text=lambda u: raw, delay=0,
            page_words=250, min_page_chars=50,
        )
        report = fetcher.fetch_corpus(PERSON, target_pages=5, book_ids=[40236], max_books=1)
        assert report.fetched == 5
        assert report.errors == []
        saved = json.loads(sorted(tmp_path.glob("*.json"))[0].read_text())
        assert saved["book_title"] == "Memoirs of Benjamin Franklin"


class TestFetchCorpus:
    def test_writes_pages_with_provenance_metadata(self, fetcher, tmp_path):
        report = fetcher.fetch_corpus(PERSON, target_pages=10)
        assert report.fetched == 10
        files = sorted(tmp_path.glob("gutenberg-*.json"))
        assert len(files) == 10
        data = json.loads(files[0].read_text())
        assert data["source"] == "gutenberg"
        assert data["book_id"] == 20203
        assert data["relation"] == "by"
        assert "part" in data and "parts" in data
        assert data["url"] == "https://www.gutenberg.org/ebooks/20203"

    def test_page_titles_identify_the_book_and_the_part(self, fetcher, tmp_path):
        fetcher.fetch_corpus(PERSON, target_pages=3)
        titles = [json.loads(p.read_text())["title"] for p in sorted(tmp_path.glob("*.json"))]
        assert "The Autobiography of Benjamin Franklin (part 1 of" in titles[0]

    def test_books_by_the_person_come_first(self, fetcher, tmp_path):
        fetcher.fetch_corpus(PERSON, target_pages=4)
        ids = {json.loads(p.read_text())["book_id"] for p in tmp_path.glob("*.json")}
        assert ids == {20203}

    def test_stops_at_the_target(self, fetcher):
        assert fetcher.fetch_corpus(PERSON, target_pages=2).fetched == 2

    def test_boilerplate_is_not_in_the_saved_pages(self, fetcher, tmp_path):
        fetcher.fetch_corpus(PERSON, target_pages=5)
        for path in tmp_path.glob("*.json"):
            assert "PROJECT GUTENBERG EBOOK" not in json.loads(path.read_text())["text"]

    def test_is_resumable_and_does_not_refetch_a_book(self, fetcher, fake):
        fetcher.fetch_corpus(PERSON, target_pages=6)
        downloads = len(fake.text_calls)
        again = fetcher.fetch_corpus(PERSON, target_pages=6)
        assert again.fetched == 0
        assert again.reused == 6
        assert len(fake.text_calls) == downloads

    def test_no_matching_books_is_reported_not_raised(self, tmp_path, fake):
        fake.catalogue = {"results": [], "next": None}
        fetcher = GutenbergFetcher(
            tmp_path, get_json=fake.get_json, get_text=fake.get_text, delay=0
        )
        report = fetcher.fetch_corpus(PERSON, target_pages=5)
        assert report.fetched == 0
        assert any("no Project Gutenberg books" in e for e in report.errors)

    def test_a_failed_catalogue_search_is_reported_not_raised(self, tmp_path):
        def boom(url, params):
            raise RuntimeError("gutendex down")

        fetcher = GutenbergFetcher(tmp_path, get_json=boom, get_text=lambda u: "", delay=0)
        report = fetcher.fetch_corpus(PERSON, target_pages=5)
        assert any("catalogue search failed" in e for e in report.errors)

    def test_a_failed_download_skips_that_book_only(self, tmp_path, fake):
        def get_text(url):
            if "20203" in url:
                raise RuntimeError("connection reset")
            return BODY

        fetcher = GutenbergFetcher(
            tmp_path, get_json=fake.get_json, get_text=get_text, delay=0,
            page_words=250, min_page_chars=50,
        )
        report = fetcher.fetch_corpus(PERSON, target_pages=4)
        assert report.fetched == 4
        assert any("connection reset" in e for e in report.errors)
        ids = {json.loads(p.read_text())["book_id"] for p in tmp_path.glob("*.json")}
        assert ids == {36338}

    def test_a_book_with_no_usable_pages_is_reported(self, tmp_path, fake):
        fetcher = GutenbergFetcher(
            tmp_path, get_json=fake.get_json, get_text=lambda u: "tiny", delay=0
        )
        report = fetcher.fetch_corpus(PERSON, target_pages=5)
        assert report.rejected_short >= 1
        assert any("no usable pages" in e for e in report.errors)

    def test_progress_callback_reports_each_book(self, fetcher):
        seen = []
        fetcher.fetch_corpus(
            PERSON, target_pages=5, on_page=lambda done, target, label: seen.append(label)
        )
        assert any("Autobiography" in s for s in seen)

    def test_report_serialises(self, fetcher):
        json.dumps(fetcher.fetch_corpus(PERSON, target_pages=3).to_dict())


class TestIngestCompatibility:
    def test_gutenberg_pages_load_through_the_normal_loader(self, fetcher, tmp_path):
        from app.pipeline import load_documents

        fetcher.fetch_corpus(PERSON, target_pages=4)
        docs = list(load_documents(tmp_path))
        assert len(docs) == 4
        assert all(d.text.strip() for d in docs)
        assert all(d.source_url.startswith("https://www.gutenberg.org") for d in docs)

    def test_gutenberg_filenames_cannot_collide_with_wikipedia_pages(self, fetcher, tmp_path):
        fetcher.fetch_corpus(PERSON, target_pages=3)
        assert all(p.name.startswith("gutenberg-") for p in tmp_path.glob("*.json"))

    def test_pages_from_one_book_get_distinct_document_ids(self, fetcher, tmp_path):
        from app.pipeline import load_documents

        fetcher.fetch_corpus(PERSON, target_pages=5)
        ids = [d.doc_id for d in load_documents(tmp_path)]
        assert len(ids) == len(set(ids))


class TestBookDataclass:
    def test_url_is_derived_from_the_id(self):
        assert Book(id=42, title="T").url == "https://www.gutenberg.org/ebooks/42"


class TestPaginateLocalBook:
    """The route that cannot be blocked: a file the user downloaded themselves."""

    HEADER = (
        "The Project Gutenberg eBook of Autobiography of Benjamin Franklin\n\n"
        "Title: Autobiography of Benjamin Franklin\n\n"
        "Author: Benjamin Franklin\n\n"
        "Release date: November 1, 2006 [eBook #20203]\n\n"
    )

    @pytest.fixture
    def book_file(self, tmp_path):
        path = tmp_path / "pg20203.txt"
        path.write_text(self.HEADER + BODY, encoding="utf-8")
        return path

    def test_writes_pages_and_returns_the_count(self, book_file, tmp_path):
        out = tmp_path / "corpus"
        book, pages = paginate_local_book(book_file, out, page_words=250, min_page_chars=50)
        assert pages > 1
        assert len(list(out.glob("*.json"))) == pages

    def test_reads_title_author_and_ebook_number_from_the_header(self, book_file, tmp_path):
        book, _ = paginate_local_book(book_file, tmp_path / "c", page_words=250, min_page_chars=50)
        assert book.id == 20203
        assert book.title == "Autobiography of Benjamin Franklin"
        assert book.authors == ("Benjamin Franklin",)
        assert book.text_url == "https://www.gutenberg.org/ebooks/20203"

    def test_filenames_match_the_online_fetcher_so_both_can_coexist(self, book_file, tmp_path):
        out = tmp_path / "corpus"
        paginate_local_book(book_file, out, page_words=250, min_page_chars=50)
        assert all(p.name.startswith("gutenberg-20203-") for p in out.glob("*.json"))

    def test_strips_the_licence_boilerplate(self, book_file, tmp_path):
        out = tmp_path / "corpus"
        paginate_local_book(book_file, out, page_words=250, min_page_chars=50)
        for path in out.glob("*.json"):
            assert "PROJECT GUTENBERG EBOOK" not in json.loads(path.read_text())["text"]

    def test_records_provenance_as_local(self, book_file, tmp_path):
        out = tmp_path / "corpus"
        paginate_local_book(book_file, out, page_words=250, min_page_chars=50)
        data = json.loads(sorted(out.glob("*.json"))[0].read_text())
        assert data["relation"] == "local"
        assert data["source"] == "gutenberg"
        assert data["book_id"] == 20203

    def test_a_file_with_no_gutenberg_header_still_works(self, tmp_path):
        path = tmp_path / "some-memoir.txt"
        path.write_text("\n\n".join("Paragraph %d " % i + "word " * 120 for i in range(6)),
                        encoding="utf-8")
        out = tmp_path / "corpus"
        book, pages = paginate_local_book(path, out, page_words=250, min_page_chars=50)
        assert pages >= 1
        assert book.id == 0
        assert book.title == "some memoir"
        assert all(p.name.startswith("book-") for p in out.glob("*.json"))

    def test_an_explicit_title_overrides_the_header(self, book_file, tmp_path):
        book, _ = paginate_local_book(
            book_file, tmp_path / "c", title="My Own Label", page_words=250, min_page_chars=50
        )
        assert book.title == "My Own Label"

    def test_page_size_controls_the_page_count(self, book_file, tmp_path):
        _, few = paginate_local_book(book_file, tmp_path / "a", page_words=600, min_page_chars=50)
        _, many = paginate_local_book(book_file, tmp_path / "b", page_words=150, min_page_chars=50)
        assert many > few

    def test_pages_load_through_the_normal_loader(self, book_file, tmp_path):
        from app.pipeline import load_documents

        out = tmp_path / "corpus"
        _, pages = paginate_local_book(book_file, out, page_words=250, min_page_chars=50)
        docs = list(load_documents(out))
        assert len(docs) == pages
        assert all(d.source_url.endswith("20203") for d in docs)
