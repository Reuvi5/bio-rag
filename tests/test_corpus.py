"""Tests for the Wikipedia corpus fetcher, with a fake HTTP layer.

No test here touches the network. The crawl logic -- which titles to keep,
which pages count as being about the person, resumability -- is what matters
and all of it is pure given an injectable ``get_json``.
"""

from __future__ import annotations

import json

import pytest

from app.corpus import (
    CorpusFetcher,
    count_mentions,
    mention_density,
    full_name_regex,
    is_relevant,
    keep_title,
    name_tokens,
    page_filename,
    prune_corpus,
    surname,
    wiki_url,
)

PERSON = "Edda Marlowe"


class TestSurname:
    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            ("Edda Marlowe", "marlowe"),
            ("Benjamin Franklin", "franklin"),
            ("Martin Luther King Jr.", "king"),
            ("Voltaire", "voltaire"),
            ("Émilie du Châtelet", "châtelet"),
            ("  spaced   out  ", "out"),
            ("", ""),
        ],
    )
    def test_cases(self, name, expected):
        assert surname(name) == expected


class TestKeepTitle:
    @pytest.mark.parametrize(
        "title",
        [
            "List of lighthouses",
            "Lists of keepers",
            "Index of maritime articles",
            "Outline of navigation",
            "Timeline of lighthouses",
            "Category:Lighthouses",
            "File:Light.jpg",
            "Template:Infobox",
            "Wikipedia:Manual of Style",
            "Talk:Edda Marlowe",
            "Marlowe (disambiguation)",
            "1838",
            "44 BC",
            "",
            "   ",
        ],
    )
    def test_rejects_navigation_and_non_articles(self, title):
        assert keep_title(title) is False

    @pytest.mark.parametrize(
        "title",
        ["Edda Marlowe", "Kestrel Rock", "Lighthouse", "Thornhaven Light Board", "HMS Juniper"],
    )
    def test_keeps_real_articles(self, title):
        assert keep_title(title) is True


class TestNameParsing:
    @pytest.mark.parametrize(
        ("person", "expected"),
        [
            ("Edda Marlowe", ["Edda", "Marlowe"]),
            ("Martin Luther King Jr.", ["Martin", "Luther", "King"]),
            ("Voltaire", ["Voltaire"]),
            ("", []),
        ],
    )
    def test_name_tokens_drops_suffixes(self, person, expected):
        assert name_tokens(person) == expected

    def test_full_name_regex_matches_flexible_whitespace(self):
        pattern = full_name_regex("Edda Marlowe")
        assert pattern.search("edda  marlowe kept the light")
        assert pattern.search("Edda\nMarlowe kept the light")

    def test_full_name_regex_does_not_match_the_surname_alone(self):
        assert not full_name_regex("Edda Marlowe").search("Marlowe kept the light")

    def test_full_name_regex_is_none_for_a_single_word_name(self):
        assert full_name_regex("Voltaire") is None

    def test_count_mentions_counts_both_forms(self):
        text = "Edda Marlowe kept the light. Marlowe also charted the shoals. Marlowe died."
        assert count_mentions(text, PERSON) == (1, 3)

    def test_count_mentions_for_a_single_word_name_reports_the_same_number(self):
        assert count_mentions("Voltaire wrote. Voltaire replied.", "Voltaire") == (2, 2)

    def test_count_mentions_on_empty_text(self):
        assert count_mentions("", PERSON) == (0, 0)


class TestIsRelevant:
    def test_accepts_a_page_that_discusses_the_person_by_name(self):
        text = (
            "Edda Marlowe rebuilt the reflector. The Light Board adopted Marlowe's "
            "design. Edda Marlowe was principal keeper."
        )
        assert is_relevant(text, PERSON)

    def test_rejects_a_passing_mention(self):
        assert not is_relevant("A lighthouse built in 1840. See also Marlowe.", PERSON)

    def test_rejects_a_page_that_never_uses_the_full_name(self):
        """The Rosalind Franklin / Grand Theft Auto failure: surname only."""
        text = " ".join(["Marlowe"] * 50) + " was a chemist in another field entirely."
        assert not is_relevant(text, PERSON)

    def test_a_surname_heavy_page_is_admitted_once_the_full_name_appears(self):
        text = "Edda Marlowe. Edda Marlowe again. " + " ".join(["Marlowe"] * 50)
        assert is_relevant(text, PERSON)

    def test_is_case_insensitive(self):
        assert is_relevant("EDDA MARLOWE and edda marlowe and Marlowe", PERSON)

    def test_does_not_match_inside_a_longer_word(self):
        assert not is_relevant("Marlowesque Marlowesque Marlowesque", PERSON)

    def test_both_thresholds_are_configurable(self):
        text = "Edda Marlowe kept the light."
        assert is_relevant(text, PERSON, min_mentions=1, min_full_name=1)
        assert not is_relevant(text, PERSON, min_mentions=1, min_full_name=2)
        assert not is_relevant(text, PERSON, min_mentions=5, min_full_name=1)

    def test_the_defaults_require_the_full_name_twice(self):
        once = "Edda Marlowe kept the light. Marlowe trimmed the lamp."
        twice = once + " Edda Marlowe died in 1902."
        assert not is_relevant(once, PERSON)
        assert is_relevant(twice, PERSON)

    def test_a_single_word_subject_is_governed_by_the_surname_count(self):
        assert is_relevant("Voltaire wrote. Voltaire replied. Voltaire left.", "Voltaire")
        assert not is_relevant("Voltaire wrote once.", "Voltaire")


class TestMentionDensity:
    def test_counts_surname_mentions_per_thousand_words(self):
        text = "Edda Marlowe. " + "word " * 1000
        assert mention_density(text, PERSON) == pytest.approx(1.0, abs=0.05)

    def test_a_long_page_naming_the_person_twice_has_low_density(self):
        text = "Edda Marlowe. Edda Marlowe. " + "word " * 10_000
        assert mention_density(text, PERSON) < 0.5

    def test_a_short_page_about_the_person_has_high_density(self):
        text = "Edda Marlowe kept the light and Marlowe charted the shoals."
        assert mention_density(text, PERSON) > 100

    def test_empty_text_has_zero_density(self):
        assert mention_density("", PERSON) == 0.0

    def test_density_gate_is_off_by_default(self):
        text = "Edda Marlowe. Edda Marlowe. " + "word " * 10_000
        assert is_relevant(text, PERSON)
        assert not is_relevant(text, PERSON, min_density=2.0)

    def test_density_gate_keeps_a_dense_page(self):
        text = "Edda Marlowe kept the light. Edda Marlowe charted the shoals."
        assert is_relevant(text, PERSON, min_density=2.0)

    def test_empty_inputs_are_not_relevant(self):
        assert not is_relevant("", PERSON)
        assert not is_relevant("Edda Marlowe Marlowe Marlowe", "")


class TestUrlsAndFilenames:
    def test_url_uses_underscores_and_percent_encoding(self):
        assert wiki_url("Kestrel Rock") == "https://en.wikipedia.org/wiki/Kestrel_Rock"
        assert "%27" in wiki_url("Marlowe's light")

    def test_filename_is_a_slug_with_a_json_suffix(self):
        assert page_filename("Early life of Édda Marlowe") == "early-life-of-edda-marlowe.json"


class FakeWiki:
    """A tiny in-memory Wikipedia."""

    def __init__(self, pages: dict[str, str], links: dict[str, list[str]] | None = None):
        self.pages = pages
        self.links = links or {}
        self.calls: list[dict] = []

    def __call__(self, params: dict) -> dict:
        self.calls.append(params)
        if params.get("list") == "search":
            query = params["srsearch"]
            hits = [t for t in self.pages if query.lower() in t.lower()]
            return {"query": {"search": [{"title": t} for t in hits]}}
        if params.get("prop") == "links":
            title = params["titles"]
            return {
                "query": {
                    "pages": [
                        {"title": title, "links": [{"title": t} for t in self.links.get(title, [])]}
                    ]
                }
            }
        if params.get("prop") == "extracts":
            title = params["titles"]
            if title not in self.pages:
                return {"query": {"pages": [{"title": title, "missing": True}]}}
            return {"query": {"pages": [{"title": title, "extract": self.pages[title]}]}}
        return {}


def body(mentions: int = 5, filler: int = 400, full_name: int = 2) -> str:
    """A page that passes the relevance rule: full name plus surname mentions."""
    return (
        ("Edda Marlowe kept the light. " * full_name)
        + ("Marlowe " * mentions)
        + ("word " * filler)
    )


class TestFetchPage:
    def test_returns_title_url_and_text(self, tmp_path):
        wiki = FakeWiki({"Edda Marlowe": body()})
        page = CorpusFetcher(tmp_path, get_json=wiki, delay=0).fetch_page("Edda Marlowe")
        assert page.title == "Edda Marlowe"
        assert page.url.endswith("Edda_Marlowe")
        assert "Marlowe" in page.text

    def test_missing_page_returns_none(self, tmp_path):
        wiki = FakeWiki({})
        assert CorpusFetcher(tmp_path, get_json=wiki, delay=0).fetch_page("Nope") is None

    def test_empty_extract_returns_none(self, tmp_path):
        wiki = FakeWiki({"Blank": "   "})
        assert CorpusFetcher(tmp_path, get_json=wiki, delay=0).fetch_page("Blank") is None


class TestFindSeed:
    def test_returns_the_first_usable_search_hit(self, tmp_path):
        wiki = FakeWiki({"Edda Marlowe": body(), "Edda Marlowe (disambiguation)": body()})
        assert CorpusFetcher(tmp_path, get_json=wiki, delay=0).find_seed_title("Edda Marlowe") == (
            "Edda Marlowe"
        )

    def test_skips_disambiguation_pages(self, tmp_path):
        wiki = FakeWiki({"Marlowe (disambiguation)": body(), "Marlowe": body()})
        assert CorpusFetcher(tmp_path, get_json=wiki, delay=0).find_seed_title("Marlowe") == "Marlowe"


class TestLinksFrom:
    def test_returns_deduplicated_filtered_titles(self, tmp_path):
        wiki = FakeWiki(
            {"Seed": body()},
            {"Seed": ["Kestrel Rock", "Kestrel Rock", "List of lighthouses", "1838", "Juniper"]},
        )
        titles = CorpusFetcher(tmp_path, get_json=wiki, delay=0).links_from("Seed")
        assert titles == ["Kestrel Rock", "Juniper"]

    def test_respects_the_limit(self, tmp_path):
        wiki = FakeWiki({"Seed": body()}, {"Seed": [f"Page {i}" for i in range(50)]})
        assert len(CorpusFetcher(tmp_path, get_json=wiki, delay=0).links_from("Seed", limit=7)) == 7


class TestFetchCorpus:
    def test_saves_relevant_pages_as_json(self, tmp_path):
        wiki = FakeWiki(
            {"Edda Marlowe": body(), "Kestrel Rock": body()},
            {"Edda Marlowe": ["Kestrel Rock"]},
        )
        report = CorpusFetcher(tmp_path, get_json=wiki, delay=0).fetch_corpus(
            PERSON, target_pages=5, max_hops=2
        )
        assert report.fetched == 2
        files = sorted(p.name for p in tmp_path.glob("*.json"))
        assert files == ["edda-marlowe.json", "kestrel-rock.json"]
        saved = json.loads((tmp_path / "kestrel-rock.json").read_text())
        assert saved["text"] and saved["url"] and saved["source"] == "wikipedia"
        assert saved["mentions"] >= 2

    def test_rejects_irrelevant_pages(self, tmp_path):
        wiki = FakeWiki(
            {"Edda Marlowe": body(), "Basalt": "word " * 600},
            {"Edda Marlowe": ["Basalt"]},
        )
        report = CorpusFetcher(tmp_path, get_json=wiki, delay=0).fetch_corpus(
            PERSON, target_pages=5
        )
        assert report.rejected_irrelevant == 1
        assert not (tmp_path / "basalt.json").exists()

    def test_rejects_stubs(self, tmp_path):
        wiki = FakeWiki(
            {"Edda Marlowe": body(), "Stub": "Marlowe Marlowe Marlowe"},
            {"Edda Marlowe": ["Stub"]},
        )
        report = CorpusFetcher(tmp_path, get_json=wiki, delay=0).fetch_corpus(
            PERSON, target_pages=5
        )
        assert report.rejected_short == 1

    def test_stops_at_the_target(self, tmp_path):
        pages = {f"Page {i}": body() for i in range(20)}
        pages["Edda Marlowe"] = body()
        wiki = FakeWiki(pages, {"Edda Marlowe": list(pages)})
        report = CorpusFetcher(tmp_path, get_json=wiki, delay=0).fetch_corpus(
            PERSON, target_pages=4
        )
        assert report.total_pages == 4

    def test_is_resumable_and_does_not_refetch(self, tmp_path):
        wiki = FakeWiki({"Edda Marlowe": body(), "Kestrel Rock": body()},
                        {"Edda Marlowe": ["Kestrel Rock"]})
        fetcher = CorpusFetcher(tmp_path, get_json=wiki, delay=0)
        fetcher.fetch_corpus(PERSON, target_pages=5)
        before = len(wiki.calls)
        again = fetcher.fetch_corpus(PERSON, target_pages=5)
        assert again.reused == 2
        assert again.fetched == 0
        assert len(wiki.calls) < before * 2

    def test_no_article_found_is_reported_not_raised(self, tmp_path):
        wiki = FakeWiki({})
        report = CorpusFetcher(tmp_path, get_json=wiki, delay=0).fetch_corpus(
            "Nobody At All", target_pages=3
        )
        assert report.fetched == 0
        assert any("no Wikipedia article" in e for e in report.errors)

    def test_a_failing_page_does_not_stop_the_crawl(self, tmp_path):
        class Flaky(FakeWiki):
            def __call__(self, params):
                if params.get("prop") == "extracts" and params.get("titles") == "Bad":
                    raise RuntimeError("boom")
                return super().__call__(params)

        wiki = Flaky(
            {"Edda Marlowe": body(), "Good": body()},
            {"Edda Marlowe": ["Bad", "Good"]},
        )
        report = CorpusFetcher(tmp_path, get_json=wiki, delay=0).fetch_corpus(
            PERSON, target_pages=5
        )
        assert report.fetched == 2  # seed plus Good
        assert any("boom" in e for e in report.errors)

    def test_explicit_seed_titles_skip_the_search(self, tmp_path):
        wiki = FakeWiki({"Kestrel Rock": body()})
        report = CorpusFetcher(tmp_path, get_json=wiki, delay=0).fetch_corpus(
            PERSON, target_pages=1, seed_titles=["Kestrel Rock"]
        )
        assert report.fetched == 1
        assert not any(c.get("list") == "search" for c in wiki.calls)

    def test_progress_callback_reports_each_page(self, tmp_path):
        wiki = FakeWiki({"Edda Marlowe": body()})
        seen = []
        CorpusFetcher(tmp_path, get_json=wiki, delay=0).fetch_corpus(
            PERSON, target_pages=1, on_page=lambda done, target, title: seen.append(title)
        )
        assert "Edda Marlowe" in seen

    def test_report_serialises(self, tmp_path):
        wiki = FakeWiki({"Edda Marlowe": body()})
        report = CorpusFetcher(tmp_path, get_json=wiki, delay=0).fetch_corpus(
            PERSON, target_pages=1
        )
        json.dumps(report.to_dict())

    def test_fetched_pages_load_through_the_normal_loader(self, tmp_path):
        from app.pipeline import load_documents

        wiki = FakeWiki({"Edda Marlowe": body()})
        CorpusFetcher(tmp_path, get_json=wiki, delay=0).fetch_corpus(PERSON, target_pages=1)
        docs = list(load_documents(tmp_path))
        assert len(docs) == 1
        assert docs[0].title == "Edda Marlowe"
        assert docs[0].source_url.endswith("Edda_Marlowe")


class TestRedirectAliases:
    """A page reachable under two names must be fetched and counted once.

    This is the bug that made a crawl report 379 pages while leaving 363 on
    disk: the API follows redirects, so a link titled "Whitfield Bell Jr"
    comes back as "Whitfield Bell Jr.". Recording only the resolved title let
    the page be fetched again under its other name, overwriting the same file
    and counting twice toward the target.
    """

    class RedirectingWiki(FakeWiki):
        """Two titles that both resolve to one canonical article."""

        ALIASES = {"Jane Franklin Mecom": "Jane Mecom", "Jane Mecom": "Jane Mecom"}

        def __call__(self, params):
            if params.get("prop") == "extracts":
                requested = params["titles"]
                resolved = self.ALIASES.get(requested)
                if resolved:
                    self.calls.append(params)
                    return {
                        "query": {
                            "pages": [{"title": resolved, "extract": self.pages[resolved]}]
                        }
                    }
            return super().__call__(params)

    @pytest.fixture
    def wiki(self):
        return self.RedirectingWiki(
            {"Edda Marlowe": body(), "Jane Mecom": body()},
            {"Edda Marlowe": ["Jane Franklin Mecom", "Jane Mecom"]},
        )

    def test_the_same_article_is_saved_once(self, tmp_path, wiki):
        report = CorpusFetcher(tmp_path, get_json=wiki, delay=0).fetch_corpus(
            PERSON, target_pages=10
        )
        assert len(list(tmp_path.glob("*.json"))) == 2  # the seed plus Jane Mecom
        assert report.fetched == 2

    def test_the_reported_count_matches_the_files_on_disk(self, tmp_path, wiki):
        report = CorpusFetcher(tmp_path, get_json=wiki, delay=0).fetch_corpus(
            PERSON, target_pages=10
        )
        assert report.total_pages == len(list(tmp_path.glob("*.json")))

    def test_the_alias_is_not_downloaded_twice(self, tmp_path, wiki):
        CorpusFetcher(tmp_path, get_json=wiki, delay=0).fetch_corpus(PERSON, target_pages=10)
        extract_calls = [c["titles"] for c in wiki.calls if c.get("prop") == "extracts"]
        assert len(extract_calls) == len(set(extract_calls))

    def test_a_title_is_never_requested_twice_even_when_linked_twice(self, tmp_path):
        wiki = FakeWiki(
            {"Edda Marlowe": body(), "Kestrel Rock": body()},
            {"Edda Marlowe": ["Kestrel Rock", "Kestrel Rock", "Kestrel Rock"]},
        )
        CorpusFetcher(tmp_path, get_json=wiki, delay=0).fetch_corpus(PERSON, target_pages=10)
        requested = [c["titles"] for c in wiki.calls if c.get("prop") == "extracts"]
        assert requested.count("Kestrel Rock") == 1


class TestExpansionRanking:
    def test_expansion_follows_the_pages_most_about_the_person(self, tmp_path):
        """Ranking by surname alone is what drags in a dozen Yale buildings."""
        wiki = FakeWiki(
            {
                "Edda Marlowe": body(),
                # Heavy on the surname, light on the person: a page named after
                # her, not about her.
                "Marlowe College": body(mentions=40, full_name=2),
                # Fewer surname hits, far more of the actual person.
                "Letters of Edda Marlowe": body(mentions=2, full_name=12),
                "College Building": body(),
                "Her Correspondence": body(),
            },
            {
                "Edda Marlowe": ["Marlowe College", "Letters of Edda Marlowe"],
                "Marlowe College": ["College Building"],
                "Letters of Edda Marlowe": ["Her Correspondence"],
            },
        )
        fetcher = CorpusFetcher(tmp_path, get_json=wiki, delay=0)
        fetcher.fetch_corpus(PERSON, target_pages=5, max_hops=2)
        expanded = [c["titles"] for c in wiki.calls if c.get("prop") == "links"]
        # The seed is expanded first; after that the order is by how much each
        # page is actually about the person.
        assert expanded[0] == "Edda Marlowe"
        assert expanded.index("Letters of Edda Marlowe") < expanded.index("Marlowe College")


class TestPruneCorpus:
    @pytest.fixture
    def corpus(self, tmp_path):
        directory = tmp_path / "corpus"
        directory.mkdir()
        pages = {
            "good.json": {"title": "Edda Marlowe", "text": body()},
            "surname-only.json": {
                "title": "Rosalind Marlowe",
                "text": " ".join(["Marlowe"] * 60) + " " + "word " * 400,
            },
            "stub.json": {"title": "Tiny", "text": "Edda Marlowe was brief."},
            "unrelated.json": {"title": "Basalt", "text": "word " * 600},
        }
        for name, data in pages.items():
            (directory / name).write_text(json.dumps(data), encoding="utf-8")
        (directory / "broken.json").write_text("{not json", encoding="utf-8")
        return directory

    def test_keeps_the_relevant_page_and_moves_the_rest(self, corpus):
        report = prune_corpus(corpus, PERSON)
        assert report.kept == 1
        assert report.moved == 3
        assert report.unreadable == 1
        assert (corpus / "good.json").is_file()
        assert not (corpus / "surname-only.json").exists()

    def test_moves_rather_than_deletes(self, corpus):
        report = prune_corpus(corpus, PERSON)
        moved = corpus.parent / "corpus_rejected"
        assert moved.is_dir()
        assert (moved / "surname-only.json").is_file()
        assert report.destination == str(moved)

    def test_records_a_reason_and_the_counts_for_each_rejection(self, corpus):
        report = prune_corpus(corpus, PERSON)
        reasons = {r["file"]: r["reason"] for r in report.rejected}
        assert "full name appears 0 time(s)" in reasons["surname-only.json"]
        assert "too short" in reasons["stub.json"]
        assert "unreadable" in reasons["broken.json"]
        entry = next(r for r in report.rejected if r["file"] == "surname-only.json")
        assert entry["surname_mentions"] == 60
        assert entry["full_name_mentions"] == 0

    def test_dry_run_moves_nothing(self, corpus):
        report = prune_corpus(corpus, PERSON, dry_run=True)
        assert report.moved == 0
        assert len(report.rejected) == 4
        assert (corpus / "surname-only.json").is_file()
        assert not (corpus.parent / "corpus_rejected").exists()

    def test_thresholds_are_configurable(self, corpus):
        assert prune_corpus(corpus, PERSON, min_mentions=99, dry_run=True).kept == 0

    def test_a_custom_destination_is_honoured(self, corpus, tmp_path):
        elsewhere = tmp_path / "quarantine"
        prune_corpus(corpus, PERSON, rejected_dir=elsewhere)
        assert (elsewhere / "surname-only.json").is_file()

    def test_a_name_clash_in_the_destination_does_not_overwrite(self, corpus, tmp_path):
        rejected = corpus.parent / "corpus_rejected"
        rejected.mkdir()
        (rejected / "surname-only.json").write_text("earlier", encoding="utf-8")
        prune_corpus(corpus, PERSON)
        assert (rejected / "surname-only.json").read_text() == "earlier"
        assert (rejected / "surname-only-1.json").is_file()

    def test_an_empty_corpus_is_handled(self, tmp_path):
        empty = tmp_path / "empty"
        empty.mkdir()
        report = prune_corpus(empty, PERSON)
        assert report.checked == 0 and report.kept == 0

    def test_report_serialises(self, corpus):
        json.dumps(prune_corpus(corpus, PERSON, dry_run=True).to_dict())

    def test_pruning_is_idempotent(self, corpus):
        first = prune_corpus(corpus, PERSON)
        second = prune_corpus(corpus, PERSON)
        # The unreadable file is reported but left in place, so it is seen
        # again on the second pass.
        assert second.checked == first.kept + first.unreadable
        assert second.kept == first.kept
        assert second.moved == 0
