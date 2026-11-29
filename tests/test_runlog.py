"""Tests for run logs, with particular attention to secret redaction.

The logs are meant to be committed to a public repository, so a leaked key in
a log file would be a worse failure than any hallucination the logs exist to
catch.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from app.runlog import RunLog, new_run_id, scrub


class TestNewRunId:
    def test_contains_a_timestamp_and_the_person_slug(self):
        when = datetime(2026, 11, 24, 18, 5, 11, tzinfo=timezone.utc)
        assert new_run_id("Benjamin Franklin", now=when) == "2026-11-24T18-05-11Z-benjamin-franklin"

    def test_is_filesystem_safe_for_awkward_names(self):
        run_id = new_run_id("Émilie du Châtelet / 1706", now=datetime(2026, 1, 1, tzinfo=timezone.utc))
        assert "/" not in run_id
        assert run_id.endswith("emilie-du-chatelet-1706")

    def test_sorts_chronologically_as_a_string(self):
        early = new_run_id("x", now=datetime(2026, 1, 1, tzinfo=timezone.utc))
        late = new_run_id("x", now=datetime(2026, 2, 1, tzinfo=timezone.utc))
        assert early < late


class TestScrub:
    def test_removes_an_exact_secret_from_a_string(self):
        assert scrub("key is sk-abc123", ["sk-abc123"]) == "key is [redacted]"

    def test_removes_key_shaped_strings_even_when_not_supplied(self):
        out = scrub("Authorization: Bearer sk-ant-api03-ABCDEFGHIJKLMNOP")
        assert "sk-ant" not in out
        assert "[redacted]" in out

    def test_walks_nested_dicts_and_lists(self):
        payload = {"a": ["sk-secret-value-123", {"b": "sk-secret-value-123"}]}
        out = scrub(payload, ["sk-secret-value-123"])
        assert out["a"][0] == "[redacted]"
        assert out["a"][1]["b"] == "[redacted]"

    def test_leaves_other_types_alone(self):
        assert scrub({"n": 1, "f": 1.5, "b": True, "none": None}) == {
            "n": 1, "f": 1.5, "b": True, "none": None
        }

    def test_tuples_become_lists_for_json(self):
        assert scrub(("a", "b")) == ["a", "b"]

    def test_empty_secret_values_are_ignored(self):
        assert scrub("unchanged text", ["", None]) == "unchanged text"


class TestRunLogWriting:
    @pytest.fixture
    def log(self, tmp_path):
        return RunLog(tmp_path / "logs", "run-1", secrets=["sk-topsecret-1234"])

    def test_creates_the_directory(self, log):
        assert log.dir.is_dir()

    def test_header_round_trips(self, log):
        log.write_header({"person": "Edda Marlowe", "settings": {"top_k": 4}})
        assert log.read_header()["person"] == "Edda Marlowe"

    def test_header_is_scrubbed(self, log):
        log.write_header({"note": "token sk-topsecret-1234 here"})
        assert "sk-topsecret-1234" not in log.run_path.read_text()
        assert "[redacted]" in log.read_header()["note"]

    def test_query_records_append_one_json_object_per_line(self, log):
        log.log_query({"query_id": "q01"})
        log.log_query({"query_id": "q02"})
        lines = log.queries_path.read_text().strip().splitlines()
        assert len(lines) == 2
        assert [json.loads(line)["query_id"] for line in lines] == ["q01", "q02"]

    def test_query_records_are_scrubbed(self, log):
        log.log_query({"prompt": {"user": "key sk-topsecret-1234"}})
        assert "sk-topsecret-1234" not in log.queries_path.read_text()

    def test_iter_query_records_reads_them_back(self, log):
        log.log_query({"query_id": "q01", "answer": "text"})
        assert list(log.iter_query_records())[0]["answer"] == "text"

    def test_iter_query_records_is_empty_before_anything_is_written(self, log):
        assert list(log.iter_query_records()) == []

    def test_story_round_trips(self, log):
        log.log_story({"text": "## Origins\n\nBorn in 1838. [a::0001]"})
        assert "Origins" in log.read_story()["text"]

    def test_read_story_is_empty_when_absent(self, log):
        assert log.read_story() == {}

    def test_write_text_scrubs_too(self, log):
        path = log.write_text("story.md", "key sk-topsecret-1234")
        assert "sk-topsecret-1234" not in path.read_text()

    def test_finish_merges_the_summary_and_counts_records(self, log):
        log.write_header({"person": "Edda Marlowe"})
        log.log_query({"query_id": "q01"})
        log.finish({"queries_run": 1})
        header = log.read_header()
        assert header["person"] == "Edda Marlowe"
        assert header["queries_run"] == 1
        assert header["n_query_records"] == 1
        assert "queries.jsonl" in header["files"]

    def test_finish_without_a_header_still_writes(self, log):
        log.finish({"queries_run": 0})
        assert log.read_header()["queries_run"] == 0

    def test_dump_json_writes_an_extra_scrubbed_file(self, log):
        path = log.dump_json("canary.json", {"answer": "sk-topsecret-1234"})
        assert path.name == "canary.json"
        assert "sk-topsecret-1234" not in path.read_text()

    def test_files_lists_what_was_written(self, log):
        log.write_header({})
        log.log_query({"query_id": "q01"})
        log.write_text("story.md", "x")
        assert set(log.files()) >= {"run.json", "queries.jsonl", "story.md"}

    def test_json_is_written_as_utf8_not_escaped(self, log):
        log.write_header({"person": "Émilie du Châtelet"})
        assert "Émilie" in log.run_path.read_text(encoding="utf-8")


class TestListRuns:
    def test_lists_run_directories_newest_first(self, tmp_path):
        root = tmp_path / "logs"
        for name in ("2026-01-01T00-00-00Z-a", "2026-06-01T00-00-00Z-b"):
            (root / name).mkdir(parents=True)
        assert RunLog.list_runs(root)[0].startswith("2026-06")

    def test_missing_root_is_empty(self, tmp_path):
        assert RunLog.list_runs(tmp_path / "nothing") == []

    def test_files_are_not_mistaken_for_runs(self, tmp_path):
        root = tmp_path / "logs"
        root.mkdir()
        (root / "stray.txt").write_text("x")
        assert RunLog.list_runs(root) == []
