"""Tests for settings loading and, especially, credential redaction."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.config import SECRET_FIELDS, Settings, load_dotenv


class TestLoadDotenv:
    def test_reads_key_value_pairs(self, tmp_path, monkeypatch):
        path = tmp_path / ".env"
        path.write_text("EMBED_PROVIDER=voyage\nTOP_K=9\n", encoding="utf-8")
        monkeypatch.delenv("EMBED_PROVIDER", raising=False)
        monkeypatch.delenv("TOP_K", raising=False)
        loaded = load_dotenv(path)
        assert loaded["EMBED_PROVIDER"] == "voyage"
        assert loaded["TOP_K"] == "9"

    def test_strips_quotes_and_whitespace(self, tmp_path, monkeypatch):
        path = tmp_path / ".env"
        path.write_text('LLM_MODEL = "claude-sonnet-4-5" \n', encoding="utf-8")
        monkeypatch.delenv("LLM_MODEL", raising=False)
        assert load_dotenv(path)["LLM_MODEL"] == "claude-sonnet-4-5"

    def test_ignores_comments_and_blank_lines(self, tmp_path):
        path = tmp_path / ".env"
        path.write_text("# a comment\n\nA=1\nnot a pair\n", encoding="utf-8")
        assert load_dotenv(path) == {"A": "1"}

    def test_existing_environment_wins_by_default(self, tmp_path, monkeypatch):
        monkeypatch.setenv("TOP_K", "3")
        path = tmp_path / ".env"
        path.write_text("TOP_K=99\n", encoding="utf-8")
        load_dotenv(path)
        import os

        assert os.environ["TOP_K"] == "3"

    def test_override_replaces_the_environment(self, tmp_path, monkeypatch):
        monkeypatch.setenv("TOP_K", "3")
        path = tmp_path / ".env"
        path.write_text("TOP_K=99\n", encoding="utf-8")
        load_dotenv(path, override=True)
        import os

        assert os.environ["TOP_K"] == "99"

    def test_a_missing_file_is_not_an_error(self, tmp_path):
        assert load_dotenv(tmp_path / "absent.env") == {}


class TestFromEnv:
    def test_defaults_are_offline_and_keyless(self, tmp_path, monkeypatch):
        for name in (
            "EMBED_PROVIDER", "LLM_PROVIDER", "TOP_K", "ANTHROPIC_API_KEY",
            "OPENAI_API_KEY", "VOYAGE_API_KEY", "BIOWEAVER_DATA", "EMBED_MODEL",
            "LLM_MODEL", "MIN_DENSE_SCORE", "MIN_LEXICAL_SCORE", "DENSE_Z",
            "CHUNK_TARGET_WORDS", "CHUNK_OVERLAP_WORDS", "EMBED_DIM",
        ):
            monkeypatch.delenv(name, raising=False)
        settings = Settings.from_env(dotenv=tmp_path / "none.env")
        assert settings.embed_provider == "hash"
        assert settings.llm_provider == "echo"
        assert settings.top_k == 6

    def test_reads_numbers_and_floats(self, monkeypatch, tmp_path):
        monkeypatch.setenv("TOP_K", "11")
        monkeypatch.setenv("MIN_DENSE_SCORE", "0.42")
        settings = Settings.from_env(dotenv=tmp_path / "none.env")
        assert settings.top_k == 11
        assert settings.min_dense_score == 0.42

    def test_unparseable_numbers_fall_back_to_the_default(self, monkeypatch, tmp_path):
        monkeypatch.setenv("TOP_K", "lots")
        monkeypatch.setenv("MIN_DENSE_SCORE", "high")
        settings = Settings.from_env(dotenv=tmp_path / "none.env")
        assert settings.top_k == 6
        assert settings.min_dense_score == 0.18

    def test_data_dir_is_honoured(self, monkeypatch, tmp_path):
        monkeypatch.setenv("BIOWEAVER_DATA", str(tmp_path / "elsewhere"))
        settings = Settings.from_env(dotenv=tmp_path / "none.env")
        assert settings.data_dir == tmp_path / "elsewhere"


class TestDerivedPaths:
    def test_paths_hang_off_the_data_directory(self, tmp_path):
        settings = Settings(data_dir=tmp_path / "d")
        assert settings.corpus_dir == tmp_path / "d" / "corpus"
        assert settings.index_path == tmp_path / "d" / "index.sqlite3"
        assert settings.logs_dir == tmp_path / "d" / "logs"

    def test_ensure_dirs_creates_them_idempotently(self, tmp_path):
        settings = Settings(data_dir=tmp_path / "d")
        settings.ensure_dirs()
        settings.ensure_dirs()
        assert settings.corpus_dir.is_dir()
        assert settings.logs_dir.is_dir()


class TestRedaction:
    @pytest.fixture
    def with_keys(self, tmp_path):
        return Settings(
            anthropic_api_key="sk-ant-secret",
            openai_api_key="sk-openai-secret",
            voyage_api_key="pa-voyage-secret",
            data_dir=tmp_path,
        )

    def test_public_contains_no_key_values(self, with_keys):
        import json

        text = json.dumps(with_keys.public())
        for secret in ("sk-ant-secret", "sk-openai-secret", "pa-voyage-secret"):
            assert secret not in text

    def test_public_reports_only_whether_a_key_is_present(self, with_keys):
        public = with_keys.public()
        assert public["anthropic_api_key_present"] is True
        assert Settings().public()["anthropic_api_key_present"] is False

    def test_public_keeps_the_knobs_a_marker_needs(self, with_keys):
        public = with_keys.public()
        for field in (
            "embed_provider", "llm_provider", "top_k", "min_dense_score",
            "min_coverage", "dense_z", "chunk_target_words", "chunk_overlap_words",
        ):
            assert field in public

    def test_secret_values_lists_only_non_empty_keys(self, with_keys):
        assert len(with_keys.secret_values()) == 3
        assert Settings().secret_values() == []

    def test_repr_does_not_leak_keys(self, with_keys):
        assert "sk-ant-secret" not in repr(with_keys)

    def test_every_secret_field_exists_on_the_dataclass(self):
        settings = Settings()
        for name in SECRET_FIELDS:
            assert hasattr(settings, name)


class TestOverrides:
    def test_with_overrides_returns_a_copy(self, tmp_path):
        original = Settings(top_k=6, data_dir=tmp_path)
        changed = original.with_overrides(top_k=12)
        assert original.top_k == 6
        assert changed.top_k == 12

    def test_overrides_keep_credentials(self, tmp_path):
        original = Settings(anthropic_api_key="k", data_dir=tmp_path)
        assert original.with_overrides(top_k=2).anthropic_api_key == "k"

    def test_unknown_field_is_rejected(self, tmp_path):
        with pytest.raises(TypeError):
            Settings(data_dir=tmp_path).with_overrides(nonsense=1)


class TestDemoIndex:
    """A shipped demo corpus, kept apart from the index the app writes to."""

    def test_defaults_to_none(self, monkeypatch):
        monkeypatch.delenv("DEMO_INDEX", raising=False)
        assert Settings.from_env(dotenv=None).demo_index is None

    def test_read_from_the_environment(self, monkeypatch):
        monkeypatch.setenv("DEMO_INDEX", "  demo/index.sqlite3  ")
        assert Settings.from_env(dotenv=None).demo_index == Path("demo/index.sqlite3")

    def test_blank_is_none_not_a_path_to_nowhere(self, monkeypatch):
        monkeypatch.setenv("DEMO_INDEX", "   ")
        assert Settings.from_env(dotenv=None).demo_index is None

    def test_is_never_the_working_index(self, monkeypatch):
        """The bug this guards: one file serving as demo and scratch space."""
        monkeypatch.setenv("DEMO_INDEX", "demo/index.sqlite3")
        monkeypatch.setenv("BIOWEAVER_DATA", "data")
        config = Settings.from_env(dotenv=None)
        assert config.demo_index != config.index_path

    def test_reaches_the_browser_as_a_string(self):
        assert Settings(demo_index=Path("demo/i.sqlite3")).public()["demo_index"] == "demo/i.sqlite3"
        assert Settings(demo_index=None).public()["demo_index"] == ""
