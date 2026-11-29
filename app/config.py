"""Configuration, read from the environment with safe defaults.

Secrets only ever arrive through environment variables. :meth:`Settings.public`
returns the same settings with every credential stripped, and that is the only
form written to run logs or handed to the browser.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path

__all__ = ["Settings", "load_dotenv", "SECRET_FIELDS"]

SECRET_FIELDS = ("anthropic_api_key", "openai_api_key", "voyage_api_key")


def load_dotenv(path: str | Path = ".env", *, override: bool = False) -> dict[str, str]:
    """Minimal ``.env`` reader so the app runs without extra dependencies.

    Lines may be ``KEY=value``, optionally quoted, with ``#`` comments. Keys
    already present in the environment win unless ``override`` is set.
    """
    path = Path(path)
    loaded: dict[str, str] = {}
    if not path.is_file():
        return loaded
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if not key:
            continue
        loaded[key] = value
        if override or key not in os.environ:
            os.environ[key] = value
    return loaded


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    try:
        return float(raw) if raw else default
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    try:
        return int(raw) if raw else default
    except ValueError:
        return default


@dataclass
class Settings:
    """Everything the pipeline needs to know, in one object."""

    # providers
    embed_provider: str = "hash"
    embed_model: str = ""
    embed_dim: int = 0  # 0 means "use the provider default"
    llm_provider: str = "echo"
    llm_model: str = ""
    # Any OpenAI-compatible endpoint: OpenRouter, Groq, DeepSeek, Together,
    # or a local Ollama / LM Studio server. Leave blank for OpenAI itself.
    llm_base_url: str = ""
    embed_base_url: str = ""

    # credentials (never logged, never serialised to the client)
    anthropic_api_key: str = field(default="", repr=False)
    openai_api_key: str = field(default="", repr=False)
    voyage_api_key: str = field(default="", repr=False)

    # chunking
    chunk_mode: str = "paragraph"
    chunk_target_words: int = 220
    chunk_overlap_words: int = 40
    paragraph_min_words: int = 15
    paragraph_max_words: int = 400

    # retrieval
    top_k: int = 6
    min_dense_score: float = 0.18
    min_coverage: float = 0.4
    dense_z: float = 3.0

    # generation
    max_answer_tokens: int = 700
    max_story_tokens: int = 4000

    # paths
    data_dir: Path = Path("data")

    # A read-only index shipped with the deployment, copied into data_dir on
    # startup when the working index is empty. It exists so the demo corpus and
    # the app's scratch space are not the same file: they were, briefly, and
    # running the app locally silently rewrote the committed demo -- load pages
    # about somebody else and the next deploy shipped them instead of Franklin.
    # Seeding happens only at startup, never after "Start over", so clearing
    # the corpus to upload your own person still leaves an empty index.
    demo_index: Path | None = None


    @classmethod
    def from_env(cls, *, dotenv: str | Path | None = ".env") -> "Settings":
        if dotenv:
            load_dotenv(dotenv)
        return cls(
            embed_provider=os.environ.get("EMBED_PROVIDER", "hash").strip() or "hash",
            embed_model=os.environ.get("EMBED_MODEL", "").strip(),
            embed_dim=_env_int("EMBED_DIM", 0),
            llm_provider=os.environ.get("LLM_PROVIDER", "echo").strip() or "echo",
            llm_model=os.environ.get("LLM_MODEL", "").strip(),
            llm_base_url=os.environ.get("LLM_BASE_URL", "").strip().rstrip("/"),
            embed_base_url=os.environ.get("EMBED_BASE_URL", "").strip().rstrip("/"),
            anthropic_api_key=os.environ.get("ANTHROPIC_API_KEY", "").strip(),
            openai_api_key=os.environ.get("OPENAI_API_KEY", "").strip(),
            voyage_api_key=os.environ.get("VOYAGE_API_KEY", "").strip(),
            chunk_mode=os.environ.get("CHUNK_MODE", "paragraph").strip() or "paragraph",
            chunk_target_words=_env_int("CHUNK_TARGET_WORDS", 220),
            chunk_overlap_words=_env_int("CHUNK_OVERLAP_WORDS", 40),
            paragraph_min_words=_env_int("PARAGRAPH_MIN_WORDS", 15),
            paragraph_max_words=_env_int("PARAGRAPH_MAX_WORDS", 400),
            top_k=_env_int("TOP_K", 6),
            min_dense_score=_env_float("MIN_DENSE_SCORE", 0.18),
            min_coverage=_env_float("MIN_COVERAGE", 0.4),
            dense_z=_env_float("DENSE_Z", 3.0),
            max_answer_tokens=_env_int("MAX_ANSWER_TOKENS", 700),
            max_story_tokens=_env_int("MAX_STORY_TOKENS", 4000),
            data_dir=Path(os.environ.get("BIOWEAVER_DATA", "data")),
            demo_index=(
                Path(raw_demo) if (raw_demo := os.environ.get("DEMO_INDEX", "").strip()) else None
            ),
        )

    # -- derived paths -----------------------------------------------------

    @property
    def corpus_dir(self) -> Path:
        return self.data_dir / "corpus"

    @property
    def index_path(self) -> Path:
        return self.data_dir / "index.sqlite3"

    @property
    def logs_dir(self) -> Path:
        return self.data_dir / "logs"

    def ensure_dirs(self) -> None:
        for path in (self.data_dir, self.corpus_dir, self.logs_dir):
            path.mkdir(parents=True, exist_ok=True)

    # -- redaction ---------------------------------------------------------

    def public(self) -> dict:
        """Settings as a plain dict with credentials replaced by a flag.

        This is the only representation that reaches run logs or the browser.
        """
        out = {
            "embed_provider": self.embed_provider,
            "embed_model": self.embed_model,
            "embed_dim": self.embed_dim,
            "llm_provider": self.llm_provider,
            "llm_model": self.llm_model,
            "llm_base_url": self.llm_base_url,
            "embed_base_url": self.embed_base_url,
            "chunk_mode": self.chunk_mode,
            "chunk_target_words": self.chunk_target_words,
            "chunk_overlap_words": self.chunk_overlap_words,
            "paragraph_min_words": self.paragraph_min_words,
            "paragraph_max_words": self.paragraph_max_words,
            "top_k": self.top_k,
            "min_dense_score": self.min_dense_score,
            "min_coverage": self.min_coverage,
            "dense_z": self.dense_z,
            "max_answer_tokens": self.max_answer_tokens,
            "max_story_tokens": self.max_story_tokens,
            "data_dir": str(self.data_dir),
            "demo_index": str(self.demo_index) if self.demo_index else "",
        }
        for name in SECRET_FIELDS:
            out[f"{name}_present"] = bool(getattr(self, name))
        return out

    def secret_values(self) -> list[str]:
        """Non-empty credential values, for scrubbing free text before logging."""
        return [v for v in (getattr(self, n) for n in SECRET_FIELDS) if v]

    def with_overrides(self, **kw) -> "Settings":
        """Copy with fields replaced; used by the API to accept per-run knobs."""
        return replace(self, **kw)
