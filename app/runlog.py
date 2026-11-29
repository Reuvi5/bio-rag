"""Run logs: one directory per run, append-only, safe to publish.

The assignment asks for "every query, the chunk IDs it retrieved, and the
prompt you sent". A run directory holds exactly that, plus the audit, so the
whole handin is a folder you can commit:

    data/logs/2026-11-24T18-05-11Z-benjamin-franklin/
        run.json        settings, corpus stats, gate, totals
        queries.jsonl   one record per query: question, chunks, prompt, reply, audit
        story.json      the weave prompt, the reply, the audit
        story.md        the story on its own, ready to hand in
        audit.md        the human-readable review

Every string written passes through :func:`scrub`, which removes any API key
value present in the settings. The logs are meant to be public; a run log that
leaks a key would be a worse failure than anything it was built to catch.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from .textutil import slugify

__all__ = ["RunLog", "scrub", "new_run_id"]

_KEY_PATTERN = re.compile(
    r"\b(?:sk-[A-Za-z0-9_\-]{12,}|pa-[A-Za-z0-9_\-]{12,}|sk-ant-[A-Za-z0-9_\-]{12,})\b"
)
_REDACTED = "[redacted]"


def new_run_id(person: str, *, now: datetime | None = None) -> str:
    """Timestamped, filesystem-safe run identifier."""
    now = now or datetime.now(timezone.utc)
    stamp = now.strftime("%Y-%m-%dT%H-%M-%SZ")
    return f"{stamp}-{slugify(person, max_length=40)}"


def scrub(value: Any, secrets: list[str] | None = None) -> Any:
    """Recursively remove credentials from anything about to be written.

    Removes exact secret values supplied by the caller, and anything matching
    a known key shape, so a key pasted into a prompt by accident is caught too.
    """
    secrets = [s for s in (secrets or []) if s]
    if isinstance(value, str):
        for secret in secrets:
            value = value.replace(secret, _REDACTED)
        return _KEY_PATTERN.sub(_REDACTED, value)
    if isinstance(value, dict):
        return {k: scrub(v, secrets) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [scrub(v, secrets) for v in value]
    return value


class RunLog:
    """Writer for one run's log directory."""

    def __init__(
        self,
        root: str | Path,
        run_id: str,
        *,
        secrets: list[str] | None = None,
        unique: bool = False,
    ) -> None:
        root = Path(root)
        if unique and (root / run_id).exists():
            # Two runs in the same second must not write into one directory and
            # interleave their queries.jsonl.
            for suffix in range(2, 1000):
                if not (root / f"{run_id}-{suffix}").exists():
                    run_id = f"{run_id}-{suffix}"
                    break
        self.run_id = run_id
        self.dir = root / run_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.secrets = [s for s in (secrets or []) if s]
        self._n_queries = 0

    # -- paths -------------------------------------------------------------

    @property
    def run_path(self) -> Path:
        return self.dir / "run.json"

    @property
    def queries_path(self) -> Path:
        return self.dir / "queries.jsonl"

    @property
    def story_path(self) -> Path:
        return self.dir / "story.json"

    @property
    def story_markdown_path(self) -> Path:
        return self.dir / "story.md"

    @property
    def audit_path(self) -> Path:
        return self.dir / "audit.md"

    def files(self) -> list[str]:
        return sorted(p.name for p in self.dir.iterdir() if p.is_file())

    # -- writes ------------------------------------------------------------

    def _dump(self, path: Path, payload: Any) -> None:
        path.write_text(
            json.dumps(scrub(payload, self.secrets), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    def write_header(self, payload: dict) -> None:
        """Write ``run.json``. Call once at the start; :meth:`finish` updates it."""
        self._header = dict(payload)
        self._dump(self.run_path, self._header)

    def log_query(self, record: dict) -> None:
        """Append one query record to ``queries.jsonl``."""
        line = json.dumps(scrub(record, self.secrets), ensure_ascii=False)
        with self.queries_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
        self._n_queries += 1

    def log_story(self, record: dict) -> None:
        self._dump(self.story_path, record)

    def dump_json(self, name: str, payload: Any) -> Path:
        """Write any extra scrubbed JSON file into the run directory."""
        path = self.dir / name
        self._dump(path, payload)
        return path

    def write_text(self, name: str, text: str) -> Path:
        path = self.dir / name
        path.write_text(scrub(text, self.secrets), encoding="utf-8")
        return path

    def finish(self, summary: dict) -> None:
        """Merge totals into ``run.json``."""
        header = getattr(self, "_header", {})
        header.update(summary)
        header["n_query_records"] = self._n_queries
        header["files"] = self.files() + ["run.json"]
        self._header = header
        self._dump(self.run_path, header)

    # -- reads -------------------------------------------------------------

    def read_header(self) -> dict:
        if not self.run_path.is_file():
            return {}
        return json.loads(self.run_path.read_text(encoding="utf-8"))

    def iter_query_records(self) -> Iterator[dict]:
        if not self.queries_path.is_file():
            return
        for line in self.queries_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                yield json.loads(line)

    def read_story(self) -> dict:
        if not self.story_path.is_file():
            return {}
        return json.loads(self.story_path.read_text(encoding="utf-8"))

    # -- discovery ---------------------------------------------------------

    @staticmethod
    def list_runs(root: str | Path) -> list[str]:
        """Run IDs under ``root``, newest first."""
        root = Path(root)
        if not root.is_dir():
            return []
        return sorted(
            (p.name for p in root.iterdir() if p.is_dir()),
            reverse=True,
        )
