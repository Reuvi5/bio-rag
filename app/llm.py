"""Generation clients.

* ``AnthropicLLM`` / ``OpenAILLM`` -- real generation, temperature 0 for
  reproducibility.
* ``ExtractiveLLM`` -- no key, no network. It lifts the leading sentence from
  the top snippets and attaches their citations. The prose is blunt, but it is
  perfectly grounded, which means the app, the audit and the canary test all
  work on a fresh clone before anyone has signed up for anything.
* ``ScriptedLLM`` -- returns canned text and records every call. The test suite
  uses it to assert on the exact prompt that was sent.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Callable, Protocol, Sequence, runtime_checkable

from .prompts import NOT_IN_SOURCES, SNIPPET_RE, Prompt
from .textutil import content_stems, split_sentences

__all__ = [
    "LLMClient",
    "LLMError",
    "LLMResponse",
    "AnthropicLLM",
    "OpenAILLM",
    "ExtractiveLLM",
    "ScriptedLLM",
    "get_llm",
]

_SNIPPET_RE = SNIPPET_RE
_SECTION_RE = re.compile(r"^### Section: (?P<heading>.+?)$", re.MULTILINE)


class LLMError(RuntimeError):
    """Raised when generation fails."""


@dataclass
class LLMResponse:
    """What came back, plus enough metadata to log the call honestly."""

    text: str
    model: str
    provider: str
    usage: dict = field(default_factory=dict)
    stop_reason: str = ""

    def to_log(self) -> dict:
        return {
            "provider": self.provider,
            "model": self.model,
            "usage": self.usage,
            "stop_reason": self.stop_reason,
            "text": self.text,
        }


@runtime_checkable
class LLMClient(Protocol):
    name: str
    model: str

    def complete(self, prompt: Prompt, *, max_tokens: int = 1000) -> LLMResponse: ...


# --------------------------------------------------------------------------
# hosted
# --------------------------------------------------------------------------


class _HttpLLM:
    """Shared retry/transport behaviour. Tests override ``_post_json``."""

    name = "http"
    endpoint = ""
    max_retries = 4

    def __init__(self, api_key: str, model: str, timeout: float = 120.0) -> None:
        if not api_key:
            raise LLMError(
                f"{self.name} needs an API key; set it in .env or use LLM_PROVIDER=extractive"
            )
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    def _headers(self) -> dict:
        raise NotImplementedError

    def _payload(self, prompt: Prompt, max_tokens: int) -> dict:
        raise NotImplementedError

    def _parse(self, data: dict) -> LLMResponse:
        raise NotImplementedError

    def _post_json(self, payload: dict, headers: dict) -> dict:
        import httpx  # lazy: the offline path needs no httpx

        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                response = httpx.post(
                    self.endpoint, json=payload, headers=headers, timeout=self.timeout
                )
                if response.status_code == 429 or response.status_code >= 500:
                    raise LLMError(f"{self.name} returned {response.status_code}")
                if response.status_code >= 400:
                    raise LLMError(
                        f"{self.name} rejected the request ({response.status_code}): "
                        f"{response.text[:300]}"
                    )
                return response.json()
            except Exception as exc:  # noqa: BLE001 - retried below
                last_error = exc
                if isinstance(exc, LLMError) and "rejected" in str(exc):
                    raise
                if attempt == self.max_retries - 1:
                    break
                time.sleep(min(2.0**attempt, 8.0))
        raise LLMError(f"{self.name} generation failed: {last_error}")

    def complete(self, prompt: Prompt, *, max_tokens: int = 1000) -> LLMResponse:
        data = self._post_json(self._payload(prompt, max_tokens), self._headers())
        return self._parse(data)


class AnthropicLLM(_HttpLLM):
    name = "anthropic"
    endpoint = "https://api.anthropic.com/v1/messages"

    def __init__(self, api_key: str, model: str = "claude-sonnet-4-5", **kw) -> None:
        super().__init__(api_key, model, **kw)

    def _headers(self) -> dict:
        return {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }

    def _payload(self, prompt: Prompt, max_tokens: int) -> dict:
        return {
            "model": self.model,
            "max_tokens": max_tokens,
            "temperature": 0,
            "system": prompt.system,
            "messages": [{"role": "user", "content": prompt.user}],
        }

    def _parse(self, data: dict) -> LLMResponse:
        try:
            text = "".join(
                block.get("text", "")
                for block in data.get("content", [])
                if block.get("type") == "text"
            )
            return LLMResponse(
                text=text.strip(),
                model=data.get("model", self.model),
                provider=self.name,
                usage=data.get("usage", {}) or {},
                stop_reason=data.get("stop_reason", "") or "",
            )
        except (AttributeError, TypeError) as exc:
            raise LLMError(f"unexpected Anthropic response shape: {exc}") from exc


class OpenAILLM(_HttpLLM):
    """OpenAI, and anything that speaks its chat-completions API.

    ``base_url`` points this at OpenRouter, Groq, DeepSeek, Together, or a
    local Ollama or LM Studio server. The wire format is the same, so the
    cheapest or most private option is a configuration change rather than new
    code. A local server usually ignores the key, so any placeholder works.
    """

    name = "openai"
    endpoint = "https://api.openai.com/v1/chat/completions"

    def __init__(
        self, api_key: str, model: str = "gpt-4o-mini", base_url: str = "", **kw
    ) -> None:
        # A local server ignores the key, so one is optional there. A hosted
        # endpoint without a key must still fail loudly rather than send a
        # placeholder to a real provider.
        super().__init__(api_key or ("local" if base_url else ""), model, **kw)
        if base_url:
            self.endpoint = f"{base_url.rstrip('/')}/chat/completions"

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}

    def _payload(self, prompt: Prompt, max_tokens: int) -> dict:
        return {
            "model": self.model,
            "max_tokens": max_tokens,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": prompt.system},
                {"role": "user", "content": prompt.user},
            ],
        }

    def _parse(self, data: dict) -> LLMResponse:
        try:
            choice = data["choices"][0]
            return LLMResponse(
                text=(choice["message"]["content"] or "").strip(),
                model=data.get("model", self.model),
                provider=self.name,
                usage=data.get("usage", {}) or {},
                stop_reason=choice.get("finish_reason", "") or "",
            )
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"unexpected OpenAI response shape: {exc}") from exc


# --------------------------------------------------------------------------
# offline
# --------------------------------------------------------------------------


@dataclass
class ExtractiveLLM:
    """Key-free fallback that selects rather than writes.

    It reads the snippets back out of the prompt and, for each one, picks the
    sentence with the most word overlap with the question being asked, then
    attaches that snippet's citation. Output is grounded by construction, so
    the app, the audit and the canary all work on a fresh clone before anyone
    has signed up for anything.

    Two details matter for the output not being nonsense. Chunks can begin
    mid-sentence, so a leading fragment is skipped rather than quoted. And a
    chunk retrieved for several sections would otherwise contribute the same
    sentence to each, so sentences already used are not used again.

    It is a baseline, not a writer: real prose needs a real model.
    """

    name: str = "extractive"
    model: str = "extractive-v1"
    max_words: int = 45
    sentences_per_section: int = 3
    min_sentence_words: int = 5

    # -- parsing -----------------------------------------------------------

    def _snippets(self, user: str) -> list[tuple[str, str]]:
        return [(m.group("id"), m.group("body")) for m in _SNIPPET_RE.finditer(user)]

    @staticmethod
    def _question(text: str) -> str:
        asked = re.search(r"^Questions? (?:this section answers|):?\s*(.+)$", text, re.MULTILINE)
        if asked:
            return asked.group(1)
        direct = re.search(r"^Question:\s*(.+)$", text, re.MULTILINE)
        return direct.group(1) if direct else ""

    def _looks_complete(self, sentence: str) -> bool:
        """Reject the mid-sentence fragments a chunk boundary can leave behind.

        Both ends are checked. A chunk that starts mid-sentence yields a first
        piece beginning in lower case, and one that ends mid-sentence yields a
        last piece with no terminal punctuation; quoting either produces the
        truncated half-sentence that makes extractive output look broken.
        """
        if len(sentence.split()) < self.min_sentence_words:
            return False
        head = sentence.lstrip("\"'([")[:1]
        if not head or not (head.isupper() or head.isdigit()):
            return False
        return sentence.rstrip().rstrip("\"')]}").endswith((".", "!", "?"))

    # -- selection ---------------------------------------------------------

    def _best_sentence(self, body: str, wanted: set[str], used: set[str]) -> tuple[str, float] | None:
        candidates = [s for s in split_sentences(body) if self._looks_complete(s)]
        if not candidates:
            return None
        scored: list[tuple[float, int, str]] = []
        for position, sentence in enumerate(candidates):
            if sentence in used:
                continue
            terms = set(content_stems(sentence))
            overlap = len(terms & wanted) / len(wanted) if wanted else 0.0
            scored.append((overlap, -position, sentence))
        if not scored:
            return None
        overlap, _, sentence = max(scored)
        words = sentence.split()
        if len(words) > self.max_words:
            sentence = " ".join(words[: self.max_words]).rstrip(",;:") + "..."
        return sentence, overlap

    def _lines(self, body: str, question: str, used: set[str]) -> list[str]:
        wanted = set(content_stems(question))
        picked: list[tuple[float, str, str]] = []
        for chunk_id, snippet in self._snippets(body):
            best = self._best_sentence(snippet, wanted, used)
            if best is None:
                continue
            sentence, overlap = best
            used.add(sentence)
            picked.append((overlap, sentence, chunk_id))
        picked.sort(key=lambda item: -item[0])
        lines = []
        for _overlap, sentence, chunk_id in picked[: self.sentences_per_section]:
            tail = sentence.rstrip()
            if not tail.endswith((".", "!", "?", '"', "'")):
                tail += "."
            lines.append(f"{tail} [{chunk_id}]")
        return lines

    # -- generation --------------------------------------------------------

    def complete(self, prompt: Prompt, *, max_tokens: int = 1000) -> LLMResponse:
        user = prompt.user
        sections = list(_SECTION_RE.finditer(user))
        used: set[str] = set()

        if not sections:
            lines = self._lines(user, self._question(user), used)
            text = " ".join(lines) if lines else NOT_IN_SOURCES
            return LLMResponse(text=text, model=self.model, provider=self.name)

        out: list[str] = []
        bounds = [m.start() for m in sections] + [len(user)]
        for index, match in enumerate(sections):
            heading = match.group("heading").split("\nQuestions")[0].strip()
            body = user[bounds[index] : bounds[index + 1]]
            lines = self._lines(body, self._question(body), used)
            if not lines:
                continue
            out.append(f"## {heading}\n\n" + " ".join(lines))
        text = "\n\n".join(out) if out else NOT_IN_SOURCES
        return LLMResponse(text=text, model=self.model, provider=self.name)


@dataclass
class ScriptedLLM:
    """Test double: replays canned responses and records every prompt."""

    responses: Sequence[str] | Callable[[Prompt], str] = ()
    name: str = "scripted"
    model: str = "scripted"
    calls: list[Prompt] = field(default_factory=list)
    _cursor: int = 0

    def complete(self, prompt: Prompt, *, max_tokens: int = 1000) -> LLMResponse:
        self.calls.append(prompt)
        if callable(self.responses):
            text = self.responses(prompt)
        else:
            if self._cursor >= len(self.responses):
                raise LLMError(
                    f"ScriptedLLM exhausted after {len(self.responses)} responses"
                )
            text = self.responses[self._cursor]
            self._cursor += 1
        return LLMResponse(text=text, model=self.model, provider=self.name)


_ALIASES = {"echo": "extractive", "offline": "extractive", "none": "extractive"}


def get_llm(settings) -> LLMClient:
    """Build the client named by ``settings.llm_provider``."""
    provider = (settings.llm_provider or "extractive").lower()
    provider = _ALIASES.get(provider, provider)
    if provider == "extractive":
        return ExtractiveLLM()
    if provider == "anthropic":
        return AnthropicLLM(settings.anthropic_api_key, settings.llm_model or "claude-sonnet-4-5")
    if provider == "openai":
        return OpenAILLM(
            settings.openai_api_key,
            settings.llm_model or "gpt-4o-mini",
            base_url=settings.llm_base_url,
        )
    raise LLMError(
        f"unknown LLM_PROVIDER {provider!r}; expected anthropic, openai or extractive"
    )
