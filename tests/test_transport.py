"""Tests for the HTTP retry behaviour shared by the hosted providers.

``httpx.post`` is monkeypatched, so no socket is opened. What is under test is
the policy: retry what might recover, fail fast on what will not, and always
end with an error message that says which provider failed.
"""

from __future__ import annotations

import pytest

from app.embeddings import EmbeddingError, VoyageEmbedder
from app.llm import AnthropicLLM, LLMError
from app.prompts import Prompt


class FakeResponse:
    def __init__(self, status_code: int, payload=None, text: str = ""):
        self.status_code = status_code
        self._payload = payload if payload is not None else {}
        self.text = text or "response body"

    def json(self):
        return self._payload


@pytest.fixture(autouse=True)
def no_sleeping(monkeypatch):
    """Retries back off; tests should not actually wait."""
    monkeypatch.setattr("time.sleep", lambda _seconds: None)


def install(monkeypatch, responses):
    """Patch httpx.post to return/raise the given sequence, recording calls."""
    calls: list[dict] = []
    queue = list(responses)

    def fake_post(url, json=None, headers=None, timeout=None):
        calls.append({"url": url, "json": json, "headers": headers})
        item = queue.pop(0) if queue else FakeResponse(200, {})
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr("httpx.post", fake_post)
    return calls


EMBED_OK = FakeResponse(200, {"data": [{"index": 0, "embedding": [1.0, 0.0, 0.0, 0.0]}]})
LLM_OK = FakeResponse(200, {"content": [{"type": "text", "text": "Hello. [a::0001]"}]})


class TestEmbeddingTransport:
    def test_a_successful_call_is_made_once(self, monkeypatch):
        calls = install(monkeypatch, [EMBED_OK])
        VoyageEmbedder("key", "voyage-3", 4).embed_query("x")
        assert len(calls) == 1
        assert calls[0]["url"].endswith("/embeddings")
        assert calls[0]["headers"]["Authorization"] == "Bearer key"

    def test_a_client_error_fails_immediately_without_retrying(self, monkeypatch):
        calls = install(monkeypatch, [FakeResponse(401, text="bad key")])
        with pytest.raises(EmbeddingError, match="rejected"):
            VoyageEmbedder("key", "voyage-3", 4).embed_query("x")
        assert len(calls) == 1

    def test_rate_limiting_is_retried(self, monkeypatch):
        calls = install(monkeypatch, [FakeResponse(429), FakeResponse(429), EMBED_OK])
        out = VoyageEmbedder("key", "voyage-3", 4).embed_query("x")
        assert len(calls) == 3
        assert out.shape == (4,)

    def test_a_server_error_is_retried(self, monkeypatch):
        calls = install(monkeypatch, [FakeResponse(503), EMBED_OK])
        VoyageEmbedder("key", "voyage-3", 4).embed_query("x")
        assert len(calls) == 2

    def test_a_connection_failure_is_retried_then_reported(self, monkeypatch):
        calls = install(monkeypatch, [ConnectionError("reset")] * 8)
        with pytest.raises(EmbeddingError, match="voyage embeddings failed"):
            VoyageEmbedder("key", "voyage-3", 4).embed_query("x")
        assert len(calls) == VoyageEmbedder.max_retries

    def test_persistent_rate_limiting_eventually_raises(self, monkeypatch):
        install(monkeypatch, [FakeResponse(429)] * 8)
        with pytest.raises(EmbeddingError, match="failed"):
            VoyageEmbedder("key", "voyage-3", 4).embed_query("x")


class TestLLMTransport:
    def test_a_successful_call_is_made_once(self, monkeypatch):
        calls = install(monkeypatch, [LLM_OK])
        out = AnthropicLLM("key", "claude-sonnet-4-5").complete(
            Prompt(system="s", user="u"), max_tokens=50
        )
        assert out.text == "Hello. [a::0001]"
        assert len(calls) == 1
        assert calls[0]["json"]["max_tokens"] == 50

    def test_a_client_error_fails_immediately(self, monkeypatch):
        calls = install(monkeypatch, [FakeResponse(400, text="too long")])
        with pytest.raises(LLMError, match="rejected"):
            AnthropicLLM("key").complete(Prompt(system="s", user="u"))
        assert len(calls) == 1

    def test_an_overloaded_api_is_retried(self, monkeypatch):
        calls = install(monkeypatch, [FakeResponse(529), FakeResponse(500), LLM_OK])
        AnthropicLLM("key").complete(Prompt(system="s", user="u"))
        assert len(calls) == 3

    def test_a_timeout_is_retried_then_reported(self, monkeypatch):
        install(monkeypatch, [TimeoutError("slow")] * 8)
        with pytest.raises(LLMError, match="anthropic generation failed"):
            AnthropicLLM("key").complete(Prompt(system="s", user="u"))
