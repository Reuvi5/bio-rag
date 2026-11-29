"""Tests for the generation clients."""

from __future__ import annotations

import pytest

from app.config import Settings
from app.llm import (
    AnthropicLLM,
    ExtractiveLLM,
    LLMError,
    OpenAILLM,
    ScriptedLLM,
    get_llm,
)
from app.prompts import NOT_IN_SOURCES, Prompt, build_answer_prompt, build_story_prompt
from app.retrieval import Retrieved


def item(chunk_id, text, score=0.5):
    return Retrieved(
        chunk_id=chunk_id, doc_id="doc", ordinal=0, text=text,
        dense_score=score, fused_score=score,
    )


class TestScriptedLLM:
    def test_replays_responses_in_order(self):
        client = ScriptedLLM(responses=["first", "second"])
        prompt = Prompt(system="s", user="u")
        assert client.complete(prompt).text == "first"
        assert client.complete(prompt).text == "second"

    def test_records_every_prompt(self):
        client = ScriptedLLM(responses=["a"])
        prompt = Prompt(system="s", user="u", allowed_chunk_ids=("x::0001",))
        client.complete(prompt)
        assert client.calls == [prompt]

    def test_running_out_of_responses_is_an_error(self):
        client = ScriptedLLM(responses=["only one"])
        client.complete(Prompt(system="s", user="u"))
        with pytest.raises(LLMError, match="exhausted"):
            client.complete(Prompt(system="s", user="u"))

    def test_callable_responses_see_the_prompt(self):
        client = ScriptedLLM(responses=lambda p: f"cited [{p.allowed_chunk_ids[0]}]")
        out = client.complete(Prompt(system="s", user="u", allowed_chunk_ids=("a::0001",)))
        assert out.text == "cited [a::0001]"


class TestExtractiveLLM:
    def test_answers_with_a_citation_for_every_sentence(self):
        prompt = build_answer_prompt(
            "Edda Marlowe", "Where was she born?",
            [item("bio::0001", "Marlowe was born in Brackwater in 1838. She stayed there.")],
        )
        text = ExtractiveLLM().complete(prompt).text
        assert "[bio::0001]" in text
        assert text.count("[") == 1

    def test_refuses_when_the_prompt_carries_no_snippets(self):
        prompt = Prompt(system="s", user="Person: X\nQuestion: q\n\nSnippets (0):\n\n")
        assert ExtractiveLLM().complete(prompt).text == NOT_IN_SOURCES

    def test_caps_long_sentences(self):
        long_text = "Marlowe " + " ".join(["word"] * 200) + "."
        prompt = build_answer_prompt("X Y", "q", [item("a::0001", long_text)])
        client = ExtractiveLLM(max_words=10)
        text = client.complete(prompt).text
        assert "[a::0001]" in text
        assert len(text.split()) <= 13

    def test_limits_how_many_snippets_it_uses(self):
        chunks = [
            item(f"a::{i:04d}", f"Sentence number {i} has enough words to count as one.")
            for i in range(6)
        ]
        prompt = build_answer_prompt("X Y", "q", chunks)
        text = ExtractiveLLM(sentences_per_section=2).complete(prompt).text
        assert text.count("[a::") == 2

    def test_writes_one_markdown_section_per_story_section(self):
        prompt = build_story_prompt(
            "X Y",
            [
                ("Origins", [item("a::0001", "Born in Brackwater in 1838.")]),
                ("Character", [item("b::0002", "She kept a weather notebook daily.")]),
            ],
        )
        text = ExtractiveLLM().complete(prompt).text
        assert "## Origins" in text
        assert "## Character" in text
        assert "[a::0001]" in text and "[b::0002]" in text

    def test_output_passes_its_own_audit(self):
        """The offline path must be grounded, not merely plausible."""
        from app.grounding import audit_text

        chunks = [
            item("a::0001", "Born in Brackwater in 1838 to a boat building family."),
            item("b::0002", "She became principal keeper of the Kestrel Rock light."),
        ]
        prompt = build_story_prompt("X Y", [("Origins", chunks)])
        text = ExtractiveLLM().complete(prompt).text
        report = audit_text(
            text,
            allowed_chunk_ids=prompt.allowed_chunk_ids,
            chunk_texts={c.chunk_id: c.text for c in chunks},
        )
        assert report.clean, report.to_markdown()

    def test_skips_a_section_whose_snippets_have_no_sentences(self):
        prompt = build_story_prompt("X Y", [("Origins", [item("a::0001", "   ")])])
        assert ExtractiveLLM().complete(prompt).text == NOT_IN_SOURCES

    def test_skips_a_mid_sentence_fragment_left_by_a_chunk_boundary(self):
        body = "mender born in Brackwater itself. She kept the family accounts carefully."
        prompt = build_answer_prompt("X Y", "What did her mother do?", [item("a::0001", body)])
        text = ExtractiveLLM().complete(prompt).text
        assert not text.startswith("mender")
        assert "She kept the family accounts" in text

    def test_picks_the_sentence_that_answers_the_question(self):
        body = (
            "Marlowe rebuilt the lamp reflector in 1867. "
            "She married Samuel Hale, a cooper, in 1861. "
            "The Light Board adopted her design at four other stations."
        )
        prompt = build_answer_prompt("X Y", "Who did X Y marry?", [item("a::0001", body)])
        assert "Samuel Hale" in ExtractiveLLM().complete(prompt).text

    def test_does_not_repeat_one_sentence_across_sections(self):
        shared = item("a::0001", "Marlowe was born in Brackwater in 1838 to a boat family.")
        prompt = build_story_prompt(
            "X Y", [("Origins", [shared]), ("Childhood", [shared])]
        )
        text = ExtractiveLLM().complete(prompt).text
        assert text.count("born in Brackwater") == 1


class _FakeAnthropic(AnthropicLLM):
    def __init__(self, payload=None, model="claude-sonnet-4-5"):
        super().__init__("test-key", model)
        self.payload = payload or {
            "content": [{"type": "text", "text": "A sourced sentence. [a::0001]"}],
            "model": model,
            "usage": {"input_tokens": 10, "output_tokens": 5},
            "stop_reason": "end_turn",
        }
        self.sent: list[dict] = []
        self.headers: list[dict] = []

    def _post_json(self, payload, headers):
        self.sent.append(payload)
        self.headers.append(headers)
        return self.payload


class TestAnthropicClient:
    def test_missing_key_is_rejected_with_a_fix(self):
        with pytest.raises(LLMError, match="LLM_PROVIDER=extractive"):
            AnthropicLLM("")

    def test_sends_system_separately_from_the_user_turn(self):
        client = _FakeAnthropic()
        client.complete(Prompt(system="SYS", user="USER"), max_tokens=321)
        sent = client.sent[0]
        assert sent["system"] == "SYS"
        assert sent["messages"] == [{"role": "user", "content": "USER"}]
        assert sent["max_tokens"] == 321

    def test_uses_temperature_zero_for_reproducibility(self):
        client = _FakeAnthropic()
        client.complete(Prompt(system="s", user="u"))
        assert client.sent[0]["temperature"] == 0

    def test_sends_the_api_version_header(self):
        client = _FakeAnthropic()
        client.complete(Prompt(system="s", user="u"))
        assert client.headers[0]["anthropic-version"] == "2023-06-01"
        assert client.headers[0]["x-api-key"] == "test-key"

    def test_parses_text_usage_and_stop_reason(self):
        out = _FakeAnthropic().complete(Prompt(system="s", user="u"))
        assert out.text == "A sourced sentence. [a::0001]"
        assert out.usage["output_tokens"] == 5
        assert out.stop_reason == "end_turn"
        assert out.provider == "anthropic"

    def test_concatenates_several_text_blocks(self):
        client = _FakeAnthropic(payload={
            "content": [
                {"type": "text", "text": "One. "},
                {"type": "thinking", "thinking": "ignored"},
                {"type": "text", "text": "Two."},
            ]
        })
        assert client.complete(Prompt(system="s", user="u")).text == "One. Two."

    def test_log_form_includes_the_text_and_usage(self):
        logged = _FakeAnthropic().complete(Prompt(system="s", user="u")).to_log()
        assert logged["provider"] == "anthropic"
        assert "text" in logged and "usage" in logged


class TestOpenAIClient:
    class _Fake(OpenAILLM):
        def __init__(self):
            super().__init__("key", "gpt-4o-mini")
            self.sent = []

        def _post_json(self, payload, headers):
            self.sent.append(payload)
            return {
                "choices": [{"message": {"content": "Text. [a::0001]"}, "finish_reason": "stop"}],
                "model": "gpt-4o-mini",
                "usage": {"total_tokens": 20},
            }

    def test_sends_system_and_user_as_messages(self):
        client = self._Fake()
        client.complete(Prompt(system="SYS", user="USER"))
        assert client.sent[0]["messages"][0] == {"role": "system", "content": "SYS"}
        assert client.sent[0]["messages"][1] == {"role": "user", "content": "USER"}

    def test_parses_the_first_choice(self):
        out = self._Fake().complete(Prompt(system="s", user="u"))
        assert out.text == "Text. [a::0001]"
        assert out.stop_reason == "stop"

    def test_unexpected_shape_is_reported(self):
        class Broken(OpenAILLM):
            def __init__(self):
                super().__init__("key", "m")

            def _post_json(self, payload, headers):
                return {"choices": []}

        with pytest.raises(LLMError, match="unexpected OpenAI response"):
            Broken().complete(Prompt(system="s", user="u"))


class TestFactory:
    def test_extractive_is_the_keyless_default(self):
        assert get_llm(Settings()).name == "extractive"

    @pytest.mark.parametrize("alias", ["echo", "offline", "none", "EXTRACTIVE"])
    def test_aliases_resolve_to_extractive(self, alias):
        assert get_llm(Settings(llm_provider=alias)).name == "extractive"

    def test_anthropic_requires_a_key(self):
        with pytest.raises(LLMError):
            get_llm(Settings(llm_provider="anthropic"))

    def test_anthropic_with_a_key_uses_the_default_model(self):
        client = get_llm(Settings(llm_provider="anthropic", anthropic_api_key="k"))
        assert client.name == "anthropic"
        assert client.model == "claude-sonnet-4-5"

    def test_explicit_model_wins(self):
        client = get_llm(
            Settings(llm_provider="anthropic", anthropic_api_key="k", llm_model="claude-opus-4-5")
        )
        assert client.model == "claude-opus-4-5"

    def test_unknown_provider_is_rejected(self):
        with pytest.raises(LLMError, match="unknown LLM_PROVIDER"):
            get_llm(Settings(llm_provider="crystal-ball"))


class TestOpenAICompatibleProviders:
    """Any endpoint speaking the OpenAI chat API: cheap, local, or private."""

    def test_a_base_url_redirects_the_endpoint(self):
        client = OpenAILLM("key", "deepseek-chat", base_url="https://api.deepseek.com/v1")
        assert client.endpoint == "https://api.deepseek.com/v1/chat/completions"

    def test_a_trailing_slash_is_tolerated(self):
        client = OpenAILLM("key", "m", base_url="https://openrouter.ai/api/v1/")
        assert client.endpoint == "https://openrouter.ai/api/v1/chat/completions"

    def test_no_base_url_keeps_openai(self):
        assert OpenAILLM("key", "gpt-4o-mini").endpoint.startswith("https://api.openai.com")

    def test_a_hosted_endpoint_still_demands_a_key(self):
        with pytest.raises(Exception, match="API key"):
            OpenAILLM("")

    def test_a_local_server_needs_no_real_key(self):
        client = OpenAILLM("", "llama3", base_url="http://localhost:11434/v1")
        assert client.endpoint == "http://localhost:11434/v1/chat/completions"
        assert client.api_key == "local"

    def test_the_factory_passes_the_base_url_through(self):
        client = get_llm(
            Settings(
                llm_provider="openai",
                openai_api_key="k",
                llm_model="llama-3.3-70b",
                llm_base_url="https://api.groq.com/openai/v1",
            )
        )
        assert client.endpoint == "https://api.groq.com/openai/v1/chat/completions"
        assert client.model == "llama-3.3-70b"

    def test_a_redirected_client_still_speaks_the_same_wire_format(self):
        class Fake(OpenAILLM):
            def __init__(self):
                super().__init__("k", "llama3", base_url="http://localhost:1234/v1")
                self.sent = []

            def _post_json(self, payload, headers):
                self.sent.append((payload, headers))
                return {
                    "choices": [{"message": {"content": "Text. [a::0001]"},
                                 "finish_reason": "stop"}],
                    "model": "llama3",
                }

        client = Fake()
        out = client.complete(Prompt(system="SYS", user="USER"), max_tokens=64)
        assert out.text == "Text. [a::0001]"
        payload, headers = client.sent[0]
        assert payload["messages"][0]["role"] == "system"
        assert headers["Authorization"] == "Bearer k"
