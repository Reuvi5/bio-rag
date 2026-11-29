"""Tests for the embedders, including the hosted ones without network access."""

from __future__ import annotations

import numpy as np
import pytest

from app.config import Settings
from app.embeddings import (
    EmbeddingError,
    HashEmbedder,
    OpenAIEmbedder,
    VoyageEmbedder,
    get_embedder,
    l2_normalize,
)


class TestL2Normalize:
    def test_rows_become_unit_length(self):
        out = l2_normalize(np.array([[3.0, 4.0], [1.0, 0.0]]))
        assert np.allclose(np.linalg.norm(out, axis=1), 1.0)

    def test_zero_row_is_left_alone_not_divided_by_zero(self):
        out = l2_normalize(np.array([[0.0, 0.0]]))
        assert np.all(out == 0.0)
        assert np.isfinite(out).all()

    def test_one_dimensional_input_is_promoted_to_a_row(self):
        assert l2_normalize(np.array([3.0, 4.0])).shape == (1, 2)

    def test_output_is_float32(self):
        assert l2_normalize(np.array([[1.0, 2.0]])).dtype == np.float32


class TestHashEmbedder:
    def test_vectors_are_unit_length(self, embedder):
        out = embedder.embed_documents(["the keeper of the light", "a chart of the shoals"])
        assert np.allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-5)

    def test_shape_matches_dim_and_count(self):
        out = HashEmbedder(dim=64).embed_documents(["a", "b", "c"])
        assert out.shape == (3, 64)

    def test_is_deterministic_across_instances(self):
        first = HashEmbedder(dim=128).embed_documents(["Kestrel Rock light"])
        second = HashEmbedder(dim=128).embed_documents(["Kestrel Rock light"])
        assert np.array_equal(first, second)

    def test_identical_text_scores_one(self, embedder):
        vector = embedder.embed_query("the wreck of the Juniper")
        assert vector @ vector == pytest.approx(1.0, abs=1e-5)

    def test_related_text_scores_above_unrelated_text(self, embedder):
        query = embedder.embed_query("lighthouse keeper reflector lamp")
        related = embedder.embed_documents(["the keeper trimmed the lamp reflector"])[0]
        unrelated = embedder.embed_documents(["photosynthesis in flowering plants"])[0]
        assert float(query @ related) > float(query @ unrelated)

    def test_unrelated_text_scores_near_zero(self, embedder):
        query = embedder.embed_query("quantum chromodynamics lattice gauge")
        other = embedder.embed_documents(["she kept a daily weather notebook"])[0]
        assert abs(float(query @ other)) < 0.2

    def test_empty_input_returns_empty_matrix(self, embedder):
        out = embedder.embed_documents([])
        assert out.shape == (0, embedder.dim)

    def test_empty_string_gives_a_zero_vector(self, embedder):
        assert np.all(embedder.embed_query("") == 0.0)

    def test_punctuation_only_gives_a_zero_vector(self, embedder):
        assert np.all(embedder.embed_query("!!! ...") == 0.0)

    def test_tiny_dim_is_rejected(self):
        with pytest.raises(ValueError):
            HashEmbedder(dim=4)

    def test_bigrams_make_word_order_matter(self):
        with_bigrams = HashEmbedder(dim=256, use_bigrams=True)
        a = with_bigrams.embed_query("keeper of the light")
        b = with_bigrams.embed_query("light of the keeper")
        assert float(a @ b) < 1.0 - 1e-6

    def test_without_bigrams_order_is_ignored(self):
        plain = HashEmbedder(dim=256, use_bigrams=False)
        a = plain.embed_query("keeper light")
        b = plain.embed_query("light keeper")
        assert float(a @ b) == pytest.approx(1.0, abs=1e-5)


class _FakeVoyage(VoyageEmbedder):
    """Voyage client with the transport replaced by a recorder."""

    def __init__(self, dim=4, **kw):
        super().__init__("test-key", "voyage-3", dim, **kw)
        self.requests: list[dict] = []

    def _post_json(self, payload, headers):
        self.requests.append(payload)
        return {
            "data": [
                {"index": i, "embedding": [float(i + 1)] * self.dim}
                for i in range(len(payload["input"]))
            ]
        }


class TestHostedEmbedders:
    def test_missing_key_is_rejected_with_a_fix_in_the_message(self):
        with pytest.raises(EmbeddingError, match="EMBED_PROVIDER=hash"):
            VoyageEmbedder("", "voyage-3", 1024)
        with pytest.raises(EmbeddingError, match="API key"):
            OpenAIEmbedder("", "text-embedding-3-small", 1536)

    def test_documents_and_queries_use_different_input_types(self):
        client = _FakeVoyage()
        client.embed_documents(["a"])
        client.embed_query("b")
        assert client.requests[0]["input_type"] == "document"
        assert client.requests[1]["input_type"] == "query"

    def test_results_are_normalised(self):
        out = _FakeVoyage().embed_documents(["a", "b"])
        assert np.allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-5)

    def test_requests_are_batched(self):
        client = _FakeVoyage()
        client.batch_size = 2
        client.embed_documents(["a", "b", "c", "d", "e"])
        assert [len(r["input"]) for r in client.requests] == [2, 2, 1]

    def test_wrong_dimension_is_caught_rather_than_stored(self):
        class Mismatched(_FakeVoyage):
            def _post_json(self, payload, headers):
                return {"data": [{"index": 0, "embedding": [1.0, 2.0]}]}

        with pytest.raises(EmbeddingError, match="expected"):
            Mismatched(dim=8).embed_documents(["a"])

    def test_wrong_count_is_caught(self):
        class ShortCount(_FakeVoyage):
            def _post_json(self, payload, headers):
                return {"data": [{"index": 0, "embedding": [1.0] * self.dim}]}

        with pytest.raises(EmbeddingError, match="returned 1 vectors for 2"):
            ShortCount(dim=4).embed_documents(["a", "b"])

    def test_unexpected_payload_shape_is_reported(self):
        class Broken(_FakeVoyage):
            def _post_json(self, payload, headers):
                return {"nope": True}

        with pytest.raises(EmbeddingError, match="unexpected Voyage response"):
            Broken().embed_documents(["a"])

    def test_results_are_reordered_by_index(self):
        class Shuffled(_FakeVoyage):
            def _post_json(self, payload, headers):
                return {
                    "data": [
                        {"index": 1, "embedding": [0.0, 1.0]},
                        {"index": 0, "embedding": [1.0, 0.0]},
                    ]
                }

        out = Shuffled(dim=2).embed_documents(["first", "second"])
        assert out[0][0] == pytest.approx(1.0)
        assert out[1][1] == pytest.approx(1.0)

    def test_openai_sends_no_input_type(self):
        class FakeOpenAI(OpenAIEmbedder):
            def __init__(self):
                super().__init__("key", "text-embedding-3-small", 3)
                self.payloads = []

            def _post_json(self, payload, headers):
                self.payloads.append(payload)
                return {"data": [{"index": 0, "embedding": [1.0, 1.0, 1.0]}]}

        client = FakeOpenAI()
        client.embed_query("x")
        assert "input_type" not in client.payloads[0]


class TestFactory:
    def test_hash_is_the_default_and_needs_no_key(self):
        assert get_embedder(Settings()).name == "hash"

    def test_respects_requested_dimension(self):
        assert get_embedder(Settings(embed_dim=64)).dim == 64

    def test_unknown_provider_is_rejected(self):
        with pytest.raises(EmbeddingError, match="unknown EMBED_PROVIDER"):
            get_embedder(Settings(embed_provider="telepathy"))

    def test_hosted_provider_without_key_fails_loudly(self):
        with pytest.raises(EmbeddingError):
            get_embedder(Settings(embed_provider="voyage"))

    def test_hosted_provider_with_key_is_built(self):
        client = get_embedder(Settings(embed_provider="openai", openai_api_key="k"))
        assert client.name == "openai"
        assert client.model == "text-embedding-3-small"

    def test_explicit_model_overrides_the_default(self):
        client = get_embedder(
            Settings(embed_provider="voyage", voyage_api_key="k", embed_model="voyage-3-large")
        )
        assert client.model == "voyage-3-large"


class TestOpenAICompatibleEmbedders:
    def test_a_base_url_redirects_the_endpoint(self):
        client = OpenAIEmbedder("key", "nomic-embed-text", 768,
                                base_url="http://localhost:11434/v1")
        assert client.endpoint == "http://localhost:11434/v1/embeddings"

    def test_no_base_url_keeps_openai(self):
        assert OpenAIEmbedder("key").endpoint.startswith("https://api.openai.com")

    def test_a_hosted_endpoint_still_demands_a_key(self):
        with pytest.raises(Exception, match="API key"):
            OpenAIEmbedder("")

    def test_a_local_server_needs_no_real_key(self):
        client = OpenAIEmbedder("", "nomic-embed-text", 768,
                                base_url="http://localhost:11434/v1")
        assert client.api_key == "local"

    def test_the_factory_passes_the_base_url_and_dimension(self):
        client = get_embedder(
            Settings(embed_provider="openai", embed_dim=768,
                     embed_base_url="http://localhost:11434/v1",
                     embed_model="nomic-embed-text")
        )
        assert client.endpoint == "http://localhost:11434/v1/embeddings"
        assert client.dim == 768
        assert client.model == "nomic-embed-text"
