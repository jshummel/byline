"""Tests for byline.common.embed — mocked HTTP (live test gated by BYLINE_LIVE)."""

import json
import os

import httpx
import pytest
from openai import OpenAI

from byline.common.config import Settings
from byline.common.embed import (
    EmbedConfigError,
    EmbedServerError,
    embed_texts,
    get_embed_client,
)

MODEL = "test-embed"


def _embeddings_reply(vectors_per_input: int, *, shuffle: bool = False) -> httpx.Response:
    n = 3  # texts in this fixture
    dim = 4
    data = [
        {"index": i, "object": "embedding", "embedding": [float(i + 1)] * dim} for i in range(n)
    ]
    if shuffle:  # server returned out-of-order — client must re-sort by index
        data = [data[2], data[0], data[1]]
    body = {"object": "list", "model": MODEL, "data": data, "usage": {"prompt_tokens": 3}}
    return httpx.Response(200, json=body)


def _mock_client(handler) -> OpenAI:
    return OpenAI(
        base_url="http://mock-embed/v1",
        api_key="x",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )


def _settings(**kw) -> Settings:
    return Settings(_env_file=None, embed_model=MODEL, **kw)


class TestConfig:
    def test_missing_model_raises(self):
        s = Settings(_env_file=None, embed_model="")
        with pytest.raises(EmbedConfigError, match="EMBED_MODEL"):
            get_embed_client(s)

    def test_client_uses_settings_url(self):
        s = _settings(embed_base_url="http://example:8081/v1")
        assert str(get_embed_client(s).base_url) == "http://example:8081/v1/"


class TestEmbedTexts:
    def test_empty_list_no_call(self):
        client = _mock_client(lambda req: pytest.fail("must not call server"))
        assert embed_texts(client, MODEL, []) == []

    def test_returns_vectors_in_input_order(self):
        client = _mock_client(lambda req: _embeddings_reply(3, shuffle=True))
        vectors = embed_texts(client, MODEL, ["a", "b", "c"])
        assert vectors[0][0] == 1.0 and vectors[2][0] == 3.0

    def test_batches_split_requests(self):
        seen: list[int] = []

        def handler(req: httpx.Request) -> httpx.Response:
            body = json.loads(req.content)
            seen.append(len(body["input"]))
            n = len(body["input"])
            data = [
                {"index": i, "object": "embedding", "embedding": [float(i)] * 4} for i in range(n)
            ]
            return httpx.Response(200, json={"object": "list", "model": MODEL, "data": data})

        client = _mock_client(handler)
        vectors = embed_texts(client, MODEL, ["t"] * 5, batch_size=2)
        assert seen == [2, 2, 1]
        assert len(vectors) == 5

    def test_count_mismatch_raises(self):
        # fixture always returns 3 vectors; ask for 2 → mismatch must raise, not corrupt order
        client = _mock_client(lambda req: _embeddings_reply(3))
        with pytest.raises(EmbedServerError, match="2 inputs"):
            embed_texts(client, MODEL, ["a", "b"])

    def test_connection_error_maps_to_server_hint(self):
        def handler(req: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("refused", request=req)

        client = _mock_client(handler)
        with pytest.raises(EmbedServerError, match="launch/embedding.sh"):
            embed_texts(client, MODEL, ["a"])

    def test_501_maps_to_embeddings_flag_hint(self):
        def handler(req: httpx.Request) -> httpx.Response:
            return httpx.Response(501, json={"error": {"message": "does not support embeddings"}})

        client = _mock_client(handler)
        with pytest.raises(EmbedServerError, match="--embeddings"):
            embed_texts(client, MODEL, ["a"])


@pytest.mark.skipif(
    os.environ.get("BYLINE_LIVE") != "1", reason="needs live embed server (BYLINE_LIVE=1)"
)
def test_live_embed():
    s = Settings()
    client = get_embed_client(s)
    vectors = embed_texts(client, s.embed_model, ["gold artifacts", "the Kimbell museum"])
    assert len(vectors) == 2 and len(vectors[0]) == s.embed_dim
