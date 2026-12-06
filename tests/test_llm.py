"""Tests for byline.common.llm — mocked HTTP, no server needed (live test gated by BYLINE_LIVE)."""

import json
import os

import httpx
import pytest
from openai import OpenAI

from byline.common.config import Settings
from byline.common.llm import (
    LLMConfigError,
    LLMResponseError,
    chat_json,
    get_client,
    strip_code_fences,
)

MODEL = "test-model"


def _completion(content: str) -> httpx.Response:
    body = {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 0,
        "model": MODEL,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }
    return httpx.Response(200, json=body)


def _mock_client(handler) -> OpenAI:
    return OpenAI(
        base_url="http://mock/v1",
        api_key="x",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )


def _settings(**kw) -> Settings:
    return Settings(_env_file=None, llama_model=MODEL, **kw)


class TestConfig:
    def test_missing_model_raises(self):
        s = Settings(_env_file=None, llama_model="")
        with pytest.raises(LLMConfigError, match="LLAMA_MODEL"):
            get_client(s)

    def test_client_uses_settings_url(self):
        s = _settings(llama_base_url="http://example:9/v1")
        assert str(get_client(s).base_url) == "http://example:9/v1/"  # client adds trailing slash


class TestStripFences:
    def test_plain(self):
        assert strip_code_fences('{"a": 1}') == '{"a": 1}'

    def test_json_fence(self):
        assert strip_code_fences('```json\n{"a": 1}\n```') == '{"a": 1}'

    def test_bare_fence(self):
        assert strip_code_fences('```\n{"a": 1}\n```') == '{"a": 1}'


class TestChatJson:
    def test_parses_plain_json(self):
        client = _mock_client(lambda req: _completion('{"ok": true}'))
        assert chat_json(client, MODEL, [{"role": "user", "content": "hi"}]) == {"ok": True}

    def test_parses_fenced_json(self):
        client = _mock_client(lambda req: _completion('```json\n{"ok": 1}\n```'))
        assert chat_json(client, MODEL, [{"role": "user", "content": "hi"}]) == {"ok": 1}

    def test_retries_then_raises_with_raw(self):
        replies = iter(["not json", "also not json"])
        client = _mock_client(lambda req: _completion(next(replies)))
        with pytest.raises(LLMResponseError) as exc_info:
            chat_json(client, MODEL, [{"role": "user", "content": "hi"}], retries=1)
        assert exc_info.value.raw == "also not json"

    def test_retry_succeeds_on_second_attempt(self):
        replies = iter(["bad", '{"ok": 2}'])
        client = _mock_client(lambda req: _completion(next(replies)))
        assert chat_json(client, MODEL, [{"role": "user", "content": "hi"}]) == {"ok": 2}

    def test_thinking_off_kwargs_sent_by_default(self):
        seen = {}

        def handler(req: httpx.Request) -> httpx.Response:
            seen["body"] = json.loads(req.content)
            return _completion("{}")

        client = _mock_client(handler)
        chat_json(client, MODEL, [{"role": "user", "content": "hi"}])
        assert seen["body"]["chat_template_kwargs"] == {
            "enable_thinking": False,
            "reasoning_effort": "off",
        }

    def test_thinking_on_sends_no_template_kwargs(self):
        seen = {}

        def handler(req: httpx.Request) -> httpx.Response:
            seen["body"] = json.loads(req.content)
            return _completion("{}")

        client = _mock_client(handler)
        chat_json(client, MODEL, [{"role": "user", "content": "hi"}], thinking=True)
        assert "chat_template_kwargs" not in seen["body"]


@pytest.mark.skipif(
    os.environ.get("BYLINE_LIVE") != "1", reason="needs live llama-server (BYLINE_LIVE=1)"
)
def test_live_ping():
    client = get_client()
    result = chat_json(
        client,
        Settings().llama_model,
        [{"role": "user", "content": 'Reply with exactly {"pong": true}'}],
        max_tokens=512,
    )
    assert result == {"pong": True}
