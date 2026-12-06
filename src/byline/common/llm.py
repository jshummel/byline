"""Thin OpenAI-compatible client for the shared llama-server (SPEC §9.2, DECISIONS 2026-12-06).

All LLM calls in Byline go through here so thinking-mode kwargs, timeouts, and
JSON-validation/retry behavior are uniform. No model-specific code: the model
name comes from settings (.env), never hardcoded.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

import httpx
from openai import OpenAI

from byline.common.config import Settings

# llama-server Jinja template rejects enable_thinking=false while
# reasoning_effort=high (spike 2026-12-06): both must be sent together.
_THINKING_OFF_KWARGS = {"enable_thinking": False, "reasoning_effort": "off"}

DEFAULT_TIMEOUT_S = 300.0
DEFAULT_MAX_TOKENS = 4096


class LLMConfigError(RuntimeError):
    """Settings are missing/incomplete for an LLM call."""


class LLMResponseError(RuntimeError):
    """Model reply was unusable (bad JSON or empty text) after all retries."""

    def __init__(self, message: str, raw: str) -> None:
        super().__init__(message)
        self.raw = raw


@dataclass(frozen=True)
class ChatResult:
    """Plain-text completion plus usage accounting (Phase 5 generation manifests)."""

    text: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


def get_client(settings: Settings | None = None, http_client: httpx.Client | None = None) -> OpenAI:
    """Build an OpenAI client from settings. `http_client` is for tests (mock transport)."""
    s = settings or Settings()
    if not s.llama_model:
        raise LLMConfigError("LLAMA_MODEL is not set (see .env.example)")
    return OpenAI(
        base_url=s.llama_base_url,
        api_key="not-needed",  # local llama-server ignores auth
        timeout=DEFAULT_TIMEOUT_S,
        http_client=http_client,
    )


def strip_code_fences(text: str) -> str:
    """Remove a surrounding ```json ... ``` fence if present."""
    t = text.strip()
    if t.startswith("```"):
        t = re.sub(r"^```[a-zA-Z]*\s*", "", t)
        t = re.sub(r"\s*```$", "", t)
    return t.strip()


def _parse_json(text: str) -> Any:
    return json.loads(strip_code_fences(text))


def chat_json(
    client: OpenAI,
    model: str,
    messages: list[dict[str, str]],
    *,
    thinking: bool = False,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = 0.7,
    retries: int = 1,
) -> Any:
    """One chat completion that must return JSON; retries (default once) on bad JSON.

    Connection/HTTP errors from the client are NOT retried here — they surface
    so the caller (and user) sees server problems instead of a retry storm.
    """
    extra_body: dict[str, Any] = {}
    if not thinking:
        extra_body["chat_template_kwargs"] = dict(_THINKING_OFF_KWARGS)
    last_raw = ""
    for attempt in range(retries + 1):
        resp = client.chat.completions.create(
            model=model,
            messages=messages,  # type: ignore[arg-type]
            temperature=temperature,
            max_tokens=max_tokens,
            extra_body=extra_body or None,
        )
        raw = resp.choices[0].message.content or ""
        last_raw = raw
        try:
            return _parse_json(raw)
        except json.JSONDecodeError:
            if attempt < retries:
                continue
    raise LLMResponseError(
        f"model reply is not valid JSON (after {retries + 1} attempts)", last_raw
    )


def chat_text(
    client: OpenAI,
    model: str,
    messages: list[dict[str, str]],
    *,
    thinking: bool = False,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = 0.7,
    retries: int = 1,
) -> ChatResult:
    """One plain-text chat completion with usage capture (Phase 5 generation).

    Unlike `chat_json` there is nothing to parse, so the only retry trigger is
    an EMPTY reply — the shared server is a thinking model, and thinking can
    consume the whole token budget leaving `content == ""` (spike 2026-12-06).
    Connection/HTTP errors are NOT retried (same policy as `chat_json`): server
    problems should surface, not trigger a retry storm.
    """
    extra_body: dict[str, Any] = {}
    if not thinking:
        extra_body["chat_template_kwargs"] = dict(_THINKING_OFF_KWARGS)
    last_raw = ""
    for attempt in range(retries + 1):
        resp = client.chat.completions.create(
            model=model,
            messages=messages,  # type: ignore[arg-type]
            temperature=temperature,
            max_tokens=max_tokens,
            extra_body=extra_body or None,
        )
        raw = resp.choices[0].message.content or ""
        last_raw = raw
        if raw.strip():
            usage = resp.usage
            return ChatResult(
                text=raw,
                prompt_tokens=getattr(usage, "prompt_tokens", None),
                completion_tokens=getattr(usage, "completion_tokens", None),
                total_tokens=getattr(usage, "total_tokens", None),
            )
        if attempt < retries:
            continue
    raise LLMResponseError(
        f"model reply is empty (after {retries + 1} attempts — "
        "thinking ate the budget? raise max_tokens or check the server)",
        last_raw,
    )
