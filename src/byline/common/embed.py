"""Thin OpenAI-compatible client for the embedding llama-server (SPEC §9.2/§9.3).

Phase 4: the semantic channel's embeddings come from a SECOND llama-server
instance (EmbeddingGemma-2, `launch/embedding.sh`, port 8081) — never from
in-venv inference libraries. Model choice lives in .env (`EMBED_MODEL`),
never hardcoded. The server is user-managed: if it is down we raise a clear
error pointing at the launch script instead of retrying.
"""

from __future__ import annotations

import httpx
import openai
from openai import OpenAI

from byline.common.config import Settings

EMBED_BATCH_SIZE = 16
EMBED_TIMEOUT_S = 120.0

_SERVER_HINT = (
    "embedding server not reachable — start it with `bash launch/embedding.sh` (port 8081)"
)


class EmbedConfigError(RuntimeError):
    """Settings are missing/incomplete for an embedding call."""


class EmbedServerError(RuntimeError):
    """The embedding server is down, misconfigured, or returned an unusable reply."""


def get_embed_client(
    settings: Settings | None = None, http_client: httpx.Client | None = None
) -> OpenAI:
    """Build an OpenAI client for the embedding server. `http_client` is for tests."""
    s = settings or Settings()
    if not s.embed_model:
        raise EmbedConfigError("EMBED_MODEL is not set (see .env.example, Phase 4)")
    return OpenAI(
        base_url=s.embed_base_url,
        api_key="not-needed",  # local llama-server ignores auth
        timeout=EMBED_TIMEOUT_S,
        http_client=http_client,
    )


def embed_texts(
    client: OpenAI,
    model: str,
    texts: list[str],
    *,
    batch_size: int = EMBED_BATCH_SIZE,
) -> list[list[float]]:
    """Embed texts in batches; returns vectors in input order.

    Server errors surface as EmbedServerError (no retry storm); a reply whose
    vector count does not match the input count is also an EmbedServerError —
    silently mis-ordering vectors would corrupt the index.
    """
    if not texts:
        return []
    vectors: list[list[float]] = []
    try:
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            resp = client.embeddings.create(model=model, input=batch)
            ordered = sorted(resp.data, key=lambda item: item.index)
            if len(ordered) != len(batch) or [item.index for item in ordered] != list(
                range(len(batch))
            ):
                raise EmbedServerError(
                    f"embedding reply has {len(ordered)} vectors for {len(batch)} inputs"
                )
            vectors.extend([list(item.embedding) for item in ordered])
    except openai.APIConnectionError as e:
        raise EmbedServerError(_SERVER_HINT) from e
    except openai.APIStatusError as e:
        if e.status_code == 501:
            raise EmbedServerError(
                "embedding server does not support /v1/embeddings — "
                "it must be started with --embeddings (see launch/embedding.sh)"
            ) from e
        raise
    return vectors
