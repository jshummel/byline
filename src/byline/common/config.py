"""Runtime configuration (SPEC §9.2).

All model access goes through OpenAI-compatible HTTP endpoints served by
llama-server; model choice lives in env/.env, never in code.
"""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Chat model (llama-server, OpenAI-compatible)
    llama_base_url: str = "http://127.0.0.1:8080/v1"
    llama_model: str = ""

    # Embedding model (second llama-server instance)
    embed_base_url: str = "http://127.0.0.1:8081/v1"
    embed_model: str = ""
    embed_dim: int = 768

    # Raw corpus location — read-only (SPEC §8)
    corpus_dir: Path = Path("corpus/arts-and-culture-feature-pairs")

    @property
    def is_configured(self) -> bool:
        """True when both a chat and an embedding model are named."""
        return bool(self.llama_model and self.embed_model)
