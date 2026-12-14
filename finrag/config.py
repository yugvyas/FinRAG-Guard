"""Settings, read from ``FINRAG_*`` environment variables or a ``.env`` file.

This is the only module that reads the environment. Everything else calls :func:`get_settings`.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

LLMProvider = Literal["offline", "anthropic", "openai", "ollama"]
EmbedderName = Literal["lsa", "bge"]
NLIBackend = Literal["lexical", "deberta"]


class Settings(BaseSettings):
    """All tunables in one place. Defaults run fully offline."""

    model_config = SettingsConfigDict(
        env_prefix="FINRAG_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Paths -------------------------------------------------------------------------------
    data_dir: Path = Path("data")
    raw_dir: Path = Path("data/raw")
    sample_dir: Path = Path("data/sample")
    index_dir: Path = Path("artifacts/index")
    reports_dir: Path = Path("eval/reports")

    # --- EDGAR download ----------------------------------------------------------------------
    # SEC requires "Name email@example.com". Read from SEC_USER_AGENT (as in the plan) or
    # FINRAG_SEC_USER_AGENT.
    sec_user_agent: str | None = Field(
        default=None,
        validation_alias=AliasChoices("SEC_USER_AGENT", "FINRAG_SEC_USER_AGENT"),
    )
    sec_max_requests_per_second: float = Field(default=10.0, gt=0, le=10.0)

    # --- LLM ---------------------------------------------------------------------------------
    llm_provider: LLMProvider = "offline"
    # Empty means the provider's default (see llm_model_name): claude-opus-5-5 for anthropic,
    # llama3.1:8b for ollama. The openai provider needs it set, since endpoints differ.
    llm_model: str | None = None
    # temperature / max_tokens apply to the openai and ollama providers. Current Claude models
    # reject sampling parameters, so the anthropic provider never sends temperature.
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    llm_max_tokens: int = Field(default=700, gt=0)
    llm_timeout_s: float = Field(default=60.0, gt=0)
    llm_max_retries: int = Field(default=4, ge=0)

    anthropic_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("FINRAG_ANTHROPIC_API_KEY", "ANTHROPIC_API_KEY"),
    )
    anthropic_base_url: str = "https://api.anthropic.com"
    anthropic_version: str = "2026-10-21"
    # Thinking is always on for current Claude models and its tokens count against max_tokens,
    # so this cap is larger than llm_max_tokens; the prompt keeps the answer itself short.
    anthropic_max_tokens: int = Field(default=16_000, gt=0)
    anthropic_effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"
    # On a safety refusal, let the API re-run the request on a fallback model it picks.
    anthropic_fallbacks: bool = True
    openai_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("FINRAG_OPENAI_API_KEY", "OPENAI_API_KEY"),
    )
    openai_base_url: str = "https://api.openai.com/v1"
    ollama_base_url: str = "http://localhost:11434"

    # --- Chunking ----------------------------------------------------------------------------
    chunk_chars: int = Field(default=900, gt=0)
    chunk_overlap_chars: int = Field(default=150, ge=0)
    # Tables get a larger budget than prose so statements stay whole more often. They are still
    # only ever split between rows, with the header rows repeated.
    table_chunk_chars: int = Field(default=1500, gt=0)
    # A paragraph this short, right above a table, becomes the table's caption (it carries units).
    caption_max_chars: int = Field(default=250, gt=0)
    min_section_chars: int = Field(default=200, ge=0)

    # --- Retrieval ---------------------------------------------------------------------------
    embedder: EmbedderName = "lsa"
    embed_model: str = "BAAI/bge-small-en-v1.5"
    lsa_dims: int = Field(default=256, gt=0)
    lsa_max_features: int = Field(default=40_000, gt=0)
    embed_batch_size: int = Field(default=64, gt=0)
    bm25_k1: float = Field(default=1.5, gt=0)
    bm25_b: float = Field(default=0.75, ge=0, le=1)
    top_k: int = Field(default=6, gt=0)
    candidate_k: int = Field(default=40, gt=0)
    rrf_k: int = Field(default=60, gt=0)
    year_boost_filing: float = Field(default=1.25, ge=1.0)
    year_boost_mention: float = Field(default=1.1, ge=1.0)
    rerank: bool = False
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rerank_candidates: int = Field(default=18, gt=0)

    # --- Hallucination checker ---------------------------------------------------------------
    nli_backend: NLIBackend = "lexical"
    nli_model: str = "cross-encoder/nli-deberta-v3-small"
    evidence_top_k: int = Field(default=3, gt=0)
    numeric_rel_tol: float = Field(default=0.02, ge=0.0)
    contradict_threshold: float = Field(default=0.6, ge=0.0, le=1.0)
    entail_threshold: float = Field(default=0.55, ge=0.0, le=1.0)
    use_llm_judge: bool = False  # Signal D, with the FINRAG_LLM_PROVIDER model
    # Ask the LLM to split compound sentences into atomic claims (not with the offline provider).
    claim_decomposition: bool = False
    risk_threshold: float = Field(default=0.5, ge=0.0, le=1.0)  # flag an answer at or above

    # --- Service ---
    api_url: str = "http://localhost:8000"  # where the Streamlit UI finds the API
    log_json: bool = True  # JSON log lines from the API (one object per line)

    @property
    def llm_model_name(self) -> str:
        """The model the configured provider will call ("extractive" for offline)."""
        if self.llm_model:
            return self.llm_model
        defaults = {
            "offline": "extractive",
            "anthropic": "claude-opus-5-5",
            "ollama": "llama3.1:8b",
        }
        if self.llm_provider not in defaults:
            raise ValueError(f"Set FINRAG_LLM_MODEL for FINRAG_LLM_PROVIDER={self.llm_provider}")
        return defaults[self.llm_provider]

    @property
    def is_offline(self) -> bool:
        """True when no component needs a network call or a model download."""
        return (
            self.llm_provider == "offline"
            and self.embedder == "lsa"
            and self.nli_backend == "lexical"
            and not self.rerank
            and not self.use_llm_judge
            and not self.claim_decomposition
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings. Call ``get_settings.cache_clear()`` in tests after changing env."""
    return Settings()
