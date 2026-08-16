"""
Centralized configuration.

Nothing in this codebase should read os.environ directly, and nothing
should hard-code API keys, paths, ports, model names, upload limits or
geometry tolerances. Import `get_settings()` everywhere instead.

Values are loaded from a `.env` file (see .env.example for the full list
of supported keys) with environment variables taking precedence over the
file, and the defaults below taking precedence only when neither is set.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- App ---
    app_name: str = "buildcheck-india"
    environment: str = Field(default="development")
    api_port: int = Field(default=8000)
    api_host: str = Field(default="0.0.0.0")

    # --- Paths (all relative to repo root unless absolute) ---
    data_dir: Path = Field(default=Path("data"))
    regulations_dir: Path = Field(default=Path("data/regulations"))
    runtime_rules_dir: Path = Field(default=Path("data/runtime_rules"))
    test_plans_dir: Path = Field(default=Path("data/test_plans"))
    vector_store_dir: Path = Field(default=Path("data/vector_store"))
    upload_dir: Path = Field(default=Path("data/uploads"))

    # --- Database ---
    database_url: str = Field(default="sqlite:///./buildcheck.db")

    # --- LLM / RAG (Groq + embeddings) ---
    groq_api_key: str = Field(default="")
    groq_model_name: str = Field(default="llama3-70b-8192")
    embedding_model_name: str = Field(default="all-MiniLM-L6-v2")
    rag_top_k: int = Field(default=8)

    # --- Upload limits ---
    max_upload_size_mb: int = Field(default=25)
    allowed_upload_extensions: tuple[str, ...] = (".pdf",)

    # --- Geometry ---
    geometry_tolerance_m: float = Field(
        default=0.05, description="Snap/merge tolerance for geometric reasoning, in metres"
    )
    default_points_per_metre: float = Field(
        default=72.0, description="Fallback page->metric scale when no scale bar is detected"
    )

    # --- Logging ---
    log_level: str = Field(default="INFO")
    log_json: bool = Field(default=False)

    def resolve(self, path: Path) -> Path:
        """Resolve a configured path relative to this file's repo root."""
        if path.is_absolute():
            return path
        repo_root = Path(__file__).resolve().parent.parent
        return repo_root / path


@lru_cache
def get_settings() -> Settings:
    """Cached settings singleton. Tests can bypass the cache via Settings(...) directly."""
    return Settings()
