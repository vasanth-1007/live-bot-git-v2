"""
Configuration management with validation and caching.
"""
import os
from dataclasses import dataclass, field
from functools import lru_cache
from typing import List


def _get_bool(name: str, default: bool) -> bool:
    v = os.getenv(name)
    if v is None:
        return default
    return v.strip().lower() in ("1", "true", "yes", "y", "on")


def _get_int(name: str, default: int) -> int:
    v = os.getenv(name)
    if v is None:
        return default
    try:
        return int(v)
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    """Immutable application settings loaded from environment variables."""
    
    # ─────────────────────────────────────────────────────────────────────────
    # Gemini Configuration
    # ─────────────────────────────────────────────────────────────────────────
    gemini_live_model: str = field(
        default_factory=lambda: os.getenv(
            "GEMINI_LIVE_MODEL", 
            "gemini-2.5-flash-native-audio-preview-12-2025"
        )
    )
    gemini_embed_model: str = field(
        default_factory=lambda: os.getenv(
            "GEMINI_EMBED_MODEL",
            "gemini-embedding-001"
        )
    )
    voice_name: str = field(
        default_factory=lambda: os.getenv("VOICE_NAME", "Kore")
    )

    # ─────────────────────────────────────────────────────────────────────────
    # Weaviate Schema
    # ─────────────────────────────────────────────────────────────────────────
    weaviate_collection: str = field(
        default_factory=lambda: os.getenv("WEAVIATE_COLLECTION", "Docs")
    )
    weaviate_text_property: str = field(
        default_factory=lambda: os.getenv("WEAVIATE_TEXT_PROPERTY", "text")
    )
    weaviate_extra_properties_csv: str = field(
        default_factory=lambda: os.getenv("WEAVIATE_EXTRA_PROPERTIES", "")
    )
    weaviate_tenant: str = field(
        default_factory=lambda: os.getenv("WEAVIATE_TENANT", "").strip()
    )
    weaviate_target_vector: str = field(
        default_factory=lambda: os.getenv("WEAVIATE_TARGET_VECTOR", "").strip()
    )

    # ─────────────────────────────────────────────────────────────────────────
    # Weaviate Connection
    # ─────────────────────────────────────────────────────────────────────────
    weaviate_url: str = field(
        default_factory=lambda: os.getenv("WEAVIATE_URL", "").strip()
    )
    weaviate_api_key: str = field(
        default_factory=lambda: os.getenv("WEAVIATE_API_KEY", "").strip()
    )
    http_host: str = field(
        default_factory=lambda: os.getenv("WEAVIATE_HTTP_HOST", "localhost")
    )
    http_port: int = field(
        default_factory=lambda: _get_int("WEAVIATE_HTTP_PORT", 8080)
    )
    http_secure: bool = field(
        default_factory=lambda: _get_bool("WEAVIATE_HTTP_SECURE", False)
    )
    grpc_host: str = field(
        default_factory=lambda: os.getenv("WEAVIATE_GRPC_HOST", "localhost")
    )
    grpc_port: int = field(
        default_factory=lambda: _get_int("WEAVIATE_GRPC_PORT", 50051)
    )
    grpc_secure: bool = field(
        default_factory=lambda: _get_bool("WEAVIATE_GRPC_SECURE", False)
    )

    # ─────────────────────────────────────────────────────────────────────────
    # RAG Settings
    # ─────────────────────────────────────────────────────────────────────────
    top_k: int = field(default_factory=lambda: _get_int("TOP_K", 5))
    max_context_chars: int = field(
        default_factory=lambda: _get_int("MAX_CONTEXT_CHARS", 8000)
    )

    # ─────────────────────────────────────────────────────────────────────────
    # Server Settings
    # ─────────────────────────────────────────────────────────────────────────
    app_host: str = field(
        default_factory=lambda: os.getenv("APP_HOST", "0.0.0.0")
    )
    app_port: int = field(
        default_factory=lambda: _get_int("APP_PORT", 8000)
    )
    debug: bool = field(
        default_factory=lambda: _get_bool("DEBUG", False)
    )

    @property
    def extra_properties(self) -> List[str]:
        return [
            p.strip() 
            for p in self.weaviate_extra_properties_csv.split(",") 
            if p.strip()
        ]

    @property
    def is_weaviate_cloud(self) -> bool:
        return bool(self.weaviate_url)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
