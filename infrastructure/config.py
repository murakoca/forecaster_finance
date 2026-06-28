"""
Merkezi yapılandırma - tamamen ortam değişkenleri (.env) üzerinden yönetilir.

Endüstriyel kural: kod içinde sabit (hardcoded) host/port/anahtar olmaz.
"""
from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- Uygulama ---
    app_name: str = "Inference Budget Evaluator"
    version: str = "1.0.0"
    environment: Literal["development", "staging", "production"] = "development"
    debug: bool = False
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_format: Literal["json", "console"] = "console"

    # --- API ---
    api_prefix: str = "/api/v1"
    cors_allow_origins: str = "*"  # virgülle ayrılmış liste, "*" tüm origin'lere izin verir
    api_key: str | None = Field(
        default=None,
        description="Ayarlanırsa, X-API-Key header'ı ile korunan endpoint'ler için zorunlu olur.",
    )
    rate_limit_per_minute: int = 60

    # --- Ollama ---
    ollama_base_url: str = "http://localhost:11434"
    ollama_default_model: str = "llama3.1"
    ollama_judge_model: str = "llama3.1"
    ollama_request_timeout_seconds: float = 120.0
    ollama_max_concurrent_requests: int = 4
    ollama_enable_judge: bool = True

    # --- Veritabanı ---
    # Varsayılan: SQLite dosyası. Postgres'e geçmek için tek satır değişir:
    # postgresql+asyncpg://user:pass@host:5432/dbname
    database_url: str = "sqlite+aiosqlite:///./ibe.db"
    database_echo: bool = False

    # --- Metrikler ---
    enable_prometheus: bool = True

    @field_validator("cors_allow_origins")
    @classmethod
    def _normalize_cors(cls, v: str) -> str:
        return v.strip()

    @property
    def cors_origin_list(self) -> list[str]:
        if self.cors_allow_origins == "*":
            return ["*"]
        return [o.strip() for o in self.cors_allow_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    """Settings tek bir kez okunur ve cache'lenir (process ömrü boyunca sabit)."""
    return Settings()


settings = get_settings()
