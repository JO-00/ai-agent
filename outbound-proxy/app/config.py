from __future__ import annotations

import os
from pydantic import BaseModel, Field, model_validator


def _parse_bool(raw: str | None, default: bool = False) -> bool:
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


class Settings(BaseModel):
    app_env: str = Field(default_factory=lambda: os.getenv("APP_ENV", "dev").strip().lower())
    allow_insecure_no_auth: bool = Field(
        default_factory=lambda: _parse_bool(os.getenv("ALLOW_INSECURE_NO_AUTH"), default=False)
    )
    database_url: str = Field(default_factory=lambda: os.environ["DATABASE_URL"])
    proxy_token: str = Field(
        default_factory=lambda: (os.getenv("OUTBOUND_PROXY_TOKEN") or "").strip()
    )
    allowed_hosts: set[str] = Field(
        default_factory=lambda: {
            h.strip().lower()
            for h in os.getenv(
                "ALLOWED_EGRESS_HOSTS",
                "api.openai.com,generativelanguage.googleapis.com,api.anthropic.com,ollama",
            ).split(",")
            if h.strip()
        }
    )
    allowed_http_hosts: set[str] = Field(
        default_factory=lambda: {
            h.strip().lower()
            for h in os.getenv("ALLOWED_HTTP_EGRESS_HOSTS", "ollama").split(",")
            if h.strip()
        }
    )
    provider_keys: dict[str, str] = Field(
        default_factory=lambda: {
            k: v
            for k, v in {
                "openai": os.getenv("OPENAI_API_KEY", ""),
                "gemini": os.getenv("GEMINI_API_KEY", ""),
                "anthropic": os.getenv("ANTHROPIC_API_KEY", ""),
                "ollama": os.getenv("OLLAMA_API_KEY", ""),
            }.items()
            if v
        }
    )
    request_timeout_sec: float = Field(
        default_factory=lambda: float(os.getenv("EGRESS_TIMEOUT_SEC", "60"))
    )
    ollama_timeout_sec: float = Field(
        default_factory=lambda: float(os.getenv("OLLAMA_TIMEOUT_SEC", "180"))
    )
    max_body_bytes: int = Field(
        default_factory=lambda: int(os.getenv("MAX_EGRESS_BODY_BYTES", str(4 * 1024 * 1024)))
    )

    @model_validator(mode="after")
    def _validate_auth_policy(self) -> "Settings":
        if not self.proxy_token and not (
            self.app_env in {"dev", "local", "test"} and self.allow_insecure_no_auth
        ):
            raise ValueError(
                "OUTBOUND_PROXY_TOKEN is required (set ALLOW_INSECURE_NO_AUTH=true only in dev/test)"
            )
        return self
