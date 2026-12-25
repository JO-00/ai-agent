from __future__ import annotations

import os
from pydantic import BaseModel, Field


class Settings(BaseModel):
    database_url: str = Field(
        default_factory=lambda: os.environ["DATABASE_URL"]
    )
    proxy_token: str = Field(
        default_factory=lambda: os.getenv("OUTBOUND_PROXY_TOKEN", "")
    )
    allowed_hosts: set[str] = Field(
        default_factory=lambda: {
            h.strip().lower()
            for h in os.getenv(
                "ALLOWED_EGRESS_HOSTS",
                "api.openai.com,generativelanguage.googleapis.com,api.anthropic.com",
            ).split(",")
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
            }.items()
            if v
        }
    )
    request_timeout_sec: float = Field(
        default_factory=lambda: float(os.getenv("EGRESS_TIMEOUT_SEC", "60"))
    )
    max_body_bytes: int = Field(
        default_factory=lambda: int(os.getenv("MAX_EGRESS_BODY_BYTES", str(4 * 1024 * 1024)))
    )
