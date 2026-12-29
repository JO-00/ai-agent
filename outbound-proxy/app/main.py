from __future__ import annotations

from contextlib import asynccontextmanager
import hmac
import ipaddress
import json
import time
from typing import Any
from urllib.parse import urlparse

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
import httpx
from pydantic import BaseModel, Field

from .config import Settings
from .db import AuditStore

STRIP_HEADERS = {
    "host",
    "authorization",
    "x-api-key",
    "x-goog-api-key",
    "content-length",
}


class ForwardRequest(BaseModel):
    tenant_id: str = Field(min_length=1, max_length=128)
    provider: str = Field(min_length=1, max_length=32)  # "ollama" | "openai" | "gemini" | "anthropic"
    method: str = Field(default="POST", pattern="^(GET|POST)$")
    url: str = Field(min_length=1, max_length=2048)
    headers: dict[str, str] = Field(default_factory=dict)
    body: dict[str, Any] | list[Any] | str | None = None


def _validate_target_url(raw_url: str, cfg: Settings) -> str:
    parsed = urlparse(raw_url)
    host = (parsed.hostname or "").lower()
    if not host:
        raise HTTPException(status_code=400, detail="URL must include a host")

    scheme_ok = parsed.scheme == "https" or (
        parsed.scheme == "http" and host in cfg.allowed_http_hosts
    )
    if not scheme_ok:
        raise HTTPException(status_code=400, detail="Scheme not allowed for target host")

    if host not in cfg.allowed_hosts:
        raise HTTPException(status_code=403, detail=f"Host not in allowlist: {host}")

    try:
        ipaddress.ip_address(host)
        raise HTTPException(status_code=400, detail="Literal IP targets are disallowed")
    except ValueError:
        pass
    return raw_url


def _inject_auth_header(
    provider: str, headers: dict[str, str], keys: dict[str, str]
) -> dict[str, str]:
    provider_norm = provider.strip().lower()
    clean = {k: v for k, v in headers.items() if k.lower() not in STRIP_HEADERS}
    api_key = keys.get(provider_norm)

    if provider_norm == "ollama":
        if api_key:
            clean["Authorization"] = f"Bearer {api_key}"
        return clean

    if not api_key:
        raise HTTPException(status_code=503, detail=f"No API key configured for provider: {provider}")

    if provider_norm == "anthropic":
        clean["x-api-key"] = api_key
        clean.setdefault("anthropic-version", "2023-06-01")
    elif provider_norm == "gemini":
        clean["x-goog-api-key"] = api_key
    else:
        clean["Authorization"] = f"Bearer {api_key}"
    return clean


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or Settings()
    store = AuditStore(cfg.database_url)
    http_client: httpx.AsyncClient | None = None

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        nonlocal http_client
        store.init_schema()
        http_client = httpx.AsyncClient(
            timeout=httpx.Timeout(cfg.request_timeout_sec),
            follow_redirects=False,
        )
        try:
            yield
        finally:
            if http_client is not None:
                await http_client.aclose()

    async def verify_caller(authorization: str | None = Header(default=None)) -> None:
        if not cfg.proxy_token:
            if cfg.app_env in {"dev", "local", "test"} and cfg.allow_insecure_no_auth:
                return
            raise HTTPException(status_code=503, detail="Proxy auth not configured")
        if not authorization:
            raise HTTPException(status_code=401, detail="Missing bearer token")
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() != "bearer" or not hmac.compare_digest(token.strip(), cfg.proxy_token):
            raise HTTPException(status_code=403, detail="Invalid bearer token")

    app = FastAPI(title="outbound-proxy", version="0.1.0", lifespan=lifespan)

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/v1/forward", dependencies=[Depends(verify_caller)])
    async def forward(req: ForwardRequest, request: Request) -> Response:
        assert http_client is not None
        target_url = _validate_target_url(req.url, cfg)
        upstream_headers = _inject_auth_header(req.provider, req.headers, cfg.provider_keys)

        content_len = request.headers.get("content-length")
        if content_len:
            try:
                if int(content_len) > cfg.max_body_bytes:
                    raise HTTPException(status_code=413, detail="Request body too large")
            except ValueError:
                raise HTTPException(status_code=400, detail="Invalid Content-Length")

        t0 = time.monotonic()
        req_bytes = 0
        try:
            kwargs: dict[str, Any] = {"headers": upstream_headers}
            if isinstance(req.body, (dict, list)):
                encoded = json.dumps(req.body).encode("utf-8")
                kwargs["content"] = encoded
                kwargs["headers"] = {**upstream_headers, "content-type": "application/json"}
                req_bytes = len(encoded)
            elif isinstance(req.body, str):
                encoded = req.body.encode("utf-8")
                kwargs["content"] = encoded
                req_bytes = len(encoded)

            if req_bytes > cfg.max_body_bytes:
                raise HTTPException(status_code=413, detail="Request body too large")

            timeout = (
                httpx.Timeout(cfg.ollama_timeout_sec)
                if req.provider.strip().lower() == "ollama"
                else None
            )
            upstream = await http_client.request(req.method, target_url, timeout=timeout, **kwargs)
            latency_ms = int((time.monotonic() - t0) * 1000)
            resp_bytes = len(upstream.content)

            await store.record_async(
                tenant_id=req.tenant_id,
                provider=req.provider,
                target_url=target_url,
                status_code=upstream.status_code,
                latency_ms=latency_ms,
                req_bytes=req_bytes,
                resp_bytes=resp_bytes,
            )

            return Response(
                content=upstream.content,
                status_code=upstream.status_code,
                media_type=upstream.headers.get("content-type", "application/json"),
                headers={"X-Proxy-Latency-Ms": str(latency_ms)},
            )
        except HTTPException:
            raise
        except httpx.HTTPError as exc:
            latency_ms = int((time.monotonic() - t0) * 1000)
            await store.record_async(
                tenant_id=req.tenant_id,
                provider=req.provider,
                target_url=target_url,
                status_code=502,
                latency_ms=latency_ms,
                req_bytes=req_bytes,
                resp_bytes=0,
                error_detail=str(exc),
            )
            raise HTTPException(status_code=502, detail=f"Upstream error: {exc}") from exc

    return app


app = create_app()
