from __future__ import annotations

import base64
from typing import Any

import httpx,os


class OutboundProxyClient:
    def __init__(self, base_url: str, token: str = "", timeout_sec: float = 60.0) -> None:
        self._base_url = base_url.rstrip("/")
        self._token = token # this is basically inner cluster auth (pods to pods)
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(timeout_sec))

    async def close(self) -> None:
        await self._client.aclose()

    def _headers(self) -> dict[str, str]:
        headers: dict[str, str] = {}
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        return headers

    async def forward( # give model input to a proxy who validates and could potentially relay it to destinated model
        self,
        *,
        tenant_id: str, # proxy looks up db checks if user exhausted his credits etc
        provider: str, # ollama, openai etc
        url: str, # provider api url
        body: dict[str, Any], # model, messages, tool calls, will be forwarded to proxy who gives it to model
        method: str = "POST",
        headers: dict[str, str] | None = None, # like X-Request-ID it permits correlation between client and server logs
    ) -> dict[str, Any]:
        resp = await self._client.request(
            "POST",
            f"{self._base_url}/v1/forward",
            headers=self._headers(),
            json={
                "tenant_id": tenant_id,
                "provider": provider,
                "method": method,
                "url": url,
                "headers": headers or {},
                "body": body,
            },
            timeout=httpx.Timeout(connect=10.0, read=1000, write=30.0, pool=10.0),
        )
        resp.raise_for_status()
        return resp.json()
    
    async def complete_plan(
        self,
        *,
        tenant_id: str,
        provider: str,
        url: str,
        model: str,
        fallback_model: str | None,
        message: str,
        retrieved_chunks: list[str],
        available_paths: list[str],
        max_tool_calls: int,
        request_id: str | None = None,
    ) -> dict[str, Any]:
        body = {
            "model": model,
            "fallback_model": fallback_model,
            "max_tool_calls": max_tool_calls,
            "available_paths": available_paths,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Return strict JSON with keys: pointer_paths (list[str]), "
                        "tool_calls (list[{path, name, arguments}]), assistant_prefix (str). "
                        "Only pick paths from available_paths."
                    ),
                },
                {
                    "role": "user",
                    "content": message,
                    "context": retrieved_chunks,
                },
            ],
        }
        headers = {"X-Request-ID": request_id} if request_id else None
        return await self.forward(
            tenant_id=tenant_id,
            provider=provider,
            url=url,
            body=body,
            headers=headers,
        )



class SandboxPoolClient:
    def __init__(self, base_url: str, token: str = "", timeout_sec: float = 180.0) -> None:
        self._base_url = base_url.rstrip("/")
        self._token = token
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(timeout_sec))

    async def close(self) -> None:
        await self._client.aclose()

    def _headers(self) -> dict[str, str]:
        headers: dict[str, str] = {}
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        return headers

    async def run_task(
        self,
        *,
        task_id: str,
        tenant_id: str,
        profile_id: str,
        cmd: list[str],
        timeout_sec: int = 30,
        env: dict[str, str] | None = None,
        input_blobs: dict[str, bytes] | None = None,
        artifact_paths: list[str] | None = None,
        max_artifact_bytes: int = 10 * 1024 * 1024,
        dirty_on_nonzero: bool = True,
    ) -> dict[str, Any]:
        blobs_b64 = {
            path: base64.b64encode(data).decode("ascii")
            for path, data in (input_blobs or {}).items()
        }
        resp = await self._client.post(
            f"{self._base_url}/v1/tasks/run",
            headers=self._headers(),
            json={
                "task_id": task_id,
                "tenant_id": tenant_id,
                "profile_id": profile_id,
                "cmd": cmd,
                "timeout_sec": timeout_sec,
                "env": env or {},
                "input_blobs_b64": blobs_b64,
                "artifact_paths": artifact_paths or [],
                "max_artifact_bytes": max_artifact_bytes,
                "dirty_on_nonzero": dirty_on_nonzero,
            },
        )
        resp.raise_for_status()
        return resp.json()
