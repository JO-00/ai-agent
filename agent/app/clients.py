from __future__ import annotations

import base64
from typing import Any

import httpx


class OutboundProxyClient:
    def __init__(self, base_url: str, token: str = "", timeout_sec: float = 60.0) -> None:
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

    async def forward(
        self,
        *,
        tenant_id: str,
        provider: str,
        url: str,
        body: dict[str, Any],
        method: str = "POST",
        headers: dict[str, str] | None = None,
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
        )
        resp.raise_for_status()
        return resp.json()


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
