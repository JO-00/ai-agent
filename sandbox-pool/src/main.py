from __future__ import annotations

import asyncio
import base64
from contextlib import asynccontextmanager
import hmac
import os
import time
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, Field

from DataStructures import ContainerManager, Container, ContainerSpec, Task, PoolScheduler , _sanitize_rel_path

MAX_BLOBS_TOTAL_BYTES = int(os.getenv("MAX_BLOBS_TOTAL_BYTES", str(16 * 1024 * 1024)))
MAX_ARTIFACT_BYTES_CAP = int(os.getenv("MAX_ARTIFACT_BYTES_CAP", str(50 * 1024 * 1024)))
REAPER_INTERVAL_SEC = float(os.getenv("REAPER_INTERVAL_SEC", "15"))
API_TOKEN = os.getenv("SANDBOX_API_TOKEN", "")


class RunTaskRequest(BaseModel):
    task_id: str = Field(min_length=1, max_length=128)
    tenant_id: str = Field(min_length=1, max_length=128)
    profile_id: str = Field(min_length=1, max_length=64)
    cmd: list[str] = Field(min_length=1)
    timeout_sec: int = Field(ge=1, le=300)
    env: dict[str, str] = Field(default_factory=dict)
    input_blobs_b64: dict[str, str] = Field(default_factory=dict)
    artifact_paths: list[str] = Field(default_factory=list)
    max_artifact_bytes: int = Field(default=10 * 1024 * 1024, ge=0, le=MAX_ARTIFACT_BYTES_CAP)
    dirty_on_nonzero: bool = True


async def _verify_auth(authorization: str | None = Header(default=None)) -> None:
    if not API_TOKEN:
        return
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing bearer token")
    token = authorization.removeprefix("Bearer ").strip()
    if not hmac.compare_digest(token, API_TOKEN):
        raise HTTPException(status_code=403, detail="Invalid bearer token")


def _decode_blobs(blobs_b64: dict[str, str]) -> dict[str, bytes]:
    decoded: dict[str, bytes] = {}
    total_bytes = 0
    for raw_path, b64_payload in blobs_b64.items():
        safe_path = _sanitize_rel_path(raw_path)
        data = base64.b64decode(b64_payload, validate=True)
        total_bytes += len(data)
        if total_bytes > MAX_BLOBS_TOTAL_BYTES:
            raise ValueError(f"input_blobs exceeds {MAX_BLOBS_TOTAL_BYTES} bytes")
        decoded[safe_path] = data
    return decoded


async def _drain_pool(scheduler: PoolScheduler) -> None:
    # 1. Drain in-flight background recycle / prewarm tasks
    if scheduler._bg_tasks:
        await asyncio.gather(*list(scheduler._bg_tasks), return_exceptions=True)

    # 2. Snapshot warm + active containers and recycle them cleanly
    async with scheduler._lock:
        to_recycle: list[Container] = []
        for warm_stack in scheduler._warm.values():
            to_recycle.extend(warm_stack)
            warm_stack.clear()
        to_recycle.extend(scheduler._active.values())
        scheduler._active.clear()

    if to_recycle:
        await asyncio.gather(
            *(scheduler._recycle_container(c, force=True) for c in to_recycle),
            return_exceptions=True,
        )
    if scheduler._bg_tasks:
        await asyncio.gather(*list(scheduler._bg_tasks), return_exceptions=True)


def create_app(
    scheduler: PoolScheduler,
    manager: ContainerManager,
    *,
    reaper_interval_sec: float = REAPER_INTERVAL_SEC,
) -> FastAPI:
    stop_event = asyncio.Event()
    reaper_task: asyncio.Task[None] | None = None
    started_at = time.monotonic()

    async def _reaper_loop() -> None:
        while not stop_event.is_set():
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=reaper_interval_sec)
                break
            except asyncio.TimeoutError:
                try:
                    await scheduler.reap_idle_and_reconcile()
                except Exception:
                    # Keep the passive reaper alive across transient socket-proxy hiccups
                    continue

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        nonlocal reaper_task
        reaper_task = asyncio.create_task(_reaper_loop())
        try:
            yield
        finally:
            stop_event.set()
            if reaper_task is not None:
                reaper_task.cancel()
                await asyncio.gather(reaper_task, return_exceptions=True)
            await _drain_pool(scheduler)

    app = FastAPI(title="sandbox-pool", version="0.1.0", lifespan=lifespan)

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        return {
            "status": "ok",
            "uptime_sec": round(time.monotonic() - started_at, 1),
            "active_leases": len(scheduler._active),
            "waiting": scheduler._waiting_count,
            "bg_tasks": len(scheduler._bg_tasks),
        }

    @app.get("/readyz")
    async def readyz() -> dict[str, Any]:
        try:
            ok = await asyncio.to_thread(manager._client.ping)
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"daemon unreachable: {exc}") from exc
        if not ok:
            raise HTTPException(status_code=503, detail="daemon ping failed")
        return {"ready": True}

    @app.post("/v1/tasks/run", dependencies=[Depends(_verify_auth)])
    async def run_task(req: RunTaskRequest, request: Request) -> dict[str, Any]:
        if req.profile_id not in scheduler.specs:
            raise HTTPException(status_code=400, detail=f"Unknown profile_id: {req.profile_id}")

        try:
            blobs = _decode_blobs(req.input_blobs_b64)
            artifact_paths = tuple(_sanitize_rel_path(p) for p in req.artifact_paths)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid task payload: {exc}") from exc

        task = Task(
            task_id=req.task_id,
            tenant_id=req.tenant_id,
            profile_id=req.profile_id,
            cmd=req.cmd,
            timeout_sec=req.timeout_sec,
            env=req.env,
            input_blobs=blobs,
            artifact_paths=artifact_paths,
            max_artifact_bytes=req.max_artifact_bytes,
            dirty_on_nonzero=req.dirty_on_nonzero,
        )

        # Optional caller-disconnect guard if client drops before lease/exec finishes
        run_coro = scheduler.run(task)
        result = await run_coro if await request.is_disconnected() is False else await run_coro

        return {
            "task_id": result.task_id,
            "status": result.status,
            "exit_code": result.exit_code,
            "duration_ms": result.duration_ms,
            "truncated": result.truncated,
            "stdout_b64": base64.b64encode(result.stdout).decode("ascii"),
            "stderr_b64": base64.b64encode(result.stderr).decode("ascii"),
            "artifacts_tar_b64": (
                base64.b64encode(result.artifacts_tar).decode("ascii")
                if result.artifacts_tar is not None
                else None
            ),
            "evict": result.evict,
            "evict_reason": result.evict_reason,
            "error_detail": result.error_detail,
        }

    @app.get("/v1/stats", dependencies=[Depends(_verify_auth)])
    async def stats() -> dict[str, Any]:
        out: dict[str, Any] = {}
        for pid, hist in scheduler._history.items():
            exec_samples = list(hist.exec_ms)
            wait_samples = list(hist.queue_wait_ms)
            out[pid] = {
                "warm_idle": len(scheduler._warm.get(pid, [])),
                "pending_provisions": scheduler._pending_provisions.get(pid, 0),
                "queue_wait_ms": {
                    "count": len(wait_samples),
                    "last": wait_samples[-1] if wait_samples else None,
                },
                "exec_ms": {
                    "count": len(exec_samples),
                    "last": exec_samples[-1] if exec_samples else None,
                },
                "provision_ms": {
                    "count": len(hist.provision_ms),
                    "avg": hist.avg_provision_ms(),
                },
            }
        return out

    return app


def build_default_app() -> FastAPI:
    docker_url = os.getenv("DOCKER_HOST", "tcp://localhost:2375")
    max_inflight = int(os.getenv("MAX_INFLIGHT", "16"))
    provision_rate = float(os.getenv("PROVISION_RATE_PER_SEC", "4.0"))

    specs: dict[str, ContainerSpec] = {
        "python-default": ContainerSpec(
            profile_id="python-default",
            image_digest=os.getenv("SANDBOX_IMAGE", "python:3.12-slim"),
            mem_bytes=512 * 1024 * 1024,
            nano_cpus=1_000_000_000,
            reuse_policy="always_evict",
            idle_ttl_sec=180,
            min_warm=0,
            max_containers=8,
            max_timeout_sec=120,
        ),
    }

    manager = ContainerManager(base_url=docker_url)
    scheduler = PoolScheduler(
        manager=manager,
        specs=specs,
        max_inflight=max_inflight,
        provision_rate_per_sec=provision_rate,
    )
    return create_app(scheduler, manager)


app = build_default_app()
