from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from .container import Container , ContainerSpec, ContainerState
from .task import TaskResult , Task
import time
from typing import Any
from .helpers import _build_tar_bytes , _cap_bytes,_extract_tar_bounded
import docker
from docker.errors import APIError, NotFound


class ContainerManager:
    def __init__(
        self,
        base_url: str,  # e.g. "tcp://socket-proxy:2375"
        backend_name: str = "docker",
        artifact_root: str = "/sandbox/out",
        input_root: str = "/sandbox/in",
        api_timeout_sec: int = 30,
    ) -> None:
        self._client = docker.DockerClient(base_url=base_url, timeout=api_timeout_sec)
        self.backend_name = backend_name
        self.artifact_root = artifact_root
        self.input_root = input_root

    async def provision(
        self,
        spec: ContainerSpec,
        name: str,
        labels: dict[str, str],
    ) -> Container:
        merged_labels = {
            **labels,
            "app.ephemeral": "true",
            "app.profile": spec.profile_id,
        }

        host_config = self._client.api.create_host_config(
            mem_limit=spec.mem_bytes,
            nano_cpus=spec.nano_cpus,
            pids_limit=spec.pids_limit,
            network_mode=spec.network_mode,
            read_only=spec.read_only_rootfs,
            cap_drop=list(spec.cap_drop),
            security_opt=["no-new-privileges:true"],
            tmpfs={
                "/tmp": f"rw,noexec,nosuid,size={spec.tmpfs_mb}m",
                self.input_root: "rw,noexec,nosuid,size=64m",
                self.artifact_root: "rw,noexec,nosuid,size=128m",
            },
        )

        def _create_and_start() -> str:
            created = self._client.api.create_container(
                image=spec.image_digest,
                name=name,
                labels=merged_labels,
                command=["sleep", "infinity"],
                detach=True,
                host_config=host_config,
            )
            container_id = created["Id"]
            self._client.api.start(container=container_id)
            return container_id

        container_id = await asyncio.to_thread(_create_and_start)
        now = datetime.now(timezone.utc)
        return Container(
            container_id=container_id,
            name=name,
            profile_id=spec.profile_id,
            backend=self.backend_name,
            created_at=now,
            last_used_at=now,
            state=ContainerState.WARM,
        )


    async def run_task(self, container: Container, task: Task) -> TaskResult:
        t0 = time.monotonic()

        def _exec_sync() -> TaskResult:
            try:
                raw = self._client.containers.get(container.container_id)
            except NotFound:
                return TaskResult(
                    task_id=task.task_id,
                    status="error",
                    exit_code=None,
                    duration_ms=int((time.monotonic() - t0) * 1000),
                    evict=True,
                    evict_reason="missing_container",
                    error_detail="container disappeared before exec",
                )

            # 1. Stage input_blobs via TAR (no host mounts)
            if task.input_blobs:
                tar_bytes = _build_tar_bytes(task.input_blobs)
                raw.put_archive(self.input_root, tar_bytes)

            # 2. Create exec instance with env & bounded streams
            exec_id = self._client.api.exec_create(
                raw.id,
                cmd=task.cmd,
                environment=task.env or None,
                stdout=True,
                stderr=True,
            )["Id"]


            sock_wrap = self._client.api.exec_start(
                exec_id,
                detach=False,
                tty=False,
                stream=False,
                demux=True,
            )
            # Note: for real timeout enforcement, run exec_start in a worker thread
            # with asyncio.wait_for(..., timeout=task.timeout_sec) and kill on expiry.
            stdout_raw, stderr_raw = sock_wrap if isinstance(sock_wrap, tuple) else (sock_wrap or b"", b"")
            stdout, stdout_trunc = _cap_bytes(stdout_raw or b"", 256 * 1024)
            stderr, stderr_trunc = _cap_bytes(stderr_raw or b"", 256 * 1024)

            inspect = self._client.api.exec_inspect(exec_id)
            exit_code = inspect.get("ExitCode")

            # 3. Check container OOM state
            raw.reload()
            oom_killed = bool(raw.attrs.get("State", {}).get("OOMKilled", False))

            # 4. Extract TAR artifacts if requested
            artifacts_tar: bytes | None = None
            artifacts_trunc = False
            if task.artifact_paths:
                artifacts_tar, artifacts_trunc = _extract_tar_bounded(
                    raw,
                    paths=task.artifact_paths,
                    max_bytes=task.max_artifact_bytes,
                )

            duration_ms = int((time.monotonic() - t0) * 1000)

            if oom_killed:
                return TaskResult(
                    task_id=task.task_id,
                    status="oom",
                    exit_code=exit_code,
                    duration_ms=duration_ms,
                    stdout=stdout,
                    stderr=stderr,
                    truncated=stdout_trunc or stderr_trunc or artifacts_trunc,
                    artifacts_tar=artifacts_tar,
                    evict=True,
                    evict_reason="oom_killed",
                )

            if exit_code not in (0, None):
                evict = task.dirty_on_nonzero
                return TaskResult(
                    task_id=task.task_id,
                    status="error",
                    exit_code=exit_code,
                    duration_ms=duration_ms,
                    stdout=stdout,
                    stderr=stderr,
                    truncated=stdout_trunc or stderr_trunc or artifacts_trunc,
                    artifacts_tar=artifacts_tar,
                    evict=evict,
                    evict_reason="nonzero_exit" if evict else None,
                )

            return TaskResult(
                task_id=task.task_id,
                status="ok",
                exit_code=0,
                duration_ms=duration_ms,
                stdout=stdout,
                stderr=stderr,
                truncated=stdout_trunc or stderr_trunc or artifacts_trunc,
                artifacts_tar=artifacts_tar,
                evict=False,
                evict_reason=None,
            )

        try:
            return await asyncio.wait_for(
                asyncio.to_thread(_exec_sync),
                timeout=task.timeout_sec + 2,  # outer safety net; inner timeout kills exec
            )
        except asyncio.TimeoutError:
            # Force-evict on timeout so stuck child processes can't leak
            await self.recycle(container, force=True)
            return TaskResult(
                task_id=task.task_id,
                status="timeout",
                exit_code=None,
                duration_ms=int((time.monotonic() - t0) * 1000),
                evict=True,
                evict_reason="timeout",
                error_detail=f"exceeded {task.timeout_sec}s",
            )
        except APIError as exc:
            return TaskResult(
                task_id=task.task_id,
                status="error",
                exit_code=None,
                duration_ms=int((time.monotonic() - t0) * 1000),
                evict=True,
                evict_reason="daemon_error",
                error_detail=str(exc),
            )

    async def recycle(self, container: Container, force: bool = True) -> None:
        def _remove_sync() -> None:
            try:
                raw = self._client.containers.get(container.container_id)
            except NotFound:
                return
            try:
                raw.remove(force=force, v=True)
            except APIError:
                if force:
                    raw.kill()
                    raw.remove(force=True, v=True)

        await asyncio.to_thread(_remove_sync)

    async def reconcile(self, label_selector: dict[str, str]) -> list[str]:
        filters = {"label": [f"{k}={v}" for k, v in label_selector.items()]}

        def _reconcile_sync() -> list[str]:
            removed_ids: list[str] = []
            containers = self._client.containers.list(all=True, filters=filters)
            for raw in containers:
                status = raw.status
                oom = bool(raw.attrs.get("State", {}).get("OOMKilled", False))
                if status in ("exited", "dead") or oom:
                    try:
                        raw.remove(force=True, v=True)
                        removed_ids.append(raw.id)
                    except APIError:
                        continue
            return removed_ids

        return await asyncio.to_thread(_reconcile_sync)
