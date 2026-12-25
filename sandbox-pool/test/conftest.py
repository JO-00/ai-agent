from datetime import datetime, timezone
import io
import tarfile
import pytest

from DataStructures import Container, ContainerSpec, ContainerState, Task, TaskResult


def make_tar_bytes(entries: list[tuple[str, bytes, int, int, str | None]]) -> bytes:
    """Build an in-memory TAR archive from (name, payload, mode, typeflag, linkname) tuples."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for name, payload, mode, typeflag, linkname in entries:
            info = tarfile.TarInfo(name=name)
            info.type = typeflag
            info.mode = mode
            if linkname:
                info.linkname = linkname
            if typeflag == tarfile.REGTYPE:
                info.size = len(payload)
                tf.addfile(info, io.BytesIO(payload))
            else:
                tf.addfile(info)
    return buf.getvalue()


class ArchiveContainer:
    """Minimal fake container exposing get_archive for TAR extraction tests."""

    def __init__(self, tar_bytes: bytes):
        self._tar_bytes = tar_bytes

    def get_archive(self, _path: str):
        return io.BytesIO(self._tar_bytes), {}


def make_spec(
    profile_id: str = "py",
    *,
    idle_ttl_sec: int = 60,
    min_warm: int = 0,
    max_containers: int = 4,
) -> ContainerSpec:
    """Create a ContainerSpec with sensible test defaults."""
    return ContainerSpec(
        profile_id=profile_id,
        image_digest="sha256:abc",
        mem_bytes=256 * 1024 * 1024,
        nano_cpus=1_000_000_000,
        idle_ttl_sec=idle_ttl_sec,
        min_warm=min_warm,
        max_containers=max_containers,
    )


class FakeManager:
    """Shared fake ContainerManager for unit and adversarial pool tests."""

    def __init__(
        self,
        *,
        provision_error: Exception | None = None,
        run_error: Exception | None = None,
        reconcile_ids: list[str] | None = None,
    ):
        self.provisioned = 0
        self.recycled: list[str] = []
        self.seen_timeouts: list[int] = []
        self.in_flight = 0
        self.peak_in_flight = 0
        self.provision_error = provision_error
        self.run_error = run_error
        self.reconcile_ids = reconcile_ids or []

    async def provision(self, spec: ContainerSpec, name: str, labels: dict[str, str]) -> Container:
        if self.provision_error is not None:
            raise self.provision_error
        self.provisioned += 1
        now = datetime.now(timezone.utc)
        return Container(
            container_id=f"cid-{self.provisioned}",
            name=name,
            profile_id=spec.profile_id,
            backend="fake",
            created_at=now,
            last_used_at=now,
            state=ContainerState.WARM,
        )

    async def run_task(self, container: Container, task: Task) -> TaskResult:
        if self.run_error is not None:
            raise self.run_error
        self.in_flight += 1
        self.peak_in_flight = max(self.peak_in_flight, self.in_flight)
        self.seen_timeouts.append(task.timeout_sec)
        try:
            dirty = task.cmd == ["fail"]
            return TaskResult(
                task_id=task.task_id,
                status="error" if dirty else "ok",
                exit_code=1 if dirty else 0,
                duration_ms=5,
                evict=dirty,
                evict_reason="nonzero_exit" if dirty else None,
            )
        finally:
            self.in_flight -= 1

    async def recycle(self, container: Container, force: bool = True) -> None:
        self.recycled.append(container.container_id)

    async def reconcile(self, label_selector: dict[str, str]) -> list[str]:
        return list(self.reconcile_ids)
