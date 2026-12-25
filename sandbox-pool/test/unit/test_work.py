import asyncio
from datetime import datetime, timedelta, timezone
import io
import tarfile
import pytest
from DataStructures import (
    _cap_bytes,
    _extract_tar_bounded,
    ProfileHistory,
    ContainerSpec,
    Container,
    ContainerState,
    Task,
    TaskResult,
    PoolScheduler,
)
from conftest import ArchiveContainer, FakeManager, make_tar_bytes


def test_cap_bytes():
    assert _cap_bytes(b"abcdef", 10) == (b"abcdef", False)
    assert _cap_bytes(b"abcdef", 4) == (b"abcd", True)
    assert _cap_bytes(b"abcdef", 0) == (b"", True)
    assert _cap_bytes(b"", 0) == (b"", False)


def test_extract_tar_bounded_blocks_slip_and_symlinks():
    tar_bytes = make_tar_bytes([
        ("../escape.txt", b"pwn", 0o644, tarfile.REGTYPE, None),
        ("link.txt", b"", 0o777, tarfile.SYMTYPE, "/etc/passwd"),
        ("ok.txt", b"hello", 0o755, tarfile.REGTYPE, None),
    ])
    out_tar, truncated = _extract_tar_bounded(
        ArchiveContainer(tar_bytes),
        paths=("/sandbox/out",),
        max_bytes=1024,
    )
    assert truncated is True
    assert out_tar is not None

    with tarfile.open(fileobj=io.BytesIO(out_tar), mode="r:") as tf:
        members = tf.getmembers()
        assert [m.name for m in members] == ["ok.txt"]
        assert members[0].mode & 0o777 == 0o644
        assert tf.extractfile("ok.txt").read() == b"hello"


def test_extract_tar_bounded_enforces_byte_budget():
    tar_bytes = make_tar_bytes([
        ("big.bin", b"x" * 200, 0o644, tarfile.REGTYPE, None),
    ])
    out_tar, truncated = _extract_tar_bounded(
        ArchiveContainer(tar_bytes),
        paths=("/sandbox/out/big.bin",),
        max_bytes=64,
    )
    assert out_tar is None
    assert truncated is True


def test_profile_history_bounds_and_clamps():
    hist = ProfileHistory(max_samples=3)
    hist.record_run(-10, 100)
    hist.record_run(20, 200)
    hist.record_run(30, 300)
    hist.record_run(40, 400)
    hist.record_provision(500)

    assert list(hist.queue_wait_ms) == [20, 30, 40]
    assert list(hist.exec_ms) == [200, 300, 400]
    assert hist.avg_provision_ms() == 500.0

    async def provision(self, spec: ContainerSpec, name: str, labels: dict[str, str]) -> Container:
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
        return []


@pytest.mark.asyncio
async def test_scheduler_lifo_eviction_and_timeout_clamp():
    spec = ContainerSpec(
        profile_id="py",
        image_digest="sha256:abc",
        mem_bytes=256 * 1024 * 1024,
        nano_cpus=1_000_000_000,
        reuse_policy="clean_exit_only",
        max_timeout_sec=10,
        max_containers=4,
    )
    mgr = FakeManager()
    sched = PoolScheduler(mgr, specs={"py": spec}, max_inflight=2)

    # Seed two warm containers; LIFO should pop cid-2 first
    now = datetime.now(timezone.utc)
    c1 = Container("cid-1", "n1", "py", "fake", now, now, ContainerState.WARM)
    c2 = Container("cid-2", "n2", "py", "fake", now, now, ContainerState.WARM)
    sched._warm["py"] = [c1, c2]

    res1 = await sched.run(Task("t1", "ten", "py", ["echo", "hi"], timeout_sec=999))
    assert res1.status == "ok"
    assert mgr.seen_timeouts == [10]
    assert sched._warm["py"][-1].container_id == "cid-2"

    # Failing task marks dirty and recycles
    res2 = await sched.run(Task("t2", "ten", "py", ["fail"], timeout_sec=5))
    assert res2.evict is True
    for _ in range(10):
        if mgr.recycled:
            break
        await pytest.importorskip("asyncio").sleep(0.01)
    assert "cid-2" in mgr.recycled


@pytest.mark.asyncio
async def test_reap_idle_respects_ttl_and_min_warm():
    spec = ContainerSpec(
        profile_id="py",
        image_digest="sha256:abc",
        mem_bytes=256 * 1024 * 1024,
        nano_cpus=1_000_000_000,
        idle_ttl_sec=60,
        min_warm=1,
        max_containers=4,
    )
    mgr = FakeManager()
    sched = PoolScheduler(mgr, specs={"py": spec}, max_inflight=2)

    old = datetime.now(timezone.utc) - timedelta(seconds=120)
    c1 = Container("cid-1", "n1", "py", "fake", old, old, ContainerState.WARM)
    c2 = Container("cid-2", "n2", "py", "fake", old, old, ContainerState.WARM)
    sched._warm["py"] = [c1, c2]

    await sched.reap_idle_and_reconcile()
    for _ in range(10):
        if mgr.recycled:
            break
        await pytest.importorskip("asyncio").sleep(0.01)

    assert len(sched._warm["py"]) == 1
    assert len(mgr.recycled) == 1
