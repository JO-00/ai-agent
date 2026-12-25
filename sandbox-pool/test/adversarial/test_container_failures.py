import asyncio
import pytest

from DataStructures import PoolScheduler, Task
from conftest import FakeManager, make_spec


@pytest.mark.asyncio
async def test_provision_failure_propagates_without_leaking_warm_pool():
    mgr = FakeManager(provision_error=RuntimeError("docker daemon down"))
    sched = PoolScheduler(mgr, specs={"py": make_spec()}, max_inflight=2)

    with pytest.raises(RuntimeError, match="docker daemon down"):
        await sched.run(Task("t-fail", "ten", "py", ["echo", "hi"], timeout_sec=5))

    assert sched._warm.get("py", []) == []


@pytest.mark.asyncio
async def test_run_task_exception_recycles_container():
    mgr = FakeManager(run_error=RuntimeError("exec crashed"))
    sched = PoolScheduler(mgr, specs={"py": make_spec()}, max_inflight=2)

    with pytest.raises(RuntimeError, match="exec crashed"):
        await sched.run(Task("t-crash", "ten", "py", ["echo", "hi"], timeout_sec=5))

    await asyncio.sleep(0.02)
    assert mgr.recycled == ["cid-1"]
    assert all(c.container_id != "cid-1" for c in sched._warm.get("py", []))
