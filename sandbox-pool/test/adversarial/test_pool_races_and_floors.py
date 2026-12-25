import asyncio
from datetime import datetime, timedelta, timezone
import pytest

from DataStructures import Container, ContainerState, PoolScheduler, Task
from conftest import FakeManager, make_spec


@pytest.mark.asyncio
async def test_stale_warm_entries_are_skipped_not_leased():
    spec = make_spec(max_containers=2)
    mgr = FakeManager()
    sched = PoolScheduler(mgr, specs={"py": spec}, max_inflight=2)

    now = datetime.now(timezone.utc)
    dead = Container("cid-dead", "n-dead", "py", "fake", now, now, ContainerState.EVICTING)
    sched._warm["py"] = [dead]

    res = await sched.run(Task("t-cold", "ten", "py", ["echo", "ok"], timeout_sec=5))
    assert res.status == "ok"
    assert mgr.provisioned == 1  # fell back to cold start instead of leasing EVICTING container


@pytest.mark.asyncio
async def test_reap_never_drops_below_min_warm():
    spec = make_spec(idle_ttl_sec=10, min_warm=2, max_containers=4)
    mgr = FakeManager()
    sched = PoolScheduler(mgr, specs={"py": spec}, max_inflight=2)

    old = datetime.now(timezone.utc) - timedelta(seconds=999)
    sched._warm["py"] = [
        Container("c1", "n1", "py", "fake", old, old, ContainerState.WARM),
        Container("c2", "n2", "py", "fake", old, old, ContainerState.WARM),
    ]

    await sched.reap_idle_and_reconcile()
    await asyncio.sleep(0.02)
    assert len(sched._warm["py"]) == 2
    assert mgr.recycled == []
