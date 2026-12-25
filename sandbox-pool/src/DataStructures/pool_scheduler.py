from dataclasses import dataclass
from .container import ContainerSpec , Container, ContainerState
import asyncio, time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from .container_manager import ContainerManager
from .history import ProfileHistory
from datetime import datetime, timezone
from .task import Task, TaskResult

@dataclass
class Lease:
    lease_id: str
    tenant_id: str
    container: Container
    enqueued_monotonic: float
    acquired_monotonic: float


class PoolScheduler:
    def __init__(
        self,
        manager: ContainerManager,
        specs: dict[str, ContainerSpec],
        max_inflight: int = 16,
        provision_rate_per_sec: float = 4.0,
    ) -> None:
        self.manager = manager
        self.specs = specs
        self.inflight = asyncio.Semaphore(max_inflight)
        self._lock = asyncio.Lock()

        # Per-profile LIFO warm stacks + active container tracking
        self._warm: dict[str, list[Container]] = {k: [] for k in specs}
        self._active: dict[str, Container] = {}  # container_id -> Container
        self._history: dict[str, ProfileHistory] = {k: ProfileHistory() for k in specs}
        self._pending_provisions: dict[str, int] = {k: 0 for k in specs}

        self._waiting_count = 0
        self._lease_seq = 0
        self._provision_sem = asyncio.Semaphore(max(1, int(provision_rate_per_sec)))
        self._bg_tasks: set[asyncio.Task[None]] = set()

    def _total_managed(self, profile_id: str) -> int:
        warm_n = len(self._warm[profile_id])
        active_n = sum(1 for c in self._active.values() if c.profile_id == profile_id)
        return warm_n + active_n + self._pending_provisions[profile_id]

    async def _provision_one(self, profile_id: str) -> Container:
        spec = self.specs[profile_id]
        async with self._lock:
            self._pending_provisions[profile_id] += 1

        t0 = time.monotonic()
        try:
            async with self._provision_sem:
                name = f"sbx-{profile_id}-{int(t0 * 1000)}"
                labels = {"app.role": "sandbox-worker", "profile": profile_id}
                container = await self.manager.provision(spec, name=name, labels=labels)
        finally:
            async with self._lock:
                self._pending_provisions[profile_id] -= 1

        prov_ms = int((time.monotonic() - t0) * 1000)
        self._history[profile_id].record_provision(prov_ms)
        container.state = ContainerState.WARM
        return container

    def _spawn_bg(self, coro: asyncio.coroutines) -> None:
        task = asyncio.create_task(coro)
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    async def _bg_warm_to_stack(self, profile_id: str) -> None:
        spec = self.specs[profile_id]
        async with self._lock:
            if self._total_managed(profile_id) >= spec.max_containers:
                return
        container = await self._provision_one(profile_id)
        async with self._lock:
            if self._total_managed(profile_id) <= spec.max_containers:
                self._warm[profile_id].append(container)
            else:
                self._spawn_bg(self._recycle_container(container, force=True))

    async def _recycle_container(self, container: Container, force: bool = True) -> None:
        container.state = ContainerState.EVICTING
        try:
            await self.manager.recycle(container, force=force)
        finally:
            container.state = ContainerState.REMOVED
            async with self._lock:
                self._active.pop(container.container_id, None)

    @asynccontextmanager
    async def acquire_lease(self, tenant_id: str, profile_id: str) -> AsyncIterator[Lease]:
        spec = self.specs[profile_id]
        enqueued = time.monotonic()

        async with self._lock:
            self._waiting_count += 1

        try:
            async with self.inflight:
                container = await self._pop_or_cold_start(profile_id, spec)
                acquired = time.monotonic()

                async with self._lock:
                    self._lease_seq += 1
                    lease_id = f"lease-{self._lease_seq}"
                    container.state = ContainerState.LEASED
                    container.lease_id = lease_id
                    container.tenant_id = tenant_id
                    self._active[container.container_id] = container

                lease = Lease(
                    lease_id=lease_id,
                    tenant_id=tenant_id,
                    container=container,
                    enqueued_monotonic=enqueued,
                    acquired_monotonic=acquired,
                )
                try:
                    yield lease
                finally:
                    await self._release_lease(lease, spec, force_evict=container.dirty)
        finally:
            async with self._lock:
                self._waiting_count = max(0, self._waiting_count - 1)

    async def _pop_or_cold_start(self, profile_id: str, spec: ContainerSpec) -> Container:
        async with self._lock:
            while self._warm[profile_id]:
                candidate = self._warm[profile_id].pop()
                if candidate.state == ContainerState.WARM:
                    return candidate

            can_provision = self._total_managed(profile_id) < spec.max_containers

        if can_provision:
            return await self._provision_one(profile_id)

        # Pool at cap: poll briefly for a returned warm container
        while True:
            await asyncio.sleep(0.05)
            async with self._lock:
                while self._warm[profile_id]:
                    candidate = self._warm[profile_id].pop()
                    if candidate.state == ContainerState.WARM:
                        return candidate

    async def _release_lease(self, lease: Lease, spec: ContainerSpec, force_evict: bool) -> None:
        c = lease.container
        c.lease_id = None
        c.tenant_id = None

        should_evict = force_evict or c.dirty or spec.reuse_policy == "always_evict"
        if should_evict:
            self._spawn_bg(self._recycle_container(c, force=True))
            async with self._lock:
                # Replenish if waiters exist or profile is below min_warm
                need_replenish = (
                    self._waiting_count > 0
                    or self._total_managed(c.profile_id) < spec.min_warm
                )
            if need_replenish:
                self._spawn_bg(self._bg_warm_to_stack(c.profile_id))
            return

        c.last_used_at = datetime.now(timezone.utc)
        c.state = ContainerState.WARM
        async with self._lock:
            self._active.pop(c.container_id, None)
            self._warm[c.profile_id].append(c)

    async def run(self, task: Task) -> TaskResult:
        spec = self.specs[task.profile_id]
        clamped_timeout = min(task.timeout_sec, spec.max_timeout_sec)
        bounded_task = task if clamped_timeout == task.timeout_sec else Task(
            **{**task.__dict__, "timeout_sec": clamped_timeout}
        )

        async with self.acquire_lease(task.tenant_id, task.profile_id) as lease:
            wait_ms = int((lease.acquired_monotonic - lease.enqueued_monotonic) * 1000)
            exec_t0 = time.monotonic()
            result = await self.manager.run_task(lease.container, bounded_task)
            exec_ms = int((time.monotonic() - exec_t0) * 1000)

            self._history[task.profile_id].record_run(wait_ms=wait_ms, exec_ms=exec_ms)

            if result.evict or (task.dirty_on_nonzero and result.exit_code not in (0, None)):
                lease.container.dirty = True
                return TaskResult(
                    **{
                        **result.__dict__,
                        "evict": True,
                        "evict_reason": result.evict_reason or "nonzero_exit",
                    }
                )
            return result

    async def reap_idle_and_reconcile(self) -> None:
        now = datetime.now(timezone.utc)
        to_recycle: list[Container] = []
        to_top_up: list[str] = []

        async with self._lock:
            for profile_id, spec in self.specs.items():
                kept: list[Container] = []
                for c in self._warm[profile_id]:
                    idle_sec = (now - c.last_used_at).total_seconds()
                    if idle_sec > spec.idle_ttl_sec and len(kept) >= spec.min_warm:
                        to_recycle.append(c)
                    else:
                        kept.append(c)
                self._warm[profile_id] = kept

                deficit = spec.min_warm - self._total_managed(profile_id)
                for _ in range(max(0, deficit)):
                    to_top_up.append(profile_id)

        for c in to_recycle:
            self._spawn_bg(self._recycle_container(c, force=True))
        for profile_id in to_top_up:
            self._spawn_bg(self._bg_warm_to_stack(profile_id))

        await self.manager.reconcile({"app.role": "sandbox-worker"})
