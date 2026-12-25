from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Literal

ReusePolicy = Literal["always_evict", "clean_exit_only"]


class ContainerState(str, Enum):
    CREATING = "creating"
    WARM = "warm"
    LEASED = "leased"
    EVICTING = "evicting"
    REMOVED = "removed"


@dataclass(frozen=True)
class ContainerSpec:
    profile_id: str
    image_digest: str
    mem_bytes: int
    nano_cpus: int
    pids_limit: int = 128
    tmpfs_mb: int = 64
    shm_mb: int = 16
    network_mode: str = "sandbox_net"
    read_only_rootfs: bool = True
    cap_drop: tuple[str, ...] = ("ALL",)
    reuse_policy: ReusePolicy = "always_evict"
    idle_ttl_sec: int = 300
    min_warm: int = 0
    max_containers: int = 8
    max_timeout_sec: int = 120


@dataclass
class Container:
    container_id: str
    name: str
    profile_id: str
    backend: Literal["docker", "k8s"]
    created_at: datetime
    last_used_at: datetime
    state: ContainerState = ContainerState.CREATING
    labels: dict[str, str] = field(default_factory=dict)
    lease_id: str | None = None
    tenant_id: str | None = None
    lease_expires_at: datetime | None = None
    dirty: bool = False
    dirty_reason: str | None = None
