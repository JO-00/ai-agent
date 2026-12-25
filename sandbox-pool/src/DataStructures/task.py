from dataclasses import dataclass, field
from typing import Literal

@dataclass(frozen=True)
class Task:
    task_id: str
    tenant_id: str
    profile_id: str
    cmd: list[str]
    timeout_sec: int
    env: dict[str, str] = field(default_factory=dict)
    input_blobs: dict[str, bytes] = field(default_factory=dict)
    artifact_paths: tuple[str, ...] = ()
    max_artifact_bytes: int = 10 * 1024 * 1024
    dirty_on_nonzero: bool = True


@dataclass(frozen=True)
class TaskResult:
    task_id: str
    status: Literal["ok", "error", "timeout", "oom", "cancelled"]
    exit_code: int | None
    duration_ms: int
    stdout: bytes = b""
    stderr: bytes = b""
    truncated: bool = False
    artifacts_tar: bytes | None = None
    artifacts_uri: str | None = None  # use when spilled out-of-band instead of inline TAR
    evict: bool = True
    evict_reason: str | None = None
    error_detail: str | None = None
