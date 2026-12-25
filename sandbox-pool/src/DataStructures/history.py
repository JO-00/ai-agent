from dataclasses import dataclass, field
from collections import deque

@dataclass
class ProfileHistory:
    max_samples: int = 300
    queue_wait_ms: deque[int] = field(default_factory=deque)
    exec_ms: deque[int] = field(default_factory=deque)
    provision_ms: deque[int] = field(default_factory=deque)

    def __post_init__(self) -> None:
        self.queue_wait_ms = deque(self.queue_wait_ms, maxlen=self.max_samples)
        self.exec_ms = deque(self.exec_ms, maxlen=self.max_samples)
        self.provision_ms = deque(self.provision_ms, maxlen=self.max_samples)

    def record_run(self, wait_ms: int, exec_ms: int) -> None:
        self.queue_wait_ms.append(max(0, wait_ms))
        self.exec_ms.append(max(0, exec_ms))

    def record_provision(self, prov_ms: int) -> None:
        self.provision_ms.append(max(0, prov_ms))

    def avg_provision_ms(self) -> float:
        return sum(self.provision_ms) / len(self.provision_ms) if self.provision_ms else 0.0
