from __future__ import annotations

from dataclasses import dataclass
import re
import shlex
from typing import Any


@dataclass(frozen=True)
class PlannedToolCall:
    name: str
    path: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class MockPlan:
    pointer_paths: list[str]
    tool_calls: list[PlannedToolCall]
    assistant_prefix: str


_PY_C_RE = re.compile(r"python3\s+-c\s+(.+)$")


def _extract_python_cmd(message: str) -> list[str] | None:
    match = _PY_C_RE.search(message.strip())
    if not match:
        return None
    raw_expr = match.group(1).strip()
    try:
        parts = shlex.split(raw_expr)
        code = parts[0] if parts else raw_expr
    except ValueError:
        code = raw_expr.strip("'\"")
    return ["python3", "-c", code]


def build_mock_plan(message: str) -> MockPlan:
    lower = message.lower()
    if "remember:" in lower:
        note = message.split(":", 1)[1].strip()
        return MockPlan(
            pointer_paths=["memory"],
            tool_calls=[
                PlannedToolCall(
                    name="remember",
                    path="memory/remember",
                    arguments={"text": note, "cross_conversation": True},
                )
            ],
            assistant_prefix="Saved note.",
        )

    if "run " in lower or "python" in lower:
        cmd = _extract_python_cmd(message) or ["python3", "-c", "print('sandbox-ok')"]
        return MockPlan(
            pointer_paths=["sandbox"],
            tool_calls=[
                PlannedToolCall(
                    name="python_exec",
                    path="sandbox/python_exec",
                    arguments={"cmd": cmd},
                )
            ],
            assistant_prefix="Ran sandbox command.",
        )

    return MockPlan(
        pointer_paths=[],
        tool_calls=[],
        assistant_prefix="Ack.",
    )
