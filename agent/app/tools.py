from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Awaitable, Callable
import uuid

from .clients import SandboxPoolClient
from .memory import MarkovLogger, MemoryStore

ToolHandler = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    path: str
    description: str
    handler: ToolHandler


class ToolRegistry:
    TREE: dict[str, list[str]] = {
        "sandbox": ["sandbox/python_exec", "sandbox/artifacts"],
        "memory": ["memory/remember", "memory/recall"],
        "egress": ["egress/status"],
    }

    def __init__(
        self,
        *,
        pool_client: SandboxPoolClient,
        memory_store: MemoryStore,
        markov: MarkovLogger,
        max_tools_per_turn: int = 4,
    ) -> None:
        self._pool = pool_client
        self._memory = memory_store
        self._markov = markov
        self._max_tools_per_turn = max_tools_per_turn
        self._bags: dict[str, dict[str, ToolDefinition]] = {
            "sandbox": {
                "python_exec": ToolDefinition(
                    name="python_exec",
                    path="sandbox/python_exec",
                    description="Execute argv command in an isolated pooled container",
                    handler=self._handle_python_exec,
                ),
            },
            "memory": {
                "remember": ToolDefinition(
                    name="remember",
                    path="memory/remember",
                    description="Store a durable note (optionally cross_conversation)",
                    handler=self._handle_remember,
                ),
            },
            "egress": {},
        }
    def list_pointer_paths(self) -> list[str]:
        return list(self.TREE.keys())


    def discover_paths(self, paths: list[str]) -> dict[str, ToolDefinition]:
        self._markov.record("pointer_discover")
        discovered: dict[str, ToolDefinition] = {}

        for path in paths:
            clean = path.strip("/")
            if clean in self.TREE:
                for tool in self._bags.get(clean, {}).values():
                    discovered[tool.path] = tool
                continue

            parts = [p for p in clean.split("/") if p]
            if len(parts) >= 2:
                bag_path = "/".join(parts[:-1])
                tool_name = parts[-1]
                tool = self._bags.get(bag_path, {}).get(tool_name)
                if tool:
                    discovered[tool.path] = tool

        return discovered


    def select_tools(
        self,
        requested_paths: list[str],  # list of bag (leaf-parent) paths
        *,
        primary_model: str,
        fallback_model: str,
    ) -> tuple[list[ToolDefinition], str]:
        discovered = self.discover_paths(requested_paths)
        tools_discovered = list({t.path: t for t in discovered.values()}.values())

        if len(tools_discovered) > self._max_tools_per_turn:
            return tools_discovered[: self._max_tools_per_turn], fallback_model

        return tools_discovered, primary_model

    async def execute(
        self,
        *,
        tool_path: str,
        arguments: dict[str, Any],
        tenant_id: str,
        conversation_id: str,
        profile_id: str,
    ) -> dict[str, Any]:
        clean = tool_path.strip("/")
        parts = [p for p in clean.split("/") if p]
        if len(parts) < 2:
            return {"error": f"Unknown tool path: {tool_path}"}

        bag_path = "/".join(parts[:-1])
        tool_name = parts[-1]
        tool = self._bags.get(bag_path, {}).get(tool_name)
        if tool is None:
            return {"error": f"Unknown tool path: {tool_path}"}

        self._markov.record(f"tool:{tool.path}")

        payload = {
            **arguments,
            "_tenant_id": tenant_id,
            "_conversation_id": conversation_id,
            "_profile_id": profile_id,
        }
        return await tool.handler(payload)


    async def _handle_python_exec(self, args: dict[str, Any]) -> dict[str, Any]:
        cmd = args.get("cmd") or ["python3", "-c", "print('hello')"]
        return await self._pool.run_task(
            task_id=str(uuid.uuid4()),
            tenant_id=args["_tenant_id"],
            profile_id=args["_profile_id"],
            cmd=cmd,
            timeout_sec=int(args.get("timeout_sec", 30)),
            env=args.get("env") or {},
            artifact_paths=args.get("artifact_paths") or [],
            dirty_on_nonzero=bool(args.get("dirty_on_nonzero", True)),
        )

    async def _handle_remember(self, args: dict[str, Any]) -> dict[str, Any]:
        text = str(args.get("text", "")).strip()
        if not text:
            return {"error": "text is required"}
        chunk = await self._memory.append_chunk(
            tenant_id=args["_tenant_id"],
            conversation_id=args["_conversation_id"],
            role="memory",
            content=text,
            cross_conversation=bool(args.get("cross_conversation", False)),
        )
        return {"stored": True, "chunk_id": chunk.chunk_id, "cross_conversation": chunk.cross_conversation}
