from __future__ import annotations

from contextlib import asynccontextmanager
import json
import os
from typing import Any

from fastapi import FastAPI, HTTPException

from .clients import OutboundProxyClient, SandboxPoolClient
from .memory import MarkovLogger, MemoryStore
from .mock_context import build_mock_plan
from .schemas import ChatRequest, ChatResponse, RememberRequest
from .tools import ToolRegistry

POOL_URL = os.getenv("POOL_URL", "http://sandbox-pool:8080")
OUTBOUND_PROXY_URL = os.getenv("OUTBOUND_PROXY_URL", "http://outbound-proxy:8080")
DATABASE_URL = os.getenv("DATABASE_URL")
QDRANT_URL = os.getenv("QDRANT_URL", "http://vector-db:6333")
OLLAMA_URL = os.getenv("MA_URL", "http://host.docker.internal:9931/v1/chat/completions")
DEFAULT_LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
ENV = os.getenv("APP_ENV", "dev").strip().lower()


def _parse_bool_env(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


USE_OUTBOUND_PROXY = _parse_bool_env("USE_OUTBOUND_PROXY", default=True)


def _resolve_proxy_token(enabled: bool) -> str:
    token = os.getenv("OUTBOUND_PROXY_TOKEN", "").strip()
    if enabled and not token and ENV in {"prod", "production"}:
        raise RuntimeError(
            "OUTBOUND_PROXY_TOKEN must be set when USE_OUTBOUND_PROXY is enabled in prod"
        )
    return token

import re

def _strip_code_fences(text: str) -> str:
    cleaned = text.strip()
    match = re.fullmatch(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned, flags=re.IGNORECASE)
    return match.group(1).strip() if match else cleaned


from dataclasses import replace

def _extract_plan_from_proxy_response(payload: dict[str, Any], fallback_message: str) -> Any:
    """Parse a structured plan from outbound-proxy, with safe fallback to mock shape."""
    raw_content: Any = payload.get("content") or payload.get("output") or payload.get("text")

    if raw_content is None and isinstance(payload.get("choices"), list) and payload["choices"]:
        msg = payload["choices"][0].get("message") or {}
        raw_content = msg.get("content")

    if isinstance(raw_content, dict):
        data = raw_content
    elif isinstance(raw_content, str):
        try:
            data = json.loads(_strip_code_fences(raw_content))
        except json.JSONDecodeError:
            data = {}
    else:
        data = payload if isinstance(payload, dict) else {}

    mock_plan = build_mock_plan(fallback_message)
    pointer_paths = data.get("pointer_paths")
    tool_calls = data.get("tool_calls")
    assistant_prefix = data.get("assistant_prefix")

    if not isinstance(pointer_paths, list) or not pointer_paths:
        pointer_paths = mock_plan.pointer_paths
    if not isinstance(tool_calls, list):
        tool_calls = mock_plan.tool_calls
    if not isinstance(assistant_prefix, str) or not assistant_prefix.strip():
        assistant_prefix = mock_plan.assistant_prefix

    return replace(
        mock_plan,
        pointer_paths=pointer_paths,
        tool_calls=tool_calls,
        assistant_prefix=assistant_prefix,
    )



@asynccontextmanager
async def lifespan(app: FastAPI):
    proxy_enabled = USE_OUTBOUND_PROXY
    proxy_token = _resolve_proxy_token(proxy_enabled)

    memory = MemoryStore(dsn=DATABASE_URL or None, qdrant_url=QDRANT_URL)
    memory.init_postgres()
    markov = MarkovLogger()

    pool_client = SandboxPoolClient(
        base_url=POOL_URL,
        token=os.getenv("SANDBOX_API_TOKEN", "empty"),
    )
    outbound_client: OutboundProxyClient | None = None
    if proxy_enabled:
        outbound_client = OutboundProxyClient(
            base_url=OUTBOUND_PROXY_URL,
            token=proxy_token,
        )

    registry = ToolRegistry(
        pool_client=pool_client,
        memory_store=memory,
        markov=markov,
    )

    app.state.memory = memory
    app.state.markov = markov
    app.state.pool_client = pool_client
    app.state.outbound_client = outbound_client
    app.state.proxy_enabled = proxy_enabled
    app.state.registry = registry

    try:
        yield
    finally:
        if outbound_client is not None:
            await outbound_client.close()
        await pool_client.close()
        await memory.close()


app = FastAPI(title="agent", version="0.1.0", lifespan=lifespan)


@app.get("/healthz")
async def healthz() -> dict[str, Any]:
    return {
        "status": "ok",
        "outbound_proxy_enabled": bool(app.state.proxy_enabled),
    }


@app.post("/v1/remember")
async def remember(req: RememberRequest) -> dict[str, Any]:
    memory: MemoryStore = app.state.memory
    markov: MarkovLogger = app.state.markov
    markov.record("remember_endpoint")
    chunk = await memory.append_chunk(
        tenant_id=req.tenant_id,
        conversation_id=req.conversation_id,
        role="memory",
        content=req.text,
        cross_conversation=req.cross_conversation,
    )
    return {
        "chunk_id": chunk.chunk_id,
        "cross_conversation": chunk.cross_conversation,
        "created_at": chunk.created_at.isoformat(),
    }


@app.post("/v1/chat", response_model=ChatResponse)
async def chat(req: ChatRequest) -> ChatResponse:
    memory: MemoryStore = app.state.memory
    markov: MarkovLogger = app.state.markov
    registry: ToolRegistry = app.state.registry
    outbound_client: OutboundProxyClient | None = app.state.outbound_client
    proxy_enabled: bool = app.state.proxy_enabled

    await memory.append_chunk(
        tenant_id=req.tenant_id,
        conversation_id=req.conversation_id,
        role="user",
        content=req.message,
    )
    retrieved = await memory.retrieve_similar(
        tenant_id=req.tenant_id,
        conversation_id=req.conversation_id,
        query=req.message,
        limit=4,
    )

    if not proxy_enabled:
        # Zero AI intervention: pure deterministic mock planning.
        plan = build_mock_plan(req.message)
        ai_mode = "mock"
    else:
        if outbound_client is None:
            raise HTTPException(status_code=503, detail="Outbound proxy client unavailable")
        retrieved_chunks = [
            c if isinstance(c, str) else str(c.get("content", ""))
            for c in retrieved
        ]
        provider = (getattr(req, "provider", None) or DEFAULT_LLM_PROVIDER).strip().lower()
        target_url = OLLAMA_URL if provider == "ollama" else ""
        if not target_url:
            raise HTTPException(status_code=400, detail=f"No URL configured for provider: {provider}")

        proxy_resp = await outbound_client.complete_plan(
            tenant_id=req.tenant_id,
            provider=provider,
            url=target_url,
            model=req.model,
            fallback_model=req.fallback_model,
            message=req.message,
            retrieved_chunks=retrieved_chunks,
            available_paths=registry.list_pointer_paths(),
            max_tool_calls=req.max_tool_calls,
        )
        plan = _extract_plan_from_proxy_response(proxy_resp, req.message)
        ai_mode = "proxy"

    discovered = registry.discover_paths(plan.pointer_paths)
    selected_tools, model_used = registry.select_tools(
        [t.path for t in discovered.values()],
        primary_model=req.model if proxy_enabled else "mock",
        fallback_model=req.fallback_model if proxy_enabled else "mock",
    )

    executed: list[dict[str, Any]] = []
    for call in plan.tool_calls[: req.max_tool_calls]:
        if call.name not in {t.name for t in selected_tools}:
            continue
        outcome = await registry.execute(
            tool_path=call.path,
            arguments=call.arguments,
            tenant_id=req.tenant_id,
            conversation_id=req.conversation_id,
            profile_id=req.profile_id,
        )
        executed.append({"tool": call.path, "model": model_used, "result": outcome})

    reply = f"{plan.assistant_prefix} (executed {len(executed)} tool(s) via {model_used} [{ai_mode}])"
    await memory.append_chunk(
        tenant_id=req.tenant_id,
        conversation_id=req.conversation_id,
        role="assistant",
        content=reply,
    )

    return ChatResponse(
        conversation_id=req.conversation_id,
        reply=reply,
        tool_calls_executed=executed,
        retrieved_chunks=len(retrieved),
        markov_trace=markov.record("chat_complete"),
    )


@app.get("/v1/markov")
async def markov_stats() -> dict[str, Any]:
    markov: MarkovLogger = app.state.markov
    return {
        "recent": list(markov.history),
        "transitions": {k: dict(v) for k, v in markov.transitions.items()},
    }
