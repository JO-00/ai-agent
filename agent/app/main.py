from __future__ import annotations

from contextlib import asynccontextmanager
import os
from typing import Any

from fastapi import FastAPI, HTTPException

from .clients import OutboundProxyClient, SandboxPoolClient
from .memory import MarkovLogger, MemoryStore
from .mock_context import build_mock_plan
from .schemas import ChatRequest, ChatResponse, RememberRequest
from .tools import ToolRegistry

POOL_URL = os.getenv("POOL_URL", "http://sandbox-pool:8080")
OUTBOUND_PROXY_URL = os.getenv("OUTBOUND_PROXY_URL", "http://outbound-proxy:8081")
DATABASE_URL = os.getenv("DATABASE_URL", "")
QDRANT_URL = os.getenv("QDRANT_URL", "http://vector-db:6333")


@asynccontextmanager
async def lifespan(app: FastAPI):
    memory = MemoryStore(dsn=DATABASE_URL or None, qdrant_url=QDRANT_URL)
    memory.init_postgres()
    markov = MarkovLogger()

    pool_client = SandboxPoolClient(
        base_url=POOL_URL,
        token=os.getenv("SANDBOX_API_TOKEN", ""),
    )
    outbound_client = OutboundProxyClient(
        base_url=OUTBOUND_PROXY_URL,
        token=os.getenv("OUTBOUND_PROXY_TOKEN", ""),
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
    app.state.registry = registry

    try:
        yield
    finally:
        await pool_client.close()
        await outbound_client.close()
        await memory.close()


app = FastAPI(title="agent", version="0.1.0", lifespan=lifespan)


@app.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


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

    plan = build_mock_plan(req.message)
    discovered = registry.discover_paths(plan.pointer_paths)
    selected_tools, model_used = registry.select_tools(
        [t["path"] for t in discovered["tools"]],
        primary_model=req.model,
        fallback_model=req.fallback_model,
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

    reply = f"{plan.assistant_prefix} (executed {len(executed)} tool(s) via {model_used})"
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
