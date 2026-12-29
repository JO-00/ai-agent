from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    conversation_id: str = Field(min_length=1, max_length=128)
    tenant_id: str = Field(min_length=1, max_length=128)
    message: str = Field(min_length=1, max_length=32_000)
    profile_id: str = Field(default="python-default", max_length=64)
    provider: Literal["openai", "gemini", "anthropic","ollama"] = "ollama"
    model: str = Field(default="gemini-2.5-flash", max_length=128)
    fallback_model: str = Field(default="gemini-2.5-flash-lite", max_length=128)
    max_tool_calls: int = Field(default=6, ge=1, le=20)


class ToolCallSpec(BaseModel):
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ChatResponse(BaseModel):
    conversation_id: str
    reply: str
    tool_calls_executed: list[dict[str, Any]] = Field(default_factory=list)
    retrieved_chunks: int = 0
    markov_trace: list[str] = Field(default_factory=list)


class RememberRequest(BaseModel):
    tenant_id: str = Field(min_length=1, max_length=128)
    conversation_id: str = Field(min_length=1, max_length=128)
    text: str = Field(min_length=1, max_length=8192)
    cross_conversation: bool = False


class MemoryChunk(BaseModel):
    chunk_id: str
    tenant_id: str
    conversation_id: str
    role: Literal["user", "assistant", "tool", "memory"]
    content: str
    created_at: datetime
    cross_conversation: bool = False
