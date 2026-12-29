from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import math
import os
import re
from typing import Any
import uuid

import httpx
import psycopg

from .schemas import MemoryChunk


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS conversation_chunks (
    chunk_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    conversation_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    cross_conversation BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_conv_chunks_lookup
    ON conversation_chunks (tenant_id, conversation_id, created_at DESC);
"""

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def relative_age(created_at: datetime, now: datetime | None = None) -> str:
    ref = now or datetime.now(timezone.utc)
    delta_sec = max(0, int((ref - created_at).total_seconds()))
    if delta_sec < 60:
        return f"{delta_sec}s ago"
    if delta_sec < 3600:
        return f"{delta_sec // 60}m ago"
    if delta_sec < 86400:
        return f"{delta_sec // 3600}h ago"
    return f"{delta_sec // 86400}d ago"


def _hashed_vector(text: str, dims: int = 128) -> list[float]:
    vec = [0.0] * dims
    tokens = _TOKEN_RE.findall(text.lower())
    if not tokens:
        return vec
    for tok in tokens:
        digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % dims
        sign = -1.0 if (digest[4] & 1) else 1.0
        vec[idx] += sign
    norm = math.sqrt(sum(x * x for x in vec))
    if norm > 0:
        vec = [x / norm for x in vec]
    return vec


@dataclass
class MarkovLogger:
    """Tracks state transitions (e.g. pointer -> bag -> sandbox_exec -> remember) without LLM calls."""

    transitions: dict[str, dict[str, int]] = field(
        default_factory=lambda: defaultdict(lambda: defaultdict(int))
    )
    history: deque[str] = field(default_factory=lambda: deque(maxlen=256))

    def record(self, state: str) -> list[str]:
        if self.history:
            prev = self.history[-1]
            self.transitions[prev][state] += 1
        self.history.append(state)
        return list(self.history)[-8:]

    def next_probabilities(self, state: str) -> dict[str, float]:
        counts = self.transitions.get(state, {})
        total = sum(counts.values())
        if total == 0:
            return {}
        return {nxt: cnt / total for nxt, cnt in counts.items()}


class MemoryStore:
    """Raw chunk storage + rolling window + relative timestamps + Qdrant similarity retrieval."""

    def __init__(
        self,
        *,
        dsn: str | None = None,
        qdrant_url: str | None = None,
        collection_name: str = "agent_chunks",
        rolling_window: int = 16, # meaning we only hand to the model the last N chunks
    ) -> None:
        self._dsn = dsn or os.getenv("DATABASE_URL")
        self._qdrant_url = (qdrant_url or os.getenv("QDRANT_URL")).rstrip("/")
        self._collection = collection_name
        self._rolling_window = rolling_window
        self._local_chunks: dict[tuple[str, str], deque[MemoryChunk]] = defaultdict(
            lambda: deque(maxlen=rolling_window * 4)
        )
        self._global_memories: list[MemoryChunk] = []
        self._http = httpx.AsyncClient(timeout=httpx.Timeout(10.0))
        self._qdrant_ready = False

    async def close(self) -> None:
        await self._http.aclose()

    def init_postgres(self) -> None:
        if not self._dsn:
            return
        with psycopg.connect(self._dsn, autocommit=True) as conn:
            conn.execute(SCHEMA_SQL)

    async def ensure_qdrant(self) -> None:
        if self._qdrant_ready:
            return
        try:
            resp = await self._http.put(
                f"{self._qdrant_url}/collections/{self._collection}",
                json={"vectors": {"size": 128, "distance": "Cosine"}},
            )
            if resp.status_code in (200, 409):
                self._qdrant_ready = True
        except httpx.HTTPError:
            pass

    async def append_chunk( # given a chunk of memory, store it in both postgres and qdrant
        self,
        *,
        tenant_id: str,
        conversation_id: str,
        role: str,
        content: str,
        cross_conversation: bool = False,
    ) -> MemoryChunk:
        chunk = MemoryChunk(
            chunk_id=str(uuid.uuid4()),
            tenant_id=tenant_id,
            conversation_id=conversation_id,
            role=role,  # type: ignore[arg-type]
            content=content,
            created_at=datetime.now(timezone.utc),
            cross_conversation=cross_conversation,
        )
        self._local_chunks[(tenant_id, conversation_id)].append(chunk)
        if cross_conversation:
            self._global_memories.append(chunk)

        if self._dsn:
            try:
                with psycopg.connect(self._dsn, autocommit=True) as conn:
                    conn.execute(
                        """
                        INSERT INTO conversation_chunks
                            (chunk_id, tenant_id, conversation_id, role, content, cross_conversation, created_at)
                        VALUES (%s, %s, %s, %s, %s, %s, %s)
                        """,
                        (
                            chunk.chunk_id,
                            chunk.tenant_id,
                            chunk.conversation_id,
                            chunk.role,
                            chunk.content,
                            chunk.cross_conversation,
                            chunk.created_at,
                        ),
                    )
            except Exception:
                pass

        await self.ensure_qdrant()
        if self._qdrant_ready:
            try:
                point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk.chunk_id))
                await self._http.put(
                    f"{self._qdrant_url}/collections/{self._collection}/points",
                    json={
                        "points": [
                            {
                                "id": point_id,
                                "vector": _hashed_vector(content),
                                "payload": {
                                    "tenant_id": tenant_id,
                                    "conversation_id": conversation_id,
                                    "role": role,
                                    "cross_conversation": cross_conversation,
                                    "content": content,
                                    "created_at": chunk.created_at.isoformat(),
                                },
                            }
                        ]
                    },
                )
            except httpx.HTTPError:
                pass

        return chunk

    def rolling_window_chunks(self, tenant_id: str, conversation_id: str) -> list[dict[str, Any]]: # returns last N chunks of a specific tenant,convo tuple
        buf = self._local_chunks[(tenant_id, conversation_id)]
        sliced = list(buf)[-self._rolling_window :]
        now = datetime.now(timezone.utc)
        return [
            {
                "role": c.role,
                "age": relative_age(c.created_at, now),
                "content": c.content,
            }
            for c in sliced
        ]

    async def retrieve_similar(
        self,
        *,
        tenant_id: str,
        conversation_id: str,
        query: str,
        limit: int = 4,
    ) -> list[dict[str, Any]]:
        await self.ensure_qdrant()
        now = datetime.now(timezone.utc)
        results: list[dict[str, Any]] = []

        if self._qdrant_ready:
            try:
                resp = await self._http.post(
                    f"{self._qdrant_url}/collections/{self._collection}/points/search",
                    json={
                        "vector": _hashed_vector(query),
                        "limit": limit * 2,
                        "with_payload": True,
                        "filter": {
                            "must": [{"key": "tenant_id", "match": {"value": tenant_id}}],
                        },
                    },
                )
                if resp.status_code == 200:
                    hits = resp.json().get("result", [])
                    for h in hits:
                        payload = h.get("payload") or {}
                        same_conv = payload.get("conversation_id") == conversation_id
                        is_global = bool(payload.get("cross_conversation"))
                        if not (same_conv or is_global):
                            continue
                        created = datetime.fromisoformat(payload["created_at"])
                        results.append(
                            {
                                "role": payload.get("role", "memory"),
                                "age": relative_age(created, now),
                                "score": round(float(h.get("score", 0.0)), 3),
                                "content": payload.get("content", ""),
                            }
                        )
                        if len(results) >= limit:
                            return results
            except Exception:
                pass

        # Fallback: in-memory lexical overlap over current conversation + cross-conversation memories
        q_tokens = set(_TOKEN_RE.findall(query.lower()))
        candidates = list(self._local_chunks[(tenant_id, conversation_id)]) + [
            m for m in self._global_memories if m.tenant_id == tenant_id
        ]
        scored: list[tuple[float, MemoryChunk]] = []
        for c in candidates:
            c_tokens = set(_TOKEN_RE.findall(c.content.lower()))
            if not q_tokens or not c_tokens:
                continue
            overlap = len(q_tokens & c_tokens) / len(q_tokens | c_tokens)
            if overlap > 0:
                scored.append((overlap, c))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        for score, c in scored[:limit]:
            results.append(
                {
                    "role": c.role,
                    "age": relative_age(c.created_at, now),
                    "score": round(score, 3),
                    "content": c.content,
                }
            )
        return results
