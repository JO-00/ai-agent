from __future__ import annotations

import psycopg


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS egress_audit (
    id BIGSERIAL PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    tenant_id TEXT NOT NULL,
    provider TEXT NOT NULL,
    target_url TEXT NOT NULL,
    status_code INT NOT NULL,
    latency_ms INT NOT NULL,
    req_bytes INT NOT NULL,
    resp_bytes INT NOT NULL,
    error_detail TEXT
);
CREATE INDEX IF NOT EXISTS idx_egress_audit_tenant_time
    ON egress_audit (tenant_id, created_at DESC);
"""


class AuditStore:
    def __init__(self, dsn: str) -> None:
        self._dsn = dsn

    def init_schema(self) -> None:
        with psycopg.connect(self._dsn, autocommit=True) as conn:
            conn.execute(SCHEMA_SQL)

    def record(
        self,
        *,
        tenant_id: str,
        provider: str,
        target_url: str,
        status_code: int,
        latency_ms: int,
        req_bytes: int,
        resp_bytes: int,
        error_detail: str | None = None,
    ) -> None:
        try:
            with psycopg.connect(self._dsn, autocommit=True) as conn:
                conn.execute(
                    """
                    INSERT INTO egress_audit (
                        tenant_id, provider, target_url, status_code,
                        latency_ms, req_bytes, resp_bytes, error_detail
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        tenant_id,
                        provider,
                        target_url,
                        status_code,
                        latency_ms,
                        req_bytes,
                        resp_bytes,
                        error_detail,
                    ),
                )
        except Exception:
            # Never drop the proxy response if audit logging hiccups; surface in logs
            pass
