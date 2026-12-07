"""Persistence: request log, conversation history and feedback (SQLAlchemy Core).

Works with SQLite locally and any Postgres in production; the recommended free host is Supabase
(see docs/deploy.md). Tables are created on startup; ``infra/supabase/schema.sql`` is the same schema
as SQL for running in the Supabase SQL editor.
"""

from __future__ import annotations

import json
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy import (
    Column,
    DateTime,
    Float,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    func,
    insert,
    select,
)
from sqlalchemy.engine import Engine
from sqlalchemy.pool import StaticPool

metadata = MetaData()

requests_table = Table(
    "requests",
    metadata,
    Column("trace_id", String(64), primary_key=True),
    Column("session_id", String(64), index=True),
    Column("endpoint", String(32)),
    Column("route", String(32)),
    Column("label", String(32)),
    Column("confidence", Float),
    Column("is_ood", Integer),
    Column("model_version", String(128)),
    Column("violations", Integer),
    Column("latency_ms", Float),
    Column("created_at", DateTime(timezone=True), index=True),
)

messages_table = Table(
    "messages",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("session_id", String(64), index=True, nullable=False),
    Column("trace_id", String(64), index=True),
    Column("role", String(16), nullable=False),  # user | assistant
    Column("content", Text, nullable=False),
    Column("payload", Text),  # JSON: prediction (without heatmap), citations, route, disclaimer
    Column("created_at", DateTime(timezone=True), index=True),
)

feedback_table = Table(
    "feedback",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("trace_id", String(64), index=True),
    Column("score", Integer),
    Column("comment", Text),
    Column("created_at", DateTime(timezone=True)),
)


def normalize_url(url: str) -> str:
    """Accept the URLs Supabase/Heroku print (postgres://, postgresql://) and use the psycopg 3 driver."""
    for prefix in ("postgres://", "postgresql://"):
        if url.startswith(prefix):
            return "postgresql+psycopg://" + url.removeprefix(prefix)
    return url


def make_engine(url: str) -> Engine:
    url = normalize_url(url)
    if url in ("sqlite://", "sqlite:///:memory:"):
        # one shared connection, otherwise every connection gets its own empty in-memory DB
        return create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
    if url.startswith("sqlite:///"):
        Path(url.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
        return create_engine(url)
    # Postgres. prepare_threshold=None: compatible with the Supabase transaction pooler (port 6543).
    return create_engine(
        url, pool_pre_ping=True, pool_size=5, max_overflow=5, connect_args={"prepare_threshold": None}
    )


def _aware(ts: datetime | None) -> datetime | None:
    if ts is not None and ts.tzinfo is None:  # SQLite drops the timezone
        return ts.replace(tzinfo=UTC)
    return ts


class Store:
    def __init__(self, url: str) -> None:
        self.engine = make_engine(url)
        self.backend = self.engine.dialect.name
        metadata.create_all(self.engine)

    # ------------------------------------------------------------------ writes
    def log_request(self, **row: object) -> None:
        row.setdefault("created_at", datetime.now(UTC))
        with self.engine.begin() as conn:
            conn.execute(insert(requests_table).values(**row))

    def log_turn(
        self, session_id: str, trace_id: str, question: str, answer: str, payload: dict[str, Any]
    ) -> None:
        """Store one exchange (user question + assistant answer) of a conversation."""
        now = datetime.now(UTC)
        rows = [
            {"role": "user", "content": question, "payload": None, "created_at": now},
            {
                "role": "assistant",
                "content": answer,
                "payload": json.dumps(payload, ensure_ascii=False),
                "created_at": now + timedelta(microseconds=1),
            },
        ]
        with self.engine.begin() as conn:
            conn.execute(
                insert(messages_table), [{"session_id": session_id, "trace_id": trace_id, **r} for r in rows]
            )

    def add_feedback(self, trace_id: str, score: int, comment: str | None) -> None:
        with self.engine.begin() as conn:
            conn.execute(
                insert(feedback_table).values(
                    trace_id=trace_id, score=score, comment=comment, created_at=datetime.now(UTC)
                )
            )

    # ------------------------------------------------------------------ reads
    def has_trace(self, trace_id: str) -> bool:
        with self.engine.connect() as conn:
            q = select(requests_table.c.trace_id).where(requests_table.c.trace_id == trace_id)
            return conn.execute(q).first() is not None

    def history(self, session_id: str, limit: int = 200) -> list[dict[str, Any]]:
        q = (
            select(messages_table)
            .where(messages_table.c.session_id == session_id)
            .order_by(messages_table.c.created_at, messages_table.c.id)
            .limit(limit)
        )
        with self.engine.connect() as conn:
            rows = conn.execute(q).mappings().all()
        out = []
        for r in rows:
            item = {
                "role": r["role"],
                "content": r["content"],
                "trace_id": r["trace_id"],
                "created_at": _aware(r["created_at"]).isoformat(),
            }
            if r["payload"]:
                item.update(json.loads(r["payload"]))
            out.append(item)
        return out

    def feedback_stats(self) -> dict[str, float]:
        with self.engine.connect() as conn:
            n, pos = conn.execute(
                select(func.count(), func.coalesce(func.sum(feedback_table.c.score), 0))
            ).one()
        return {"count": int(n), "helpful_rate": (float(pos) / n) if n else 0.0}

    def stats(self, days: int = 14) -> dict[str, Any]:
        """Dashboard aggregates over the last ``days`` days (computed in Python: portable, small data)."""
        since = datetime.now(UTC) - timedelta(days=days)
        with self.engine.connect() as conn:
            reqs = (
                conn.execute(select(requests_table).where(requests_table.c.created_at >= since))
                .mappings()
                .all()
            )
            fb = conn.execute(
                select(feedback_table.c.score, feedback_table.c.created_at).where(
                    feedback_table.c.created_at >= since
                )
            ).all()
            sessions = conn.execute(
                select(func.count(func.distinct(requests_table.c.session_id))).where(
                    requests_table.c.created_at >= since
                )
            ).scalar_one()
        diag = [r for r in reqs if r["endpoint"] == "diagnose"]
        lat = [r["latency_ms"] for r in reqs if r["latency_ms"] is not None]
        today = datetime.now(UTC).date()
        by_day = {
            (today - timedelta(days=i)).isoformat(): {"diagnose": 0, "chat": 0}
            for i in range(days - 1, -1, -1)
        }
        for r in reqs:
            d = _aware(r["created_at"]).date().isoformat()
            if d in by_day and r["endpoint"] in ("diagnose", "chat"):
                by_day[d][r["endpoint"]] += 1
        conf = [r["confidence"] for r in diag if r["confidence"] is not None]
        helpful = [s for s, _ in fb]
        return {
            "days": days,
            "backend": self.backend,
            "total_requests": len(reqs),
            "sessions": int(sessions),
            "diagnoses": len(diag),
            "chats": len(reqs) - len(diag),
            "by_label": dict(Counter(r["label"] for r in diag).most_common()),
            "by_route": dict(Counter(r["route"] for r in reqs if r["route"]).most_common()),
            "by_day": [{"date": d, **v} for d, v in by_day.items()],
            "unknown_rate": (sum(r["label"] == "unknown" for r in diag) / len(diag)) if diag else 0.0,
            "ood_rate": (sum(bool(r["is_ood"]) for r in diag) / len(diag)) if diag else 0.0,
            "mean_confidence": float(np.mean(conf)) if conf else None,
            "latency_ms": {
                "p50": float(np.percentile(lat, 50)) if lat else None,
                "p95": float(np.percentile(lat, 95)) if lat else None,
            },
            "violations": int(sum(r["violations"] or 0 for r in reqs)),
            "feedback": {
                "count": len(helpful),
                "helpful_rate": (sum(helpful) / len(helpful)) if helpful else None,
            },
        }

    def ping(self) -> bool:
        try:
            with self.engine.connect() as conn:
                conn.execute(select(1))
            return True
        except Exception:  # noqa: BLE001
            return False
