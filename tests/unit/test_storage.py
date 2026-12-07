from api.storage import Store, normalize_url


def test_normalize_url_for_supabase():
    url = "postgresql://postgres.abc:pw@aws-0-ap-southeast-1.pooler.supabase.com:6543/postgres"
    assert normalize_url(url).startswith("postgresql+psycopg://postgres.abc")
    assert normalize_url("postgres://u:p@h/db") == "postgresql+psycopg://u:p@h/db"
    assert normalize_url("sqlite:///data/x.db") == "sqlite:///data/x.db"


def test_sqlite_file_store(tmp_path):
    s = Store(f"sqlite:///{tmp_path}/sub/x.db")
    s.log_request(
        trace_id="t1", session_id="s1", endpoint="chat", route="general", violations=0, latency_ms=5.0
    )
    s.log_turn("s1", "t1", "hỏi", "đáp", {"route": "general", "citations": []})
    assert s.has_trace("t1") and not s.has_trace("t2")
    assert [m["role"] for m in s.history("s1")] == ["user", "assistant"]
    s.add_feedback("t1", 0, "chưa rõ")
    assert s.feedback_stats() == {"count": 1, "helpful_rate": 0.0}
    st = s.stats(3)
    assert st["chats"] == 1 and st["latency_ms"]["p50"] == 5.0 and st["backend"] == "sqlite"


def test_postgres_store_when_configured():
    """Runs against a real Postgres/Supabase when TEST_DATABASE_URL is set, e.g. postgresql://postgres@localhost/db."""
    import os
    import uuid

    import pytest

    url = os.getenv("TEST_DATABASE_URL")
    if not url:
        pytest.skip("TEST_DATABASE_URL not set")
    s = Store(url)
    assert s.backend == "postgresql" and s.ping()
    sid, tid = uuid.uuid4().hex, uuid.uuid4().hex
    s.log_request(trace_id=tid, session_id=sid, endpoint="diagnose", route="treatment", label="rust",
                  confidence=0.9, is_ood=0, violations=1, latency_ms=12.0)  # fmt: skip
    s.log_turn(sid, tid, "(ảnh lá)", "Gỉ sắt", {"route": "treatment", "prediction": {"label": "rust"}})
    s.add_feedback(tid, 1, None)
    assert s.has_trace(tid)
    hist = s.history(sid)
    assert [m["role"] for m in hist] == ["user", "assistant"] and hist[1]["prediction"]["label"] == "rust"
    st = s.stats(1)
    assert st["diagnoses"] >= 1 and st["by_label"].get("rust", 0) >= 1
