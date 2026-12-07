"""API gateway with a fake vision client (no model needed)."""

import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from api.main import create_app
from api.settings import Settings
from vision.client import VisionUnavailableError
from vision.inference import InvalidImageError, load_image
from vision.schemas import DiseasePrediction, LabelScore, LeafPrediction


class FakeVision:
    def __init__(self, label="rust", conf=0.92, ood=False, down=False, leaves=()):
        self.label, self.conf, self.ood, self.down, self.leaves = label, conf, ood, down, list(leaves)
        self.calls = []

    def predict(self, data, include_heatmap=True, detect_leaves=False):
        self.calls.append({"detect_leaves": detect_leaves})
        if self.down:
            raise VisionUnavailableError("down")
        load_image(data)  # raises InvalidImageError for garbage
        return DiseasePrediction(
            leaves=self.leaves if detect_leaves else [],
            image_size=(64, 64),
            label=self.label,
            confidence=self.conf,
            is_ood=self.ood,
            heatmap_png=b"\x89PNG" if include_heatmap else None,
            top_k=[LabelScore(label="rust", score=self.conf), LabelScore(label="phoma", score=0.05)],
            model_version="fake-1",
        )

    def health(self):
        return "down" if self.down else "ok"


def jpeg():
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (20, 140, 40)).save(buf, "JPEG")
    return buf.getvalue()


def make_client(**kw):
    settings = Settings(database_url="sqlite://", max_upload_mb=1)
    return TestClient(create_app(settings=settings, vision=FakeVision(**kw)))


@pytest.fixture(scope="module")
def client():
    return make_client()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["components"]["vision"] == "ok"


def test_chat_and_feedback(client):
    r = client.post("/chat", json={"question": "Gỉ sắt phun thuốc gì?"})
    assert r.status_code == 200
    body = r.json()
    assert body["route"] == "treatment" and body["citations"]
    assert client.post("/feedback", json={"trace_id": body["trace_id"], "score": 1}).status_code == 204
    assert client.post("/feedback", json={"trace_id": "missing", "score": 0}).status_code == 404


def test_chat_session_memory(client):
    r1 = client.post("/chat", json={"question": "Lá bị gỉ sắt"}).json()
    r2 = client.post("/chat", json={"question": "phun thuốc gì?", "session_id": r1["session_id"]}).json()
    assert r2["session_id"] == r1["session_id"]
    assert r2["route"] == "treatment"


def test_diagnose_ok(client):
    r = client.post("/diagnose", files={"image": ("leaf.jpg", jpeg(), "image/jpeg")}, data={"question": ""})
    assert r.status_code == 200
    body = r.json()
    assert body["prediction"]["label"] == "rust"
    assert body["prediction"]["label_vi"]
    assert body["prediction"]["heatmap_png"]
    assert body["citations"]


def test_diagnose_rejects_bad_type(client):
    r = client.post("/diagnose", files={"image": ("a.txt", b"hello world", "text/plain")})
    assert r.status_code == 415


def test_diagnose_rejects_large(client):
    big = b"\xff\xd8\xff" + b"0" * (1024 * 1024 + 10)
    assert client.post("/diagnose", files={"image": ("a.jpg", big, "image/jpeg")}).status_code == 413


def test_diagnose_invalid_image(client):
    bad = b"\xff\xd8\xff" + b"garbage" * 10
    assert client.post("/diagnose", files={"image": ("a.jpg", bad, "image/jpeg")}).status_code == 422


def test_diagnose_vision_down():
    c = make_client(down=True)
    r = c.post("/diagnose", files={"image": ("leaf.jpg", jpeg(), "image/jpeg")})
    assert r.status_code == 503


def test_metrics_exposed(client):
    client.post("/chat", json={"question": "Đốm mắt cua là gì?"})
    text = client.get("/metrics").text
    assert "coffeedoc" in text


def test_invalid_image_error_is_exported():
    assert issubclass(InvalidImageError, Exception)


def test_history_persists_conversation():
    c = make_client()
    r1 = c.post(
        "/diagnose", files={"image": ("leaf.jpg", jpeg(), "image/jpeg")}, data={"question": ""}
    ).json()
    c.post("/chat", json={"question": "phun thuốc gì?", "session_id": r1["session_id"]})
    msgs = c.get(f"/history/{r1['session_id']}").json()["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant", "user", "assistant"]
    assert msgs[0]["content"] == "(ảnh lá)"
    assert msgs[1]["prediction"]["label"] == "rust"
    assert msgs[1]["prediction"]["heatmap_png"] is None  # never stored
    assert msgs[3]["route"] == "treatment" and msgs[3]["citations"]
    assert c.get("/history/unknown-session").json()["messages"] == []


def test_stats_dashboard():
    c = make_client()
    r = c.post("/diagnose", files={"image": ("leaf.jpg", jpeg(), "image/jpeg")}).json()
    c.post("/chat", json={"question": "Giá cà phê hôm nay?"})
    c.post("/feedback", json={"trace_id": r["trace_id"], "score": 1})
    s = c.get("/stats?days=7").json()
    assert s["diagnoses"] == 1 and s["chats"] == 1 and s["sessions"] == 2
    assert s["by_label"] == {"rust": 1}
    assert "out_of_scope" in s["by_route"]
    assert len(s["by_day"]) == 7 and s["by_day"][-1]["diagnose"] == 1
    assert s["feedback"] == {"count": 1, "helpful_rate": 1.0}


def test_stats_admin_token():
    settings = Settings(database_url="sqlite://", admin_token="secret")
    c = TestClient(create_app(settings=settings, vision=FakeVision()))
    assert c.get("/stats").status_code == 401
    assert c.get("/stats", headers={"X-Admin-Token": "secret"}).status_code == 200


def test_rate_limit_per_client_ip():
    settings = Settings(database_url="sqlite://", rate_limit_per_minute=2)
    c = TestClient(create_app(settings=settings, vision=FakeVision()))
    a = {"X-Forwarded-For": "1.1.1.1"}
    assert c.post("/chat", json={"question": "Gỉ sắt là gì?"}, headers=a).status_code == 200
    assert c.post("/chat", json={"question": "Gỉ sắt là gì?"}, headers=a).status_code == 200
    assert c.post("/chat", json={"question": "Gỉ sắt là gì?"}, headers=a).status_code == 429
    other = {"X-Forwarded-For": "2.2.2.2"}  # another user is not affected
    assert c.post("/chat", json={"question": "Gỉ sắt là gì?"}, headers=other).status_code == 200


def test_model_download_when_missing(tmp_path):
    import threading
    from functools import partial
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

    from api.main import ensure_model

    src = tmp_path / "release"
    src.mkdir()
    (src / "model.onnx").write_bytes(b"onnx-bytes")
    (src / "model_meta.json").write_text("{}")
    handler = partial(SimpleHTTPRequestHandler, directory=str(src))
    handler.log_message = lambda *a, **k: None
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        dest = tmp_path / "models"
        ensure_model(str(dest), f"http://127.0.0.1:{srv.server_address[1]}/")
        assert (dest / "model.onnx").read_bytes() == b"onnx-bytes"
        assert (dest / "model_meta.json").exists()
    finally:
        srv.shutdown()


def fake_leaf(label, conf, box):
    return LeafPrediction(
        box=box, detector_score=0.4, label=label, confidence=conf,
        top_k=[LabelScore(label=label, score=conf)], is_ood=False,
    )  # fmt: skip


def test_diagnose_multi_leaf():
    leaves = [fake_leaf("healthy", 0.9, (0, 0, 30, 64)), fake_leaf("rust", 0.92, (32, 0, 64, 40)),
              fake_leaf("phoma", 0.8, (32, 40, 64, 64))]  # fmt: skip
    vision = FakeVision(leaves=leaves)
    c = TestClient(create_app(settings=Settings(database_url="sqlite://"), vision=vision))
    r = c.post("/diagnose", files={"image": ("leaf.jpg", jpeg(), "image/jpeg")})
    assert r.status_code == 200
    p = r.json()["prediction"]
    assert vision.calls[-1]["detect_leaves"] is True  # on by default
    assert [lf["index"] for lf in p["leaves"]] == [1, 2, 3]
    assert p["leaves"][1]["box"] == [32, 0, 64, 40]
    assert p["leaves"][1]["label_vi"] and (p["image_width"], p["image_height"]) == (64, 64)
    answer = r.json()["answer"]
    assert "3 lá" in answer and "lá 2" in answer
    assert "Phoma" in answer  # the second disease is named so the user can ask about it

    r = c.post(
        "/diagnose", files={"image": ("leaf.jpg", jpeg(), "image/jpeg")}, data={"detect_leaves": "false"}
    )
    assert r.json()["prediction"]["leaves"] == []
    assert vision.calls[-1]["detect_leaves"] is False
