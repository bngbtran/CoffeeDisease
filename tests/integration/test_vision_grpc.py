"""gRPC round trip with the real exported model. Skipped when models/vision has not been trained yet."""

import io
import socket
from pathlib import Path

import pytest
from PIL import Image

MODEL_DIR = Path(__file__).resolve().parents[2] / "models" / "vision"
pytestmark = pytest.mark.skipif(not (MODEL_DIR / "model.onnx").exists(), reason="no trained model")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class FakeDetector:
    """Two fixed leaf boxes, so the per-leaf path is tested without the large detector model."""

    def detect(self, img):
        from vision.detector import LeafBox

        w, h = img.size
        return [LeafBox(0, 0, w // 2, h, 0.5), LeafBox(w // 2, 0, w, h, 0.4)]


@pytest.fixture(scope="module")
def client():
    from vision.client import GrpcVisionClient
    from vision.inference import VisionPredictor
    from vision.server import serve

    port = free_port()
    server = serve(
        port, str(MODEL_DIR), workers=2, predictor=VisionPredictor(MODEL_DIR, detector=FakeDetector())
    )
    yield GrpcVisionClient(f"localhost:{port}", timeout=10)
    server.stop(0)


def leaf_png() -> bytes:
    dataset = MODEL_DIR.parents[1] / "dataset" / "test" / "rust"
    files = sorted(dataset.glob("*.jpg"))
    if files:
        return files[0].read_bytes()
    buf = io.BytesIO()
    Image.new("RGB", (224, 224), (40, 120, 40)).save(buf, "PNG")
    return buf.getvalue()


def test_health(client):
    assert client.health() == "ok"


def test_predict_round_trip(client):
    pred = client.predict(leaf_png(), include_heatmap=True)
    assert pred.label in {"healthy", "rust", "miner", "phoma", "cercospora", "unknown"}
    assert 0 <= pred.confidence <= 1
    assert len(pred.top_k) == 3
    assert pred.model_version
    if not pred.is_ood:
        assert pred.heatmap_png and pred.heatmap_png[:4] == b"\x89PNG"


def test_invalid_image_maps_to_error(client):
    from vision.inference import InvalidImageError

    with pytest.raises(InvalidImageError):
        client.predict(b"not an image")


def test_single_leaf_mode_by_default(client):
    pred = client.predict(leaf_png(), include_heatmap=False)
    assert pred.leaves == []
    assert pred.image_size and min(pred.image_size) > 0


def test_per_leaf_round_trip(client):
    pred = client.predict(leaf_png(), include_heatmap=True, detect_leaves=True)
    assert len(pred.leaves) == 2
    w, h = pred.image_size
    assert pred.leaves[0].box == (0, 0, w // 2, h)
    assert pred.leaves[1].box == (w // 2, 0, w, h)
    for leaf in pred.leaves:
        assert 0 <= leaf.confidence <= 1 and len(leaf.top_k) == 3
    # the overall result is one of the leaves (the most important one)
    assert any(
        leaf.label == pred.label and abs(leaf.confidence - pred.confidence) < 1e-5 for leaf in pred.leaves
    )
