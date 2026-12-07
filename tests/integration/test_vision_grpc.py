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


@pytest.fixture(scope="module")
def client():
    from vision.client import GrpcVisionClient
    from vision.server import serve

    port = free_port()
    server = serve(port, str(MODEL_DIR), workers=2)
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
