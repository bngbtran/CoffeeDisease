"""Clients used by the API gateway: remote (gRPC) or in-process (no network, for local runs/tests)."""

from __future__ import annotations

from typing import Protocol

import grpc

from vision.schemas import DiseasePrediction, LabelScore


class VisionUnavailableError(RuntimeError):
    """The Vision service could not be reached or timed out."""


class VisionClient(Protocol):
    def predict(self, image: bytes, include_heatmap: bool = True) -> DiseasePrediction: ...

    def health(self) -> str: ...


class GrpcVisionClient:
    def __init__(self, address: str, timeout: float = 5.0) -> None:
        from vision.proto import vision_pb2_grpc

        self.timeout = timeout
        self.channel = grpc.insecure_channel(
            address, options=[("grpc.max_send_message_length", 12 * 1024 * 1024)]
        )
        self.stub = vision_pb2_grpc.VisionServiceStub(self.channel)

    def predict(self, image: bytes, include_heatmap: bool = True) -> DiseasePrediction:
        from vision.proto import vision_pb2

        try:
            r = self.stub.Predict(
                vision_pb2.PredictRequest(image=image, include_heatmap=include_heatmap), timeout=self.timeout
            )
        except grpc.RpcError as exc:
            if exc.code() == grpc.StatusCode.INVALID_ARGUMENT:
                from vision.inference import InvalidImageError

                raise InvalidImageError(exc.details()) from exc
            raise VisionUnavailableError(f"vision service error: {exc.code().name}") from exc
        return DiseasePrediction(
            label=r.label,
            confidence=r.confidence,
            top_k=[LabelScore(label=s.label, score=min(1.0, max(0.0, s.score))) for s in r.top_k],
            is_ood=r.is_ood,
            heatmap_png=r.heatmap_png or None,
            model_version=r.model_version,
        )

    def health(self) -> str:
        from vision.proto import vision_pb2

        try:
            return self.stub.Health(vision_pb2.HealthRequest(), timeout=self.timeout).status
        except grpc.RpcError:
            return "down"


class LocalVisionClient:
    """Runs the ONNX model in the same process."""

    def __init__(self, model_dir: str = "models/vision") -> None:
        from vision.inference import VisionPredictor

        self.predictor = VisionPredictor(model_dir)

    def predict(self, image: bytes, include_heatmap: bool = True) -> DiseasePrediction:
        return self.predictor.predict(image, include_heatmap)

    def health(self) -> str:
        return "ok"
