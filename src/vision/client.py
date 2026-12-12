"""Clients used by the API gateway: remote (gRPC) or in-process (no network, for local runs/tests)."""

from __future__ import annotations

from typing import Protocol

import grpc

from vision.schemas import DiseasePrediction, LabelScore, LeafPrediction


def clip01(x: float) -> float:
    return min(1.0, max(0.0, x))  # float32 round-off can exceed 1


def scores(top_k) -> list[LabelScore]:  # noqa: ANN001
    return [LabelScore(label=s.label, score=clip01(s.score)) for s in top_k]


class VisionUnavailableError(RuntimeError):
    """The Vision service could not be reached or timed out."""


class VisionClient(Protocol):
    def predict(
        self, image: bytes, include_heatmap: bool = True, detect_leaves: bool = False
    ) -> DiseasePrediction: ...

    def health(self) -> str: ...


class GrpcVisionClient:
    def __init__(self, address: str, timeout: float = 5.0) -> None:
        from vision.proto import vision_pb2_grpc

        self.timeout = timeout
        self.channel = grpc.insecure_channel(
            address, options=[("grpc.max_send_message_length", 12 * 1024 * 1024)]
        )
        self.stub = vision_pb2_grpc.VisionServiceStub(self.channel)

    def predict(
        self, image: bytes, include_heatmap: bool = True, detect_leaves: bool = False
    ) -> DiseasePrediction:
        from vision.proto import vision_pb2

        req = vision_pb2.PredictRequest(
            image=image, include_heatmap=include_heatmap, detect_leaves=detect_leaves
        )
        # leaf detection runs a second, much larger model: allow it more time
        timeout = self.timeout * 4 if detect_leaves else self.timeout
        try:
            r = self.stub.Predict(req, timeout=timeout)
        except grpc.RpcError as exc:
            if exc.code() == grpc.StatusCode.INVALID_ARGUMENT:
                from vision.inference import InvalidImageError

                raise InvalidImageError(exc.details()) from exc
            raise VisionUnavailableError(f"vision service error: {exc.code().name}") from exc
        return DiseasePrediction(
            label=r.label,
            confidence=r.confidence,
            top_k=scores(r.top_k),
            is_ood=r.is_ood,
            heatmap_png=r.heatmap_png or None,
            model_version=r.model_version,
            leaves=[
                LeafPrediction(
                    box=(lf.x0, lf.y0, lf.x1, lf.y1),
                    detector_score=clip01(lf.detector_score),
                    label=lf.label,
                    confidence=clip01(lf.confidence),
                    top_k=scores(lf.top_k),
                    is_ood=lf.is_ood,
                    also_present=list(lf.also_present),
                )  # fmt: skip
                for lf in r.leaves
            ],
            image_size=(r.image_width, r.image_height) if r.image_width else None,
            also_present=list(r.also_present),
        )

    def health(self) -> str:
        from vision.proto import vision_pb2

        try:
            return self.stub.Health(vision_pb2.HealthRequest(), timeout=self.timeout).status
        except grpc.RpcError:
            return "down"


class LocalVisionClient:
    """Runs the ONNX model in the same process."""

    def __init__(self, model_dir: str = "models/vision", detector_dir: str = "models/segmenter") -> None:
        from vision.inference import VisionPredictor
        from vision.sam_leaves import load_leaf_finder

        self.predictor = VisionPredictor(model_dir, detector=load_leaf_finder(detector_dir))

    def predict(
        self, image: bytes, include_heatmap: bool = True, detect_leaves: bool = False
    ) -> DiseasePrediction:
        return self.predictor.predict(image, include_heatmap, detect_leaves)

    def health(self) -> str:
        return "ok"
