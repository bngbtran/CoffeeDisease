"""gRPC server for the Vision service.

python -m vision.server [--port 50051] [--model-dir models/vision]
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from concurrent import futures

import grpc

from vision.inference import InvalidImageError, VisionPredictor
from vision.proto import vision_pb2, vision_pb2_grpc

log = logging.getLogger("vision.server")


def to_proto(pred) -> vision_pb2.PredictResponse:  # noqa: ANN001
    return vision_pb2.PredictResponse(
        label=pred.label,
        confidence=pred.confidence,
        top_k=[vision_pb2.LabelScore(label=s.label, score=s.score) for s in pred.top_k],
        is_ood=pred.is_ood,
        heatmap_png=pred.heatmap_png or b"",
        model_version=pred.model_version,
    )


class VisionServicer(vision_pb2_grpc.VisionServiceServicer):
    def __init__(self, predictor: VisionPredictor) -> None:
        self.predictor = predictor

    def Predict(self, request, context):  # noqa: N802, ANN001, ANN201
        try:
            pred = self.predictor.predict(request.image, include_heatmap=request.include_heatmap)
        except InvalidImageError as exc:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(exc))
        return to_proto(pred)

    def Health(self, request, context):  # noqa: N802, ANN001, ANN201
        return vision_pb2.HealthResponse(status="ok", model_version=self.predictor.version)


def serve(port: int, model_dir: str, workers: int = 4) -> grpc.Server:
    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=workers),
        options=[("grpc.max_receive_message_length", 12 * 1024 * 1024)],
    )
    vision_pb2_grpc.add_VisionServiceServicer_to_server(VisionServicer(VisionPredictor(model_dir)), server)
    server.add_insecure_port(f"[::]:{port}")
    server.start()
    log.info("vision gRPC server listening on :%s", port)
    return server


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Vision gRPC server")
    parser.add_argument("--port", type=int, default=int(os.getenv("VISION_GRPC_PORT", "50051")))
    parser.add_argument("--model-dir", default=os.getenv("VISION_MODEL_DIR", "models/vision"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    serve(args.port, args.model_dir).wait_for_termination()
    return 0


if __name__ == "__main__":
    sys.exit(main())
