"""gRPC server for the Vision service.

python -m vision.server [--port 50051] [--model-dir models/vision] [--detector-dir models/segmenter]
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
from vision.sam_leaves import load_leaf_finder

log = logging.getLogger("vision.server")


def scores(top_k) -> list[vision_pb2.LabelScore]:  # noqa: ANN001
    return [vision_pb2.LabelScore(label=s.label, score=s.score) for s in top_k]


def to_proto(pred) -> vision_pb2.PredictResponse:  # noqa: ANN001
    w, h = pred.image_size or (0, 0)
    return vision_pb2.PredictResponse(
        label=pred.label,
        confidence=pred.confidence,
        top_k=scores(pred.top_k),
        is_ood=pred.is_ood,
        heatmap_png=pred.heatmap_png or b"",
        model_version=pred.model_version,
        leaves=[
            vision_pb2.LeafResult(
                x0=lf.box[0],
                y0=lf.box[1],
                x1=lf.box[2],
                y1=lf.box[3],
                detector_score=lf.detector_score,
                label=lf.label,
                confidence=lf.confidence,
                top_k=scores(lf.top_k),
                is_ood=lf.is_ood,
                also_present=lf.also_present,
            )  # fmt: skip
            for lf in pred.leaves
        ],
        image_width=w,
        image_height=h,
        also_present=pred.also_present,
    )


class VisionServicer(vision_pb2_grpc.VisionServiceServicer):
    def __init__(self, predictor: VisionPredictor) -> None:
        self.predictor = predictor

    def Predict(self, request, context):  # noqa: N802, ANN001, ANN201
        try:
            pred = self.predictor.predict(
                request.image, include_heatmap=request.include_heatmap, detect_leaves=request.detect_leaves
            )
        except InvalidImageError as exc:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(exc))
        return to_proto(pred)

    def Health(self, request, context):  # noqa: N802, ANN001, ANN201
        return vision_pb2.HealthResponse(status="ok", model_version=self.predictor.version)


def serve(
    port: int,
    model_dir: str,
    detector_dir: str = "models/segmenter",
    workers: int = 4,
    predictor: VisionPredictor | None = None,
) -> grpc.Server:
    predictor = predictor or VisionPredictor(model_dir, detector=load_leaf_finder(detector_dir))
    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=workers),
        options=[("grpc.max_receive_message_length", 12 * 1024 * 1024)],
    )
    vision_pb2_grpc.add_VisionServiceServicer_to_server(VisionServicer(predictor), server)
    server.add_insecure_port(f"[::]:{port}")
    server.start()
    log.info("vision gRPC server listening on :%s", port)
    return server


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Vision gRPC server")
    parser.add_argument("--port", type=int, default=int(os.getenv("VISION_GRPC_PORT", "50051")))
    parser.add_argument("--model-dir", default=os.getenv("VISION_MODEL_DIR", "models/vision"))
    parser.add_argument("--detector-dir", default=os.getenv("DETECTOR_MODEL_DIR", "models/segmenter"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    serve(args.port, args.model_dir, args.detector_dir).wait_for_termination()
    return 0


if __name__ == "__main__":
    sys.exit(main())
