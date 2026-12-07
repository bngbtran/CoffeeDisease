"""Prometheus metrics exposed on GET /metrics."""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

REGISTRY = CollectorRegistry()

REQUESTS = Counter("coffeedoc_requests_total", "HTTP requests", ["endpoint", "status"], registry=REGISTRY)
LATENCY = Histogram(
    "coffeedoc_request_latency_seconds",
    "End-to-end latency",
    ["endpoint"],
    registry=REGISTRY,
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30),
)
PREDICTIONS = Counter(
    "coffeedoc_predictions_total", "Vision predictions by label", ["label"], registry=REGISTRY
)
CONFIDENCE = Histogram(
    "coffeedoc_prediction_confidence",
    "Calibrated confidence of the top class",
    registry=REGISTRY,
    buckets=(0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0),
)
OOD = Counter("coffeedoc_ood_total", "Images flagged out-of-distribution", registry=REGISTRY)
ROUTES = Counter("coffeedoc_advisory_routes_total", "Advisory routes", ["route"], registry=REGISTRY)
VIOLATIONS = Counter("coffeedoc_pesticide_violations_total", "Blocked pesticide mentions", registry=REGISTRY)
FEEDBACK = Counter("coffeedoc_feedback_total", "User feedback", ["score"], registry=REGISTRY)
HELPFUL_RATE = Gauge("coffeedoc_feedback_helpful_rate", "Share of positive feedback", registry=REGISTRY)
