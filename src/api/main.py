"""CoffeeDoc API gateway.

    uvicorn api.main:app --app-dir src --port 8000

The web UI (ui/static) is served at ``/``; the OpenAPI docs at ``/docs``.
"""

from __future__ import annotations

import base64
import logging
import time
import uuid
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from advisory.graph import LABEL_VI, Advisor
from advisory.llm import llm_from_env
from api import metrics as m
from api.schemas import (
    AdvisoryResponse,
    ChatRequest,
    DiagnoseResponse,
    FeedbackRequest,
    HealthResponse,
    LeafOut,
    PredictionOut,
)
from api.settings import Settings, get_settings
from api.storage import Store
from vision.client import GrpcVisionClient, LocalVisionClient, VisionClient, VisionUnavailableError
from vision.detector import DETECTOR_FILES
from vision.inference import InvalidImageError
from vision.schemas import DiseasePrediction

log = logging.getLogger("api")
API_VERSION = "0.2.0"
UI_DIR = Path(__file__).resolve().parents[2] / "ui" / "static"
JPEG_MAGIC, PNG_MAGIC = b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n"


class ApiError(HTTPException):
    def __init__(self, status: int, code: str, message: str, trace_id: str | None = None) -> None:
        super().__init__(status_code=status, detail={"code": code, "message": message, "trace_id": trace_id})


class RateLimiter:
    def __init__(self, per_minute: int) -> None:
        self.per_minute = per_minute
        self.hits: dict[str, deque[float]] = defaultdict(deque)

    def check(self, key: str) -> None:
        now = time.monotonic()
        q = self.hits[key]
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= self.per_minute:
            raise ApiError(429, "rate_limited", "Bạn hỏi hơi nhanh, vui lòng thử lại sau ít phút.")
        q.append(now)


MODEL_FILES = ("model_meta.json", "model.onnx")


def ensure_model(model_dir: str, base_url: str, files: tuple[str, ...] = MODEL_FILES) -> None:
    """Download the exported model once if it is not on disk (hosting from git: models/ is ignored)."""
    target = Path(model_dir)
    if not base_url or all((target / f).exists() for f in files):
        return
    import httpx

    target.mkdir(parents=True, exist_ok=True)
    for name in files:
        with httpx.stream("GET", f"{base_url.rstrip('/')}/{name}", follow_redirects=True, timeout=120) as r:
            r.raise_for_status()
            tmp = target / f"{name}.part"
            with tmp.open("wb") as fh:
                for chunk in r.iter_bytes():
                    fh.write(chunk)
            tmp.replace(target / name)


def client_key(request: Request) -> str:
    """Rate-limit key: the client IP (first X-Forwarded-For hop behind a proxy such as Render/Fly)."""
    fwd = request.headers.get("x-forwarded-for")
    if fwd:
        return fwd.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def build_vision_client(settings: Settings) -> VisionClient:
    if settings.vision_grpc_addr:
        return GrpcVisionClient(settings.vision_grpc_addr, settings.vision_timeout)
    ensure_model(settings.vision_model_dir, settings.vision_model_url)
    try:
        ensure_model(settings.detector_model_dir, settings.detector_model_url, DETECTOR_FILES)
    except Exception:  # noqa: BLE001 - the detector is optional; fall back to one-leaf mode
        log.exception("leaf detector download failed; multi-leaf detection disabled")
    return LocalVisionClient(settings.vision_model_dir, settings.detector_model_dir)


def prediction_out(pred: DiseasePrediction) -> PredictionOut:
    return PredictionOut(
        label=pred.label,
        label_vi=LABEL_VI.get(pred.label, pred.label),
        confidence=pred.confidence,
        top_k=pred.top_k,
        is_ood=pred.is_ood,
        also_present=pred.also_present,
        heatmap_png=base64.b64encode(pred.heatmap_png).decode() if pred.heatmap_png else None,
        model_version=pred.model_version,
        leaves=[
            LeafOut(
                index=i,
                box=lf.box,
                label=lf.label,
                label_vi=LABEL_VI.get(lf.label, lf.label),
                confidence=lf.confidence,
                top_k=lf.top_k,
                is_ood=lf.is_ood,
                also_present=lf.also_present,
            )  # fmt: skip
            for i, lf in enumerate(pred.leaves, start=1)
        ],
        image_width=pred.image_size[0] if pred.image_size else None,
        image_height=pred.image_size[1] if pred.image_size else None,
    )


def create_app(
    settings: Settings | None = None,
    vision: VisionClient | None = None,
    advisor: Advisor | None = None,
    store: Store | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    app = FastAPI(
        title="CoffeeDoc API",
        version=API_VERSION,
        description="Chẩn đoán bệnh lá cà phê + tư vấn tiếng Việt có trích nguồn",
    )
    state: dict[str, Any] = {
        "vision": vision,
        "advisor": advisor,
        "store": store or Store(settings.database_url),
    }
    limiter = RateLimiter(settings.rate_limit_per_minute)

    def get_vision() -> VisionClient:
        if state["vision"] is None:
            try:
                state["vision"] = build_vision_client(settings)
            except Exception as exc:  # noqa: BLE001 - missing model, failed download, bad file
                raise ApiError(503, "vision_unavailable", "Chưa có model chẩn đoán ảnh.") from exc
        return state["vision"]

    def get_advisor() -> Advisor:
        if state["advisor"] is None:
            state["advisor"] = Advisor(
                settings.kb_dir, settings.pesticides_csv, settings.prompts_path, llm=llm_from_env()
            )
        return state["advisor"]

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException) -> JSONResponse:  # noqa: ARG001
        detail = exc.detail if isinstance(exc.detail, dict) else {"code": "error", "message": str(exc.detail)}
        return JSONResponse(status_code=exc.status_code, content=detail)

    @app.middleware("http")
    async def observe(request: Request, call_next):  # noqa: ANN001, ANN202
        start = time.perf_counter()
        response = await call_next(request)
        path = request.url.path
        if path in ("/diagnose", "/chat", "/feedback"):
            m.REQUESTS.labels(path, str(response.status_code)).inc()
            m.LATENCY.labels(path).observe(time.perf_counter() - start)
        return response

    def save_turn(question: str, resp: AdvisoryResponse) -> None:
        payload = resp.model_dump(exclude={"session_id", "trace_id", "answer"})
        if payload.get("prediction"):
            payload["prediction"]["heatmap_png"] = None  # images/heatmaps are never stored
        state["store"].log_turn(resp.session_id, resp.trace_id, question, resp.answer, payload)

    def record_advice(result: Any) -> None:  # noqa: ANN401
        m.ROUTES.labels(result.route).inc()
        if result.violations:
            m.VIOLATIONS.inc(len(result.violations))

    @app.post("/diagnose", response_model=DiagnoseResponse, tags=["inference"])
    async def diagnose(
        request: Request,
        image: UploadFile = File(...),  # noqa: B008
        question: str = Form(""),
        session_id: str | None = Form(None),
        include_heatmap: bool = Form(True),
        detect_leaves: bool = Form(True),
    ) -> DiagnoseResponse:
        start = time.perf_counter()
        limiter.check(client_key(request))
        data = await image.read()
        if len(data) > settings.max_upload_mb * 1024 * 1024:
            raise ApiError(413, "image_too_large", f"Ảnh vượt quá {settings.max_upload_mb:.0f} MB.")
        if not (data.startswith(JPEG_MAGIC) or data.startswith(PNG_MAGIC)):
            raise ApiError(415, "unsupported_media", "Chỉ hỗ trợ ảnh JPEG hoặc PNG.")
        if len(question) > 1000:
            raise ApiError(422, "question_too_long", "Câu hỏi tối đa 1000 ký tự.")
        try:
            pred = get_vision().predict(data, include_heatmap=include_heatmap, detect_leaves=detect_leaves)
        except InvalidImageError as exc:
            raise ApiError(422, "invalid_image", "Không đọc được ảnh, vui lòng chụp lại.") from exc
        except VisionUnavailableError as exc:
            raise ApiError(
                503, "vision_unavailable", "Dịch vụ chẩn đoán ảnh tạm thời không phản hồi."
            ) from exc
        for leaf in pred.leaves or [pred]:
            m.PREDICTIONS.labels(leaf.label).inc()
        m.CONFIDENCE.observe(pred.confidence)
        if pred.is_ood:
            m.OOD.inc()
        result = get_advisor().ask(
            question, session_id, vision_result=pred.model_dump(exclude={"heatmap_png"})
        )
        record_advice(result)
        state["store"].log_request(
            trace_id=result.trace_id,
            session_id=result.session_id,
            endpoint="diagnose",
            route=result.route,
            label=pred.label,
            confidence=pred.confidence,
            is_ood=int(pred.is_ood),
            model_version=pred.model_version,
            violations=len(result.violations),
            latency_ms=(time.perf_counter() - start) * 1000,
        )
        resp = DiagnoseResponse(
            session_id=result.session_id,
            trace_id=result.trace_id,
            route=result.route,
            answer=result.answer,
            citations=result.citations,
            violations=result.violations,
            needs_clarification=result.needs_clarification,
            disclaimer=result.disclaimer,
            prediction=prediction_out(pred),
        )
        save_turn(question or "(ảnh lá)", resp)
        return resp

    @app.post("/chat", response_model=AdvisoryResponse, tags=["inference"])
    def chat(req: ChatRequest, request: Request) -> AdvisoryResponse:
        start = time.perf_counter()
        limiter.check(client_key(request))
        result = get_advisor().ask(req.question, req.session_id)
        record_advice(result)
        state["store"].log_request(
            trace_id=result.trace_id,
            session_id=result.session_id,
            endpoint="chat",
            route=result.route,
            violations=len(result.violations),
            latency_ms=(time.perf_counter() - start) * 1000,
        )
        resp = AdvisoryResponse(
            session_id=result.session_id,
            trace_id=result.trace_id,
            route=result.route,
            answer=result.answer,
            citations=result.citations,
            violations=result.violations,
            needs_clarification=result.needs_clarification,
            disclaimer=result.disclaimer,
        )
        save_turn(req.question, resp)
        return resp

    @app.post("/feedback", status_code=204, tags=["feedback"])
    def feedback(req: FeedbackRequest) -> Response:
        store: Store = state["store"]
        if not store.has_trace(req.trace_id):
            raise ApiError(404, "trace_not_found", "Không tìm thấy câu trả lời tương ứng.", req.trace_id)
        store.add_feedback(req.trace_id, req.score, req.comment)
        m.FEEDBACK.labels(str(req.score)).inc()
        m.HELPFUL_RATE.set(store.feedback_stats()["helpful_rate"])
        return Response(status_code=204)

    @app.get("/health", response_model=HealthResponse, tags=["ops"])
    def health() -> JSONResponse:
        comps: dict[str, str] = {}
        try:
            comps["vision"] = "ok" if get_vision().health() == "ok" else "down"
        except HTTPException:
            comps["vision"] = "down"
        try:
            get_advisor()
            comps["advisory"] = comps["vector_db"] = "ok"
        except Exception:  # noqa: BLE001
            comps["advisory"] = comps["vector_db"] = "down"
        comps["llm"] = (
            "ok" if (state["advisor"] and state["advisor"].llm) else "degraded"
        )  # extractive fallback
        comps["database"] = "ok" if state["store"].ping() else "down"
        required = ("vision", "advisory", "database")
        status = (
            "down"
            if any(comps[c] == "down" for c in required)
            else ("degraded" if "degraded" in comps.values() else "ok")
        )
        body = HealthResponse(status=status, components=comps, version=API_VERSION)
        return JSONResponse(status_code=503 if status == "down" else 200, content=body.model_dump())

    @app.get("/history/{session_id}", tags=["history"])
    def history(session_id: str) -> dict[str, Any]:
        """Conversation of one session (the session id is the access key; ids are random UUIDs)."""
        return {"session_id": session_id, "messages": state["store"].history(session_id)}

    @app.get("/knowledge", tags=["knowledge"])
    def knowledge() -> dict[str, Any]:
        """Knowledge-base documents grouped by document, for the disease library page."""
        docs: dict[str, dict[str, Any]] = {}
        for c in get_advisor().chunk_by_id.values():
            d = docs.setdefault(
                c.doc_id,
                {"doc_id": c.doc_id, "title": c.title, "disease": c.disease, "status": c.status,
                 "source": c.source, "url": c.url, "sections": []},
            )  # fmt: skip
            d["sections"].append({"section": c.section, "text": c.text})
        return {"documents": list(docs.values())}

    @app.get("/stats", tags=["ops"])
    def stats(
        days: int = Query(14, ge=1, le=90),
        x_admin_token: str | None = Header(None),
    ) -> dict[str, Any]:
        """Aggregated usage for the dashboard. Requires X-Admin-Token when ADMIN_TOKEN is set."""
        if settings.admin_token and x_admin_token != settings.admin_token:
            raise ApiError(401, "unauthorized", "Cần mã quản trị (X-Admin-Token).")
        return state["store"].stats(days)

    @app.get("/metrics", tags=["ops"])
    def metrics() -> Response:
        return Response(generate_latest(m.REGISTRY), media_type=CONTENT_TYPE_LATEST)

    @app.get("/session", tags=["ops"], include_in_schema=False)
    def new_session() -> dict[str, str]:
        return {"session_id": uuid.uuid4().hex}

    if UI_DIR.exists():
        app.mount("/static", StaticFiles(directory=UI_DIR), name="static")

        @app.get("/", include_in_schema=False)
        def index() -> FileResponse:
            return FileResponse(UI_DIR / "index.html")

    return app


def load_env_file(path: str = ".env") -> None:
    """Export .env to os.environ (never overriding real env vars): the LLM_* settings are read from there."""
    from dotenv import load_dotenv  # dependency of pydantic-settings

    load_dotenv(path, override=False)


load_env_file()
app = create_app()
