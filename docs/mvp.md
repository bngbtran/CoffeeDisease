# CoffeeDoc MVP

Bản MVP chạy được end-to-end trên laptop CPU: ảnh lá → Vision (ONNX + heatmap) → Advisory (LangGraph) → câu trả lời tiếng Việt có trích dẫn và kiểm tra danh mục thuốc. Đi kèm web UI 4 tab, lịch sử hội thoại lưu trong database (SQLite khi dev, Supabase/Postgres khi host), feedback 👍/👎, dashboard thống kê và metrics Prometheus. Hướng dẫn host: [deploy.md](deploy.md).

## 1. Chạy thử

Dùng môi trường conda `msa`. Các lệnh chạy từ thư mục gốc repo.

```bash
conda activate msa
make train          # tuỳ chọn: models/vision/ đã có trong git (LFS). ~1 giờ trên CPU 8 nhân; ghi đè models/vision/ + MLflow
make serve-api      # http://localhost:8000 (web UI) – Vision chạy in-process khi VISION_GRPC_ADDR rỗng
```

Muốn chạy đúng kiến trúc gRPC (gateway → Vision service) thì mở 2 terminal:

```bash
make serve-vision                               # gRPC :50051
VISION_GRPC_ADDR=localhost:50051 make serve-api
```

Hoặc dùng Docker (cần `models/vision/model.onnx`: `git lfs pull` hoặc train):

```bash
docker compose up --build                       # api + vision
docker compose --profile monitoring up          # + Prometheus :9090
```

Kiểm tra chất lượng code: `ruff check src tests && ruff format --check src tests && pytest`.

Xem kết quả train: `mlflow ui --backend-store-uri sqlite:///mlflow.db`, hoặc đọc `models/vision/model_meta.json`.

## 2. Thành phần

| Phần | File | Ghi chú |
|---|---|---|
| Train | `src/vision/train.py`, `configs/vision.yaml` | EfficientNet-B0 pretrained (torchvision). Epoch 1 chỉ train head, sau đó fine-tune toàn bộ (AdamW + cosine, label smoothing 0.1). Ảnh nguyên lá trên giấy được đưa vào cảnh vườn tổng hợp với xác suất 0,5 (`src/vision/background.py`). Early stopping theo val macro-F1. Temperature scaling. Ngưỡng OOD theo energy score (p95 trên val). Xuất ONNX. Log MLflow. |
| Inference | `src/vision/inference.py` | ONNX Runtime. Heatmap là CAM tính từ feature map + trọng số lớp fc nên không cần gradient. Nhãn `unknown` khi độ tin cậy < 0.60 hoặc ảnh OOD. |
| Ảnh nhiều lá | `src/vision/detector.py`, `src/vision/sam_leaves.py`, `scripts/export_leaf_segmenter.py` | SAM 2.1 tiny (`models/sam`) tách thêm các lá segmenter bỏ sót: chấm điểm lên vùng màu lá chưa có lá nào, giữ mask đủ tin cậy, đủ lớn, phần lớn màu lá, không trùng lá đã có (~10–20 s/ảnh CPU). Mỗi lá tìm được luôn có nhãn bệnh; lá khác ảnh train hoặc độ tin cậy thấp được đánh dấu *chưa chắc*. Leaf segmenter YOLO11n-seg (train trên ảnh vườn BRACOT, CC BY 4.0; ONNX ~12 MB, ~0,1–0,3 s/ảnh CPU), giải mã mask bằng numpy. Mỗi lá được cắt theo mask, nền tô màu phẳng `FILL_RGB` (giống ảnh train khi `train.leaf_mask` > 0). Tìm được ≥ 2 lá thì phân loại từng lá, trả `leaves[]` kèm box; UI vẽ khung đánh số. Một lá thì chẩn đoán lá đã cắt. Không thấy lá, hoặc mask phủ ≥ 90% ảnh (ảnh cận cảnh) thì chẩn đoán cả ảnh như cũ. Không có model segmenter thì bỏ qua bước này. |
| Vision service | `protos/vision.proto`, `src/vision/server.py`, `src/vision/client.py` | gRPC `Predict` và `Health`. Client map lỗi sang `VisionUnavailableError`, gateway trả 503. |
| Knowledge base | `knowledge_base/docs/*.md`, `knowledge_base/pesticides.csv` | **Bản nháp chưa kiểm chứng**, xem §4. |
| Advisory | `src/advisory/graph.py` | LangGraph: vision_gate → (retake \| clarify \| router) → retrieval → answer → citation_check → pesticide_check. Bộ nhớ hội thoại theo `session_id` (InMemorySaver). |
| API | `src/api/main.py` | Đúng contract `docs/api/openapi.yaml`: `/diagnose`, `/chat`, `/feedback`, `/health`, `/metrics`. Thêm `/history/{session_id}`, `/stats` (khoá bằng `ADMIN_TOKEN`), `/knowledge`. Rate limit theo IP. Không lưu ảnh. |
| Database | `src/api/storage.py`, `infra/supabase/schema.sql` | 3 bảng: `requests` (log + metric), `messages` (lịch sử hội thoại), `feedback`. SQLite khi dev; Postgres/Supabase khi host chỉ cần đổi `DATABASE_URL`. Đã test với PostgreSQL thật. |
| UI | `ui/static/` | HTML/JS tĩnh do API phục vụ tại `/`, không cần build. Gồm 4 tab: **Chẩn đoán** (chụp, chọn hoặc kéo thả ảnh → kết quả, top-3, heatmap; chat có trích dẫn và feedback), **Lịch sử** (xem lại hoặc tiếp tục phiên cũ), **Thư viện bệnh** (nội dung KB), **Thống kê** (KPI, lượt dùng theo ngày, phân bố bệnh và loại câu hỏi, chất lượng). |
| Infra | `infra/docker/`, `docker-compose.yml`, `infra/prometheus/`, `render.yaml` | Image serving không cài torch (chỉ cần onnxruntime). `render.yaml` dùng để deploy lên Render bằng 1 click. |
| CI | `.github/workflows/ci.yml` | ruff + pytest. |

## 3. Khác với hướng kỹ thuật ban đầu (và lý do)

| Hướng ban đầu | MVP | Lý do | Nâng cấp sau |
|---|---|---|---|
| timm + Grad-CAM (thư viện grad-cam) | torchvision + CAM tự tính trong ONNX | Ít phụ thuộc. Heatmap tính ngay lúc serve mà không cần torch | Giữ nguyên; có thể so sánh thêm backbone khác |
| Chroma + bge-m3 | TF-IDF (word + char n-gram, bỏ dấu) | Chạy offline, không phải tải model ~2 GB. KB còn nhỏ (~30 đoạn) | Thay class `TfidfRetriever` bằng retriever dùng embedding, giữ nguyên interface `search()` |
| LLM (Ollama/API) | Mặc định `LLM_PROVIDER=none`: ghép câu trả lời từ các đoạn KB tìm được | Máy dev không có GPU/Ollama; chưa chốt ngân sách | Đặt `LLM_PROVIDER=ollama` hoặc `openai`. Khi LLM lỗi, hệ thống tự quay về chế độ ghép |
| Gradio | HTML/JS tĩnh | Gradio 6 xung đột `huggingface_hub` với transformers trong env `msa` | – |
| MLflow server | MLflow sqlite (`mlflow.db`) | Không cần chạy server khi dev | Đặt `MLFLOW_TRACKING_URI` trỏ tới server |
| Langfuse, Airflow, Grafana | Chưa có | Ngoài phạm vi MVP | Các task tiếp theo trong MasterSheet |
| uv | conda `msa` + `pyproject.toml` | Quyết định của nhóm | – |

## 4. Giới hạn cần biết

- **Knowledge base và danh mục thuốc là bản nháp nhóm tự viết** (`status: draft-unverified`). UI hiện nhãn "chưa kiểm chứng" cạnh từng trích dẫn. Phải đối chiếu với tài liệu Cục BVTV / WASI và Thông tư 75/2025/TT-BNNMT trước khi đưa cho nông dân dùng. Cách làm có trong `knowledge_base/README.md`.
- Pesticide checker chỉ chặn hoạt chất bị cấm hoặc không có trong danh sách. Nó không kiểm tra liều lượng.
- Bộ nhớ hội thoại nằm trong RAM, mất khi restart. Rate limit cũng chỉ tính riêng cho từng process.
- **Ảnh nhiều lá: tách lá được, nhưng chẩn đoán từng lá chưa tin cậy.** Segmenter tìm đúng phần lớn các lá trong ảnh vườn thử nghiệm, nhưng bộ phân loại chỉ học ảnh một lá trên nền trơn. Lá cắt từ ảnh vườn (độ phân giải thấp, lẫn lá bên cạnh, nền đất) phần lớn bị đánh dấu OOD, và có lá khoẻ bị đoán nhầm là bệnh với độ tin cậy cao. Cần ảnh thực địa có gán nhãn từng lá rồi fine-tune lại bộ phân loại (và nếu được, cả detector).
- Model chỉ biết 5 lớp (healthy, rust, miner, phoma, cercospora). Các bệnh khác sẽ thành `unknown`, hoặc bị nhầm sang lớp gần nhất nếu độ tin cậy cao. Kết quả theo từng nguồn ảnh nằm trong [model card](model-card.md).
