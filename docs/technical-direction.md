# Hướng kỹ thuật – CoffeeDoc

Tài liệu chốt hướng làm cho cả nhóm. Mọi thay đổi về kiến trúc, interface hoặc công nghệ phải cập nhật vào đây trước khi code.

## 1. Sản phẩm

**Một sản phẩm duy nhất** cho nông dân trồng cà phê, gồm 2 module dùng chung 1 repo, 1 API, 1 docker-compose, 1 CI/CD:

1. Người dùng tải ảnh lá → **Vision** trả về bệnh, độ tin cậy, heatmap Grad-CAM.
2. **Advisory** nhận kết quả Vision (và/hoặc câu hỏi bằng chữ) → trả lời tiếng Việt dễ hiểu, **mỗi ý có trích nguồn**, **chỉ khuyến nghị thuốc có trong danh mục được phép**.
3. Độ tin cậy thấp hoặc ảnh không phải lá cà phê → trợ lý hỏi thêm triệu chứng. Không có ảnh → chat bằng chữ.
4. Feedback 👍/👎 được lưu lại để cải thiện model và knowledge base.

**Ngoài phạm vi:** app mobile, detection vùng bệnh (YOLO), tự thu thập ảnh mới.

## 2. Kiến trúc

```mermaid
flowchart LR
    U[Người dùng] --> UI[Gradio UI]
    UI -->|REST| GW[API gateway - FastAPI]
    GW -->|gRPC| V[Vision service]
    GW --> A[Advisory - LangGraph]
    A --> R[(Vector DB - Chroma)]
    A --> L[LLM]
    A --> P[(Danh mục thuốc CSV)]
    GW --> DB[(Postgres: log + feedback)]
    V -. load model .-> M[(MLflow Registry)]
    A -. trace .-> LF[Langfuse]
```

| Thành phần | Thư mục | Trách nhiệm |
|---|---|---|
| Data | `src/data/` | Clean, validate, chia tập dữ liệu ảnh (raw → clean → processed → split) |
| Vision | `src/vision/` | Train / evaluate / export classifier, OOD, Grad-CAM, gRPC server |
| Advisory | `src/advisory/` | LangGraph graph, knowledge base, retrieval, answer, pesticide checker |
| API gateway | `src/api/` | `/diagnose`, `/chat`, `/feedback`, `/health`, `/metrics`; gọi Vision qua gRPC, gọi Advisory in-process |
| UI | `ui/` | Gradio Blocks: upload ảnh, kết quả, chat, nút feedback, hiển thị route |
| Pipelines | `pipelines/dags/` | Airflow DAG huấn luyện và DAG cập nhật knowledge base |
| Infra | `infra/` | Dockerfiles, docker-compose (profiles `core` / `ml` / `monitoring`) |
| Contracts | `protos/` | `vision.proto` |

## 3. Interface giữa các module (chốt sớm để làm song song)

### 3.1. Kết quả Vision – `DiseasePrediction`

```python
class DiseasePrediction(BaseModel):
    label: Literal["healthy", "rust", "miner", "phoma", "cercospora", "unknown"]
    confidence: float                   # 0..1, sau calibration
    top_k: list[tuple[str, float]]      # 3 lớp cao nhất
    is_ood: bool                        # ảnh không phải lá cà phê / quá kém
    heatmap_png: bytes | None           # Grad-CAM
    model_version: str                  # version trong MLflow Registry
```

`label = "unknown"` khi `confidence < threshold` (ngưỡng trong `configs/vision.yaml`) hoặc `is_ood = True`.

### 3.2. Mapping tên bệnh ↔ thuật ngữ tiếng Việt

| label | Tên trong dataset | Thuật ngữ tài liệu VN |
|---|---|---|
| `rust` | Leaf rust / rust | Bệnh gỉ sắt |
| `cercospora` | Cerscospora | Bệnh đốm mắt cua |
| `miner` | Miner / miner | Cần xác nhận theo tài liệu (sâu hại lá) |
| `phoma` | Phoma / phoma | Cần xác nhận theo tài liệu |
| `healthy` | Healthy | Lá khoẻ |

Bảng chính thức đặt tại `configs/disease_terms.yaml`; Advisory dùng bảng này để truy vấn tài liệu.

### 3.3. API

| Endpoint | Input | Output |
|---|---|---|
| `POST /diagnose` | ảnh (multipart) + `question` tuỳ chọn + `session_id` | `DiagnoseResponse` = `prediction` + `answer` + `citations` + `route` + `violations` + `needs_clarification` + `trace_id` |
| `POST /chat` | `question` + `session_id` | `AdvisoryResponse` (như trên, không có `prediction`) |
| `POST /feedback` | `trace_id` + `score` (0/1) + `comment` | 204 |
| `GET /health` | – | trạng thái từng service |
| `GET /metrics` | – | Prometheus metrics |

Contract đầy đủ: [docs/api/openapi.yaml](api/openapi.yaml) và [docs/design/06-api-contract.md](design/06-api-contract.md).

### 3.4. State của LangGraph

```python
class AdvisoryState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    vision_result: DiseasePrediction | None
    route: Literal["symptom", "treatment", "general", "out_of_scope"] | None
    needs_clarification: bool
    context: list[Document]   # chunk truy xuất được, kèm nguồn + trang
    answer: str
    citations: list[Citation]
    violations: list[str]     # thuốc bị pesticide checker chặn
    prompt_version: str
```

Luồng: `vision_gate` → (`retake` | `clarify` | `router`); `router` → `out_of_scope` hoặc `retrieval` → (`no_document` | `answer` → `citation_check` → `pesticide_check`) → END. Checkpointer `MemorySaver` theo `session_id`. Chi tiết: [docs/design/07-advisory-langgraph.md](design/07-advisory-langgraph.md).

## 4. Dữ liệu

- **Dataset train:** `dataset/{train,val,test}/<label>/*.jpg`, gồm 10.890 ảnh 224×224 gộp từ JMuBEN/JMuBEN2, coffee-leaf-diseases và BRACOL, đã clean và chia theo nhóm trùng (không rò rỉ; kiểm tra độc lập bằng ORB: 0/3.426 ảnh val/test trùng cảnh với train). Chi tiết và quyết định: [dataset/README.md](../dataset/README.md). Nguồn và giấy phép: [dataset/PROVENANCE.md](../dataset/PROVENANCE.md). EDA trên raw: [docs/data/eda-summary.md](data/eda-summary.md).
- **Kiểm tra bản local:** `python -m data.provenance verify` (so với `dataset/manifest.csv.gz`). Raw đã xoá; build lại bằng `make data-build` sau khi tải raw về `raw/`.
- **Ảnh dataset đã chia có trong git** (từ 08/12/2026), bản nén ở `datasets/dataset.zip` (Git LFS). Ảnh raw không commit, chia sẻ qua Google Drive.
- **Pipeline build** (`src/data/build_dataset.py`): chuẩn hoá nhãn → khử trùng MD5 → gán `group` (pHash bất biến lật/xoay, Hamming ≤ 4) → gom nhóm lại các bản sao bị dịch/zoom/đổi màu mà pHash bỏ sót (`src/data/regroup.py`, `make data-regroup`: ứng viên theo đặc trưng ImageNet, xác minh bằng ORB + RANSAC) → split theo nhóm (JMuBEN 70/15/15; coffee-leaf-diseases giữ split gốc, train → train/val 85/15) → crop vuông hoặc pad màu nền → resize 224 + xoá EXIF → gắn cờ chất lượng. Phát hiện nhãn sai (cleanlab) chạy sau khi có baseline.
- **Test set ngoài:** test set của coffee-leaf-diseases, không dùng để train.
- **Knowledge base:** tài liệu tiếng Việt từ nguồn chính thống (Cục BVTV, WASI, khuyến nông), lưu kèm metadata nguồn + trang.
- **Danh mục thuốc:** trích từ Thông tư 75/2025/TT-BNNMT (+ sửa đổi 28/2026/TT-BNNMT), chỉ giữ dòng cho cà phê, có version + ngày hiệu lực.

## 5. Công nghệ đã chốt

| Hạng mục | Chọn | Lý do |
|---|---|---|
| Python | 3.11 (cho phép 3.12) | Tương thích tốt nhất với torch, onnxruntime, langchain |
| Quản lý môi trường | uv + `pyproject.toml` (extras theo module) | Nhanh, mỗi người chỉ cài phần mình cần |
| Classifier | timm (EfficientNet-B0 làm baseline; so sánh MobileNetV3, ResNet50) | Transfer learning nhẹ, chạy được CPU |
| Tăng tốc inference | ONNX Runtime (CPU), FP16/INT8 | Kỹ năng Lab 2; chạy được trên laptop |
| Giao tiếp nội bộ | gRPC (gateway → Vision) | Kỹ năng Lab 1; payload ảnh nhị phân |
| API | FastAPI | OpenAPI tự sinh |
| Agent | LangGraph | Kỹ năng Lab 3; router + checkpointer |
| Vector DB | Chroma | Nhẹ, chạy local |
| Embedding | bge-m3 | Hỗ trợ tiếng Việt |
| LLM | Chưa chốt: Ollama local hoặc API | Quyết định sau khi so sánh chi phí / chất lượng |
| UI | Gradio | Kỹ năng Lab 3–4 |
| Tracking / Registry | MLflow | Syllabus Session 5 |
| Orchestration | Airflow | Syllabus Session 5 |
| LLM observability | Langfuse self-hosted | Kỹ năng Lab 4 |
| Code quality | ruff, black, mypy, pytest + coverage, pre-commit | Syllabus Session 7 |

> Bản MVP (nhánh `tranbnb/mvp`) tạm thay một số lựa chọn trên (TF-IDF thay Chroma/bge-m3, UI HTML tĩnh thay Gradio, LLM tuỳ chọn). Chi tiết và lý do: [mvp.md §3](mvp.md#3-khác-với-hướng-kỹ-thuật-ban-đầu-và-lý-do).

## 6. Cấu hình và bí mật

- Tham số (ngưỡng cleaning, hyperparameter, prompt, URL service) → `configs/*.yaml`.
- Bí mật (API key LLM, mật khẩu DB, key Langfuse) → `.env` (không commit), đọc bằng `pydantic-settings`. File mẫu `.env.example` liệt kê tên biến, không chứa giá trị thật.

## 7. Quy ước code

- Package import theo tên module: `from vision import ...`, `from advisory import ...`.
- Type hints cho mọi hàm public; docstring ngắn.
- Mỗi module có test trong `tests/unit/`; test xuyên module trong `tests/integration/`.
- Không gọi LLM thật trong unit test (mock).
- Notebook chỉ để khám phá; code dùng lại phải chuyển vào `src/`.
- Nhánh, commit, push: [CONTRIBUTING.md](../CONTRIBUTING.md).

## 8. Việc còn mở

1. Khôi phục 7 task đã lọc (Langfuse tracing, Prometheus, Grafana, drift, Grad-CAM/SHAP, fairness/slice analysis, model card): Monitoring và Responsible AI là hạng mục có điểm trong rubric.
2. Sửa 4 deadline đang trước task mà chúng phụ thuộc trong MasterSheet.
3. Chọn LLM (local / API) và ngân sách.
4. Nơi chia sẻ dataset trước khi có DVC remote.
5. Hỏi giảng viên rubric final project chính thức.
6. Ngưỡng macro-F1 sau baseline; báo cáo theo nguồn ảnh (JMuBEN và coffee-leaf-diseases) – xem [eda-summary §4](data/eda-summary.md).
