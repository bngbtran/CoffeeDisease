# 6. API contract

> Task #9 · Module 1. Requirements & Design · PIC: TranBNB

Bản đầy đủ: [docs/api/openapi.yaml](../api/openapi.yaml) (OpenAPI 3.1). Xem nhanh bằng cách dán file vào <https://editor.swagger.io>. Khi code xong, FastAPI tự sinh `/docs`; hai bản phải khớp nhau (có test so sánh trong `tests/integration/`).

## 6.1. Endpoint

| Endpoint | Input | Output | Lỗi |
|---|---|---|---|
| `POST /diagnose` | multipart: `image` (JPEG/PNG ≤ 10 MB), `question?`, `session_id?`, `include_heatmap?`, `detect_leaves?` (mặc định true) | `DiagnoseResponse` | 413, 415, 422, 429, 503 |
| `POST /chat` | JSON `ChatRequest`: `question`, `session_id?` | `AdvisoryResponse` | 422, 429, 503 |
| `POST /feedback` | JSON `FeedbackRequest`: `trace_id`, `score` (0/1), `comment?` | 204 | 404, 422 |
| `GET /health` | – | `HealthResponse` (200 hoặc 503) | – |
| `GET /metrics` | – | Prometheus text | – |
| `GET /history/{session_id}` | – | Lịch sử hội thoại của phiên (MVP) | – |
| `GET /stats?days=14` | header `X-Admin-Token` nếu server đặt `ADMIN_TOKEN` | Số liệu dashboard (MVP) | 401 |
| `GET /knowledge` | – | Tài liệu KB theo bài (Thư viện bệnh, MVP) | – |

## 6.2. Schema chung

```text
AdvisoryResponse
├── session_id: str
├── trace_id: str                  # dùng cho /feedback, Langfuse
├── route: symptom | treatment | general | out_of_scope
├── answer: str                    # markdown tiếng Việt, có [n]
├── citations: [Citation{id, title, source, url?, page?}]
├── violations: [str]              # thuốc bị chặn
├── needs_clarification: bool      # đang hỏi thêm triệu chứng
└── disclaimer: str?

DiagnoseResponse = AdvisoryResponse + prediction: DiseasePrediction
DiseasePrediction
├── label: healthy | rust | miner | phoma | cercospora | unknown
├── label_vi: str                  # "Bệnh gỉ sắt"
├── confidence: float [0,1]
├── top_k: [{label, score}] (≤3)
├── is_ood: bool
├── heatmap_png: base64?           # CAM (cả ảnh, hoặc lá chính)
├── model_version: str
├── leaves: [LeafResult]           # ≥ 2 phần tử khi ảnh có nhiều lá, rỗng với ảnh một lá
└── image_width, image_height: int?

LeafResult
├── index: int                     # 1, 2, … theo thứ tự đọc, khớp số vẽ trên ảnh
├── box: [x0, y0, x1, y1]          # pixel
└── label, label_vi, confidence, top_k, is_ood   # như trên, cho riêng lá này

Ảnh nhiều lá: label/confidence/top_k của DiseasePrediction là của **lá chính**
(lá có bệnh, độ tin cậy cao nhất; nếu không có thì lá khoẻ). is_ood = true chỉ khi mọi lá đều OOD.

Error {code, message (tiếng Việt), trace_id?}
```

## 6.3. Ví dụ

**Request**

```bash
curl -X POST http://localhost:8000/diagnose \
  -F "image=@leaf.jpg" \
  -F "question=Lá bị đốm vàng, xử lý thế nào?"
```

**Response 200** (rút gọn)

```json
{
  "session_id": "3f2c...",
  "trace_id": "a91b...",
  "route": "treatment",
  "prediction": {
    "label": "rust",
    "label_vi": "Bệnh gỉ sắt",
    "confidence": 0.86,
    "top_k": [{"label": "rust", "score": 0.86}, {"label": "cercospora", "score": 0.09}, {"label": "phoma", "score": 0.03}],
    "is_ood": false,
    "heatmap_png": "iVBORw0KGgo...",
    "model_version": "coffee-leaf-clf/3"
  },
  "answer": "Lá đang có dấu hiệu bệnh gỉ sắt [1]. ...",
  "citations": [{"id": 1, "title": "Quy trình phòng trừ bệnh gỉ sắt", "source": "Cục BVTV", "url": null, "page": 12}],
  "violations": [],
  "needs_clarification": false,
  "disclaimer": "Thông tin chỉ mang tính tham khảo. Đọc kỹ nhãn thuốc và hỏi cán bộ khuyến nông trước khi phun."
}
```

## 6.4. Quy ước

- Mọi response có `trace_id`; lỗi cũng có `trace_id` khi đã tạo được.
- `message` trong `Error` là tiếng Việt, UI hiển thị trực tiếp; `code` là snake_case tiếng Anh để test.
- `label = unknown` → `needs_clarification = true`, không có khuyến nghị thuốc.
- `is_ood = true` → `route` vẫn trả về, `answer` là hướng dẫn chụp lại.
- Contract gRPC nội bộ (gateway → Vision) đặt trong `protos/vision.proto`, trả đúng các trường của `DiseasePrediction` (trừ `label_vi`, do gateway bổ sung).
- Đổi contract = đổi version `info.version` + cập nhật file này.
