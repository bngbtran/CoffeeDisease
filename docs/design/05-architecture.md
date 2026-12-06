# 5. Kiến trúc sản phẩm & trade-off

> Task #8 · Module 1. Requirements & Design · PIC: TranBNB

## 5.1. C4 – Level 1: System context

```mermaid
flowchart LR
    F["👤 Nông dân<br/>(trình duyệt điện thoại)"]
    K["👤 Cán bộ khuyến nông"]
    T["👥 Nhóm phát triển<br/>(DS / MLE / DevOps)"]
    SYS["CoffeeDoc<br/>Chẩn đoán bệnh lá + tư vấn có trích nguồn"]
    LLM["LLM provider<br/>(Ollama local hoặc API)"]
    DOC["Nguồn tài liệu chính thống<br/>Cục BVTV, WASI, khuyến nông,<br/>TT 75/2025 + 28/2026"]
    F -->|"ảnh lá, câu hỏi, feedback"| SYS
    K -->|"kiểm tra ảnh, tra cứu"| SYS
    SYS -->|"prompt + context"| LLM
    DOC -->|"nạp định kỳ vào knowledge base"| SYS
    T -->|"train, deploy, giám sát"| SYS
```

## 5.2. C4 – Level 2: Containers

```mermaid
flowchart TB
    subgraph Serving["Serving (docker-compose profile: core)"]
        UI["Gradio UI<br/>ui/"]
        GW["API gateway<br/>FastAPI · src/api"]
        V["Vision service<br/>gRPC + ONNX Runtime · src/vision"]
        A["Advisory<br/>LangGraph (in-process) · src/advisory"]
        VDB[("Chroma<br/>vector DB")]
        PC[("Danh mục thuốc<br/>CSV có version")]
        PG[("Postgres<br/>request log + feedback")]
    end
    subgraph Platform["MLOps / LLMOps (profile: ml)"]
        AF["Airflow<br/>DAG train + DAG cập nhật KB"]
        MLF["MLflow<br/>tracking + Model Registry"]
        DVC[("DVC remote<br/>ảnh + dữ liệu")]
        LF["Langfuse<br/>trace, cost, score"]
    end
    subgraph Mon["Monitoring (profile: monitoring)"]
        PR["Prometheus"]
        GF["Grafana"]
        EV["Evidently<br/>drift report"]
    end
    LLM["LLM"]

    UI -->|REST| GW
    GW -->|gRPC| V
    GW --> A
    A --> VDB
    A --> PC
    A --> LLM
    GW --> PG
    V -. "load model @Production" .-> MLF
    AF --> DVC
    AF --> MLF
    AF --> VDB
    A -. trace .-> LF
    GW -. /metrics .-> PR
    V -. /metrics .-> PR
    PR --> GF
    PG --> EV
```

## 5.3. Luồng `POST /diagnose`

```mermaid
sequenceDiagram
    participant UI as Gradio UI
    participant GW as API gateway
    participant V as Vision (gRPC)
    participant A as Advisory (LangGraph)
    participant R as Chroma
    participant L as LLM
    participant DB as Postgres
    UI->>GW: ảnh + question + session_id
    GW->>GW: validate (≤10 MB, JPEG/PNG), tạo trace_id
    GW->>V: Predict(image)
    V-->>GW: DiseasePrediction
    GW->>A: invoke(state{vision_result, messages})
    A->>A: router
    A->>R: retrieve(top-k, filter theo bệnh)
    R-->>A: chunks + nguồn
    A->>L: prompt + context
    L-->>A: answer
    A->>A: pesticide_check
    A-->>GW: answer, citations, route, violations
    GW->>DB: log request (không lưu ảnh mặc định)
    GW-->>UI: DiagnoseResponse + trace_id
```

## 5.4. Trade-off đã cân nhắc

| Quyết định | Phương án | Chọn | Lý do |
|---|---|---|---|
| Cách chia service | Monolith / microservices đầy đủ / **hybrid** | **Hybrid**: Vision tách riêng (gRPC), Advisory chạy chung process với gateway | Vision cần scale và đổi model độc lập, payload ảnh nhị phân hợp gRPC. Advisory chủ yếu chờ I/O (LLM, DB), tách riêng chỉ thêm độ trễ và độ phức tạp. Có thể tách sau nếu cần. |
| Kiểu inference | **Online** / batch | **Online** (đồng bộ, theo request) | Người dùng chờ kết quả tại vườn. Batch inference chỉ dùng cho đánh giá offline và benchmark. |
| LLM | Local (Ollama) / API | **Chưa chốt**, thiết kế qua interface chung (`LLM_PROVIDER`) | Local: miễn phí, không gửi dữ liệu ra ngoài, nhưng chậm trên CPU và tiếng Việt kém hơn. API: chất lượng tốt, nhanh, nhưng tốn phí và phụ thuộc mạng. Quyết định sau khi chạy eval set trên cả hai. |
| Kiểm tra thuốc | LLM tự kiểm / **luật** | **Luật** (lookup + fuzzy match) | Yêu cầu 100% đúng danh mục; luật kiểm chứng được và test được. |
| Vector DB | **Chroma** / FAISS / pgvector | **Chroma** | Chạy local, lưu metadata nguồn + trang, đủ cho vài nghìn chunk. |
| Model Vision | **EfficientNet-B0** / ResNet50 / ViT | EfficientNet-B0 làm baseline | Cân bằng độ chính xác và tốc độ CPU; so sánh thêm MobileNetV3 và ResNet50 trong thực nghiệm. |
| Runtime inference | PyTorch / **ONNX Runtime** / TensorRT | ONNX Runtime CPU | Không giả định có GPU khi demo; FP16/INT8 cho phần benchmark. |
| UI | **Gradio** / Streamlit / React | Gradio | Nhanh, có sẵn component ảnh + chat, đã dùng trong Lab 3–4. |

## 5.5. Triển khai

- Một `docker-compose.yml` trong `infra/`, chia profile để máy yếu chỉ chạy `core`.
- CI (GitHub Actions): lint → test → build image. CD: build và chạy compose trên máy demo khi merge `dev` → `main`.
- Model được promote trong MLflow Registry; Vision service load alias `@Production` khi khởi động.
