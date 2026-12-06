# 7. Thiết kế Advisory Assistant (LangGraph)

> Task #10 · Module 1. Requirements & Design · PIC: TranBNB

Prompt template v1: [configs/prompts/advisory_v1.yaml](../../configs/prompts/advisory_v1.yaml).

## 7.1. StateGraph

```mermaid
flowchart TD
    START([START]) --> G{vision gate}
    G -- "is_ood" --> RETAKE[retake<br/>hướng dẫn chụp lại]
    G -- "unknown và chưa có triệu chứng" --> CL[clarify<br/>hỏi thêm triệu chứng]
    G -- "còn lại" --> RT[router]
    RT -- out_of_scope --> OOS[out_of_scope<br/>từ chối lịch sự]
    RT -- "symptom / treatment / general" --> RET[retrieval]
    RET -- "không có chunk đủ điểm" --> NODOC[no_document<br/>chưa có tài liệu]
    RET -- "có context" --> ANS[answer]
    ANS --> CIT[citation_check]
    CIT --> PC{route == treatment<br/>hoặc có tên thuốc?}
    PC -- có --> PEST[pesticide_check]
    PC -- không --> END([END])
    PEST --> END
    RETAKE --> END
    CL --> END
    OOS --> END
    NODOC --> END
```

Checkpointer `MemorySaver` theo `thread_id = session_id`, nên câu hỏi tiếp theo trong phiên giữ được `vision_result` và lịch sử.

## 7.2. State

```python
class AdvisoryState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]  # lịch sử chat
    vision_result: DiseasePrediction | None               # từ /diagnose, None nếu chỉ chat
    route: Literal["symptom", "treatment", "general", "out_of_scope"] | None
    needs_clarification: bool
    context: list[Document]       # chunk + metadata {source, title, url, page, disease}
    answer: str
    citations: list[Citation]
    violations: list[str]         # thuốc / hoạt chất bị chặn
    prompt_version: str           # "advisory_v1", ghi vào trace Langfuse
```

## 7.3. Node

| Node | Loại | Input → Output | Ghi chú |
|---|---|---|---|
| `vision_gate` | luật | `vision_result` → cạnh điều hướng | Không gọi LLM. Bỏ qua nếu `vision_result is None`. |
| `retake` | template | → `answer` | Lấy lý do (OOD / mờ / tối) để hướng dẫn cụ thể. |
| `clarify` | LLM (prompt `clarify`) | top-3 + câu hỏi → 1–2 câu hỏi triệu chứng, `needs_clarification=True` | Không khuyến nghị thuốc. Lượt sau, câu trả lời của người dùng đi qua `router` như bình thường. |
| `router` | LLM (prompt `router`, output JSON) + semantic router dự phòng | câu hỏi + nhãn bệnh → `route` | 4 nhãn: `symptom` (mô tả / nhận biết bệnh), `treatment` (xử lý, thuốc, liều), `general` (canh tác chung: bón phân, tưới, tỉa cành), `out_of_scope`. |
| `out_of_scope` | template | → `answer` | Nhắc phạm vi sản phẩm. |
| `retrieval` | Chroma + bge-m3 | query (câu hỏi + `label_vi`) → `context` top-5 | Filter metadata `disease` khi có nhãn; ngưỡng điểm trong `configs/advisory.yaml`. |
| `no_document` | template | → `answer` | Khuyên liên hệ cán bộ khuyến nông. |
| `answer` | LLM (prompt `answer`) | `context` + lịch sử + `vision_result` → `answer` có [n] | Chỉ dùng thông tin trong context. |
| `citation_check` | luật | `answer` + `context` → `citations` | Mỗi [n] phải trỏ tới chunk có thật. Câu trả lời không có nguồn hợp lệ nào → thay bằng nội dung `no_document`. |
| `pesticide_check` | luật (rapidfuzz) | `answer` → `answer` đã lọc, `violations` | Trích tên thuốc / hoạt chất, so với danh mục cho cà phê (TT 75/2025 + 28/2026). Không có trong danh mục → xoá câu đó và thêm cảnh báo. Gắn disclaimer. |

## 7.4. Ví dụ luồng

| Đầu vào | Đường đi | Kết quả |
|---|---|---|
| Ảnh gỉ sắt 0,86 + "xử lý sao?" | gate → router(`treatment`) → retrieval → answer → citation_check → pesticide_check | Cách xử lý + thuốc được phép + nguồn |
| Ảnh độ tin cậy 0,41 | gate → clarify | "Đốm có bột màu cam ở mặt dưới lá không?" |
| Ảnh con mèo | gate → retake | Hướng dẫn chụp lại lá cà phê |
| Chỉ chat: "Bón phân gì mùa mưa?" | gate (bỏ qua) → router(`general`) → retrieval → answer → citation_check | Trả lời canh tác chung có nguồn |
| "Giá cà phê hôm nay?" | router(`out_of_scope`) | Từ chối, nhắc phạm vi |

## 7.5. Kiểm thử và đánh giá

- Unit test từng node với LLM mock; test luật `vision_gate`, `citation_check`, `pesticide_check` không cần LLM.
- Eval set (≥ 50 câu, có nhãn route, chunk đúng, thuốc hợp lệ) chạy trong CI, đo theo [03-goals-metrics.md](03-goals-metrics.md).
- Mỗi lần đổi prompt: tạo file `advisory_vN.yaml` mới, không sửa đè bản cũ; so sánh eval trước khi đổi `prompt_version` mặc định.
