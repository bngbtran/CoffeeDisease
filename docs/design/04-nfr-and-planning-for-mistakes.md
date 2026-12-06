# 4. Non-functional requirements & planning for mistakes

> Task #7 · Module 1. Requirements & Design · PIC: TranBNB

## 4.1. Non-functional requirements

| Nhóm | Yêu cầu | Cách đáp ứng |
|---|---|---|
| Hiệu năng | p95 `/diagnose` < 10 s; Vision < 300 ms trên CPU | ONNX Runtime, model nhẹ (EfficientNet-B0), batching |
| Tài nguyên | Chạy toàn bộ stack trên 1 laptop 16 GB RAM, không bắt buộc GPU | docker-compose profiles `core` / `ml` / `monitoring` |
| Sẵn sàng | Vision hoặc LLM lỗi không làm sập cả hệ thống | Timeout + fallback (xem 4.2); `/health` theo từng service |
| Bảo mật | Không lộ API key; giới hạn upload | `.env` + pydantic-settings; ảnh ≤ 10 MB, chỉ JPEG/PNG; xoá EXIF |
| Riêng tư | Không lưu thông tin cá nhân | Không yêu cầu đăng nhập; `session_id` ngẫu nhiên; ảnh chỉ lưu khi người dùng đồng ý (mặc định không lưu) |
| Chi phí | LLM không vượt ngân sách | Giới hạn token mỗi câu trả lời; rate limit theo `session_id`; theo dõi cost trên Langfuse |
| Khả năng quan sát | Truy được mỗi câu trả lời | `trace_id` xuyên suốt API → LangGraph → Langfuse; log có cấu trúc |
| Tái lập | Train lại ra kết quả giống | DVC cho dữ liệu, seed cố định, MLflow lưu params + artifact |
| Ngôn ngữ | Toàn bộ UI và câu trả lời bằng tiếng Việt | Prompt tiếng Việt; thuật ngữ từ `configs/disease_terms.yaml` |
| Bảo trì | Thay model / prompt không cần sửa code | Model load từ MLflow Registry; prompt trong `configs/prompts/` có version |

## 4.2. Planning for mistakes

| # | Tình huống sai | Phát hiện bằng | Phản ứng của hệ thống |
|---|---|---|---|
| 1 | Ảnh không phải lá cà phê (người, đất, lá cây khác) | `is_ood = True` (OOD detector) | Không chẩn đoán; báo "Chưa nhận ra lá cà phê", hướng dẫn chụp lại (1 lá, đủ sáng, cận cảnh) |
| 2 | Ảnh mờ, tối, chụp xa | Kiểm tra chất lượng ảnh (blur / brightness) trước khi gọi model | Yêu cầu chụp lại, nêu lý do cụ thể |
| 3 | Độ tin cậy thấp (`confidence < threshold`) | `label = "unknown"` | Hiện top-3, trợ lý **hỏi thêm triệu chứng** (node `clarify`), không khuyến nghị thuốc khi chưa rõ bệnh |
| 4 | Model phân loại sai nhưng tự tin | Feedback 👎, so sánh với nhận xét người dùng | Câu trả lời luôn kèm độ tin cậy + heatmap để người dùng tự kiểm; feedback 👎 được gom để gán nhãn lại |
| 5 | LLM bịa thông tin (hallucination) | Câu trả lời không có trích nguồn hợp lệ | Prompt bắt buộc trả lời chỉ từ context; hậu kiểm: thiếu nguồn → thay bằng "Chưa có tài liệu cho câu hỏi này" |
| 6 | LLM gợi ý thuốc ngoài danh mục | Pesticide checker (luật, không dùng LLM) | Xoá khuyến nghị đó, ghi vào `violations`, hiển thị cảnh báo |
| 7 | Câu hỏi ngoài phạm vi (chính trị, y tế người, cây khác) | Router → `out_of_scope` | Từ chối lịch sự, nhắc phạm vi sản phẩm |
| 8 | Retrieval không tìm được tài liệu phù hợp | Điểm tương đồng < ngưỡng | Nói rõ chưa có tài liệu, khuyên liên hệ cán bộ khuyến nông |
| 9 | Vision service hoặc LLM bị lỗi / timeout | Timeout gRPC (5 s), timeout LLM (30 s) | Vision lỗi → chuyển sang chat bằng chữ; LLM lỗi → trả kết quả Vision + đoạn tài liệu thô (không diễn đạt) |
| 10 | Vượt ngân sách LLM | Bộ đếm token / cost | Rate limit; chuyển sang model rẻ hơn hoặc trả đoạn tài liệu thô |
| 11 | Dữ liệu thực tế khác dữ liệu train (drift) | Theo dõi phân phối confidence và tỉ lệ `unknown` | Cảnh báo trên dashboard; kích hoạt đánh giá lại / train lại |

## 4.3. Human-in-the-loop

- Mỗi câu trả lời có nút 👍/👎 + góp ý, gắn với `trace_id`.
- Feedback 👎 được xem lại hằng tuần: lỗi Vision → bổ sung dữ liệu / gán nhãn lại; lỗi Advisory → sửa knowledge base hoặc prompt.
- Khuyến nghị thuốc luôn kèm disclaimer: *"Thông tin chỉ mang tính tham khảo. Đọc kỹ nhãn thuốc và hỏi cán bộ khuyến nông trước khi phun."*
- Hệ thống **không** tự động thay đổi model hay prompt từ feedback; mọi thay đổi do nhóm quyết định và đi qua CI.
