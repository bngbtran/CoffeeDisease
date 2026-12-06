# 2. User journey & wireframe

> Task #5 · Module 1. Requirements & Design · PIC: TranBNB

## 2.1. Luồng chính (một luồng duy nhất)

```mermaid
flowchart TD
    S([Mở CoffeeDoc]) --> C{Có ảnh lá?}
    C -- Có --> UP[Chụp / tải ảnh + câu hỏi tuỳ chọn]
    UP --> D[POST /diagnose]
    D --> Q{Kết quả Vision}
    Q -- "OOD: không phải lá cà phê" --> REJ[Báo không nhận ra lá cà phê<br/>gợi ý chụp lại]
    REJ --> UP
    Q -- "unknown: độ tin cậy thấp" --> ASK[Hỏi thêm triệu chứng<br/>hiển thị top-3 khả năng]
    ASK --> CHAT
    Q -- "Có nhãn" --> RES[Bệnh + độ tin cậy + heatmap]
    RES --> ADV[Tư vấn: nguyên nhân, cách xử lý,<br/>thuốc được phép, trích nguồn]
    C -- Không --> CHAT[Chat bằng chữ: POST /chat]
    CHAT --> ADV
    ADV --> FU{Hỏi tiếp?}
    FU -- Có --> CHAT
    FU -- Không --> FB[👍 / 👎 + góp ý: POST /feedback]
    FB --> E([Kết thúc])
```

## 2.2. Các bước và trải nghiệm

| # | Bước | Người dùng làm | Hệ thống trả về | Lỗi có thể gặp → xử lý |
|---|---|---|---|---|
| 1 | Nhập | Chụp hoặc tải ảnh 1 lá, có thể gõ câu hỏi | Xem trước ảnh | Ảnh > 10 MB hoặc sai định dạng → báo lỗi ngay ở UI |
| 2 | Chẩn đoán | Bấm "Chẩn đoán" | Nhãn tiếng Việt, độ tin cậy (%), heatmap, top-3 | Không phải lá cà phê → yêu cầu chụp lại; độ tin cậy thấp → sang bước 2b |
| 2b | Làm rõ | Trả lời 1–2 câu hỏi về triệu chứng | Trợ lý thu hẹp khả năng | Vẫn không chắc → khuyên gặp cán bộ khuyến nông |
| 3 | Tư vấn | Đọc câu trả lời | Nguyên nhân, cách xử lý, thuốc được phép, **mỗi ý có [nguồn]** | Thuốc ngoài danh mục → bị chặn, hiển thị cảnh báo |
| 4 | Hỏi tiếp | Gõ câu hỏi (VD: "phun lúc nào?") | Trả lời theo ngữ cảnh phiên (`session_id`) | Câu hỏi ngoài phạm vi → từ chối lịch sự |
| 5 | Feedback | Bấm 👍/👎, góp ý tuỳ chọn | Cảm ơn | – |
| – | Nhánh chữ | Không có ảnh, gõ triệu chứng | Như bước 3 | – |

## 2.3. Wireframe (Gradio Blocks)

```
┌──────────────────────────────────────────────────────────────────────────┐
│  🌿 CoffeeDoc – Chẩn đoán bệnh lá cà phê                                  │
├──────────────────────────────┬───────────────────────────────────────────┤
│  [ Tab: Chẩn đoán ảnh ] [ Tab: Hỏi đáp ]                                   │
├──────────────────────────────┼───────────────────────────────────────────┤
│ ┌──────────────────────────┐ │  KẾT QUẢ                                   │
│ │                          │ │  Bệnh gỉ sắt            ████████░░  86%    │
│ │   Kéo thả / chụp ảnh lá  │ │  Top-3: gỉ sắt 86% · đốm mắt cua 9% · ... │
│ │                          │ │  ┌───────────────┐                         │
│ └──────────────────────────┘ │  │  Heatmap      │  Model: v1.2            │
│ Câu hỏi (tuỳ chọn):          │  │  Grad-CAM     │                         │
│ [ Lá có đốm vàng, xử lý sao? ]│  └───────────────┘                         │
│                              │                                            │
│        [ 🔍 Chẩn đoán ]       │                                            │
├──────────────────────────────┴───────────────────────────────────────────┤
│  TƯ VẤN                                               route: treatment     │
│  🤖 Lá đang có dấu hiệu bệnh gỉ sắt [1]. Nên:                               │
│     1. Cắt bỏ, tiêu huỷ lá bệnh nặng [1]                                   │
│     2. Phun thuốc có hoạt chất ... (có trong danh mục) [2]                 │
│  Nguồn: [1] Cục BVTV – Quy trình ..., tr. 12  [2] TT 75/2025, dòng ...     │
│  ⚠️ Thông tin tham khảo, không thay thế tư vấn của cán bộ khuyến nông.      │
│                                                                            │
│  [ Hỏi tiếp...                                              ] [ Gửi ]     │
│  Câu trả lời có hữu ích?  [ 👍 ] [ 👎 ]  Góp ý: [               ]          │
└──────────────────────────────────────────────────────────────────────────┘
```

**Quy tắc hiển thị:**

- Nhãn hiển thị bằng thuật ngữ tiếng Việt (`configs/disease_terms.yaml`), không hiện tên lớp tiếng Anh.
- Độ tin cậy < ngưỡng → không hiện nhãn đơn lẻ, chỉ hiện "Chưa chắc chắn" + top-3.
- `route` và `trace_id` hiển thị nhỏ để demo và debug; feedback gắn với `trace_id`.
- Disclaimer luôn hiện dưới mỗi câu trả lời có khuyến nghị thuốc.
