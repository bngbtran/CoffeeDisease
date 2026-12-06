# 3. Goals hierarchy & metrics

> Task #6 · Module 1. Requirements & Design · PIC: TranBNB

## 3.1. Cây mục tiêu

```mermaid
flowchart TD
    B["Business goal<br/>Nông dân xử lý bệnh lá cà phê sớm và đúng thuốc"]
    B --> S1["System: trả kết quả nhanh, ổn định"]
    B --> S2["System: tư vấn đáng tin, an toàn"]
    B --> S3["System: cải thiện liên tục từ feedback"]
    S1 --> M1["Model: phân loại chính xác"]
    S1 --> M2["Model: inference nhẹ, chạy CPU"]
    S2 --> M3["Model: biết khi nào không chắc (OOD, calibration)"]
    S2 --> M4["LLM: trả lời bám tài liệu, có trích nguồn"]
    S2 --> M5["Rule: chỉ thuốc trong danh mục"]
    S3 --> M6["Data: log + feedback có thể dùng lại"]
```

## 3.2. Chỉ số và ngưỡng

| Tầng | Chỉ số | Ngưỡng mục tiêu | Đo bằng | Khi nào đo |
|---|---|---|---|---|
| **Business** | Tỉ lệ feedback 👍 | ≥ 70% | `/feedback` (Postgres + Langfuse score) | Demo / UAT |
| Business | Tỉ lệ phiên kết thúc có câu trả lời (không bỏ giữa chừng) | ≥ 80% | Log phiên | Demo / UAT |
| **System** | p95 latency `POST /diagnose` (Vision + Advisory) | < 10 s | Prometheus histogram, benchmark | CI benchmark + monitoring |
| System | p95 latency gRPC Vision (ONNX, CPU) | < 300 ms | Benchmark Lab 2 | Sau khi export ONNX |
| System | Tỉ lệ lỗi 5xx | < 1% | Prometheus | Monitoring |
| System | Chi phí LLM trung bình / câu hỏi | ≤ ngân sách chốt khi chọn LLM | Langfuse cost | Monitoring |
| **Model (Vision)** | Macro-F1 trên test nội bộ | ≥ 0,90 | `evaluate.py`, MLflow | Mỗi lần train |
| Model (Vision) | Macro-F1 trên test ngoài (coffee-leaf-diseases) | Báo cáo, không đặt ngưỡng cứng (domain shift) | `evaluate.py` | Mỗi lần train |
| Model (Vision) | Recall từng lớp bệnh | ≥ 0,85 | Confusion matrix | Mỗi lần train |
| Model (Vision) | ECE (calibration) | ≤ 0,05 | Reliability diagram | Mỗi lần train |
| Model (Vision) | AUROC phát hiện OOD | ≥ 0,90 | Tập ảnh không phải lá cà phê | Mỗi lần train |
| **LLM** | % câu trả lời có ≥ 1 trích nguồn hợp lệ | 100% (trừ `out_of_scope`) | Eval set + kiểm tra tự động | CI eval |
| LLM | % thuốc khuyến nghị nằm trong danh mục | 100% | Pesticide checker trên eval set | CI eval |
| LLM | Độ chính xác router | ≥ 90% | Eval set có nhãn route | CI eval |
| LLM | Faithfulness (bám context) | ≥ 0,8 | LLM-as-judge / chấm tay mẫu | CI eval |
| LLM | Recall@5 retrieval | ≥ 0,8 | Eval set câu hỏi → chunk đúng | Khi cập nhật KB |

## 3.3. Quy tắc dùng chỉ số

- Ngưỡng **Model** và **LLM** là điều kiện để promote model / prompt lên `Production` (quality gate trong CI/CD).
- Chỉ số **System** và **Business** được theo dõi khi chạy (monitoring) và báo cáo trong buổi trình bày.
- Ngưỡng có thể điều chỉnh sau khi có baseline. Mọi thay đổi ghi vào bảng này kèm lý do.
- Ưu tiên khi xung đột: **an toàn (danh mục thuốc, trích nguồn) > recall bệnh > latency > chi phí**.
