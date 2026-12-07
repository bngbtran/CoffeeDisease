# Model card – CoffeeDoc Vision

> Sinh tự động bởi `scripts/model_card.py` từ `models/vision/model_meta.json` và `reports/vision/benchmark.json`. Không sửa tay.

## Tổng quan

| | |
|---|---|
| Phiên bản | `efficientnet_b0-20261207-05cf59d8` |
| Kiến trúc | efficientnet_b0 (pretrained ImageNet, fine-tune toàn bộ), đầu vào 224×224 |
| Lớp | healthy, rust, miner, phoma, cercospora (+ `unknown` khi không chắc chắn) |
| Epoch tốt nhất | 5 (early stopping theo val macro-F1) |
| Temperature | 0.35 |
| Ngưỡng | confidence < 0.6 hoặc energy > -1.777 (p95 val) → `unknown` |
| MLflow run | `05cf59d807b34a45900572716378a0c7` (`mlflow.db`) |

**Mục đích:** gợi ý bệnh trên ảnh một lá cà phê cho nông dân và cán bộ khuyến nông, kèm tư vấn từ knowledge base. **Không dùng** để thay thế chẩn đoán của chuyên gia, cho cây trồng khác, hay cho bệnh ngoài 5 lớp trên.

## Dữ liệu

Dataset gộp trong `dataset/` (xem [dataset/README.md](../dataset/README.md), [eda-summary](data/eda-summary.md)). Split được chia theo nhóm ảnh gần trùng nên không bị rò rỉ giữa train/val/test. Test set của coffee-leaf-diseases là test set gốc của nguồn.

## Kết quả (test set, sau temperature scaling)

| Split | n | Accuracy | Macro-F1 | ECE |
|---|---|---|---|---|
| val | 948 | 98.9% | 0.989 | 0.011 |
| test | 1360 | 97.6% | 0.974 | 0.014 (trước calibration 0.153) |

### Theo lớp (test)

| Lớp | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| healthy | 0.996 | 1.000 | 0.998 | 242 |
| rust | 0.961 | 0.993 | 0.977 | 276 |
| miner | 0.992 | 0.956 | 0.973 | 499 |
| phoma | 0.963 | 0.973 | 0.968 | 294 |
| cercospora | 0.907 | 1.000 | 0.951 | 49 |

### Ma trận nhầm lẫn (test; hàng = nhãn thật, cột = dự đoán)

| | healthy | rust | miner | phoma | cercospora |
|---|---|---|---|---|---|
| **healthy** | 242 | 0 | 0 | 0 | 0 |
| **rust** | 1 | 274 | 0 | 0 | 1 |
| **miner** | 0 | 11 | 477 | 11 | 0 |
| **phoma** | 0 | 0 | 4 | 286 | 4 |
| **cercospora** | 0 | 0 | 0 | 0 | 49 |

### Theo nguồn ảnh (slice analysis, test)

| Nguồn | n | Accuracy | Macro-F1 |
|---|---|---|---|
| coffee-leaf-diseases (Brazil, nền trắng) | 800 | 97.0% | 0.968 |
| JMuBEN (Kenya, ảnh hiện trường) | 307 | 97.4% | 0.973 |
| JMuBEN2 (Kenya, lá khoẻ) | 253 | 100.0% | 1.000 |

Macro-F1 theo nguồn chỉ tính trên các lớp có mặt trong nguồn đó. Ví dụ JMuBEN2 chỉ có lá khoẻ.

## Hành vi khi serve (ONNX Runtime CPU)

| | |
|---|---|
| Độ trễ predict, batch 1, không heatmap | p50 9.4 ms · p95 10.3 ms |
| Độ trễ predict, có heatmap | p50 17.0 ms · p95 18.5 ms |
| Tỉ lệ trả lời (không phải `unknown`) trên test | 95.1% |
| Accuracy trên ảnh được trả lời | 99.0% |
| Tỉ lệ ảnh test bị gắn OOD | 4.8% |
| Ảnh tổng hợp không phải lá (nhiễu, màu phẳng, sọc...) bị từ chối | 80.0% |

Tỉ lệ trả lời theo nguồn: coffee-leaf-diseases (Brazil, nền trắng) 96.9%, JMuBEN (Kenya, ảnh hiện trường) 87.6%, JMuBEN2 (Kenya, lá khoẻ) 98.8%.

Chi tiết từng ảnh tổng hợp:

| Ảnh | Nhãn | Confidence | OOD |
|---|---|---|---|
| noise | unknown | 0.96 | True |
| flat_gray | rust | 0.98 | False |
| flat_blue | unknown | 0.53 | True |
| stripes | unknown | 0.56 | True |
| gradient | unknown | 0.95 | True |

## Giới hạn và rủi ro

- Ảnh train chủ yếu đến từ Kenya (JMuBEN) và Brazil (nền trắng). Chưa có ảnh vườn cà phê Việt Nam (Robusta, Tây Nguyên), nên độ chính xác ngoài thực địa có thể thấp hơn số liệu ở trên.
- **Lối tắt theo khung hình (đã gặp khi thử ảnh thực địa):** ảnh đốm mắt cua trong data chỉ có 322 ảnh JMuBEN chụp siêu cận bề mặt lá, không có ảnh nguyên lá. Ảnh *nguyên lá có đốm nâu tròn nhỏ* chỉ xuất hiện ở lớp Phoma (CLD). Vì vậy một ảnh vườn chụp nguyên lá bị đốm mắt cua đã bị đoán là Phoma 98%. Lớp OOD đã chặn kết quả này, nhưng cách sửa đúng là bổ sung ảnh nguyên lá/thực địa cho đốm mắt cua (ví dụ dataset BRACOL) rồi train lại.
- Một lá có thể mắc nhiều bệnh, nhưng model chỉ trả một nhãn chính (`labels_all` trong metadata chưa được dùng).
- Phát hiện OOD bằng energy score chỉ là heuristic. Ảnh lá cây khác có thể vẫn bị gắn một bệnh với độ tin cậy cao.
- Heatmap là CAM (lớp cuối) nên chỉ cho biết vùng ảnh ảnh hưởng tới dự đoán. Nó không phải bằng chứng bệnh lý.
- Tư vấn đi kèm dựa trên knowledge base **chưa được kiểm chứng**, xem [mvp.md §4](mvp.md#4-giới-hạn-cần-biết).
