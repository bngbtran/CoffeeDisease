# Model card – CoffeeDoc Vision

> Sinh tự động bởi `scripts/model_card.py` từ `models/vision/model_meta.json` và `reports/vision/benchmark.json`. Không sửa tay.

## Tổng quan

| | |
|---|---|
| Phiên bản | `efficientnet_b0-20261207-dabeea73` |
| Kiến trúc | efficientnet_b0 (pretrained ImageNet, fine-tune toàn bộ), đầu vào 224×224 |
| Lớp | healthy, rust, miner, phoma, cercospora (+ `unknown` khi không chắc chắn) |
| Epoch tốt nhất | 7 (early stopping theo val macro-F1) |
| Temperature | 0.50 |
| Ngưỡng | confidence < 0.6 hoặc energy > -2.024 (p95 val) → `unknown` |
| MLflow run | `dabeea73730c4a408f5d7f6666349381` (`mlflow.db`) |

**Mục đích:** gợi ý bệnh trên ảnh một lá cà phê cho nông dân và cán bộ khuyến nông, kèm tư vấn từ knowledge base. **Không dùng** để thay thế chẩn đoán của chuyên gia, cho cây trồng khác, hay cho bệnh ngoài 5 lớp trên.

## Dữ liệu

Dataset gộp trong `dataset/` (xem [dataset/README.md](../dataset/README.md), [eda-summary](data/eda-summary.md)). Split được chia theo nhóm ảnh gần trùng nên không bị rò rỉ giữa train/val/test. Test set của coffee-leaf-diseases là test set gốc của nguồn.

## Kết quả (test set, sau temperature scaling)

| Split | n | Accuracy | Macro-F1 | ECE |
|---|---|---|---|---|
| val | 1487 | 97.6% | 0.966 | 0.012 |
| test | 1976 | 96.3% | 0.945 | 0.015 (trước calibration 0.109) |

### Theo lớp (test)

| Lớp | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| healthy | 0.991 | 1.000 | 0.995 | 317 |
| rust | 0.968 | 0.970 | 0.969 | 466 |
| miner | 0.986 | 0.932 | 0.958 | 661 |
| phoma | 0.961 | 0.991 | 0.976 | 428 |
| cercospora | 0.764 | 0.904 | 0.828 | 104 |

### Ma trận nhầm lẫn (test; hàng = nhãn thật, cột = dự đoán)

| | healthy | rust | miner | phoma | cercospora |
|---|---|---|---|---|---|
| **healthy** | 317 | 0 | 0 | 0 | 0 |
| **rust** | 1 | 452 | 2 | 2 | 9 |
| **miner** | 2 | 14 | 616 | 12 | 17 |
| **phoma** | 0 | 0 | 1 | 424 | 3 |
| **cercospora** | 0 | 1 | 6 | 3 | 94 |

### Theo nguồn ảnh (slice analysis, test)

| Nguồn | n | Accuracy | Macro-F1 |
|---|---|---|---|
| BRACOL (Brazil, nguyên lá nền trắng + crop vết bệnh) | 616 | 94.3% | 0.929 |
| coffee-leaf-diseases (Brazil, nền trắng) | 800 | 96.8% | 0.969 |
| JMuBEN (Kenya, ảnh hiện trường) | 307 | 98.0% | 0.980 |
| JMuBEN2 (Kenya, lá khoẻ) | 253 | 97.6% | 0.994 |

Macro-F1 theo nguồn chỉ tính trên các lớp có mặt trong nguồn đó. Ví dụ JMuBEN2 chỉ có lá khoẻ.

## Hành vi khi serve (ONNX Runtime CPU)

| | |
|---|---|
| Độ trễ predict, batch 1, không heatmap | p50 8.8 ms · p95 10.2 ms |
| Độ trễ predict, có heatmap | p50 13.0 ms · p95 15.4 ms |
| Tỉ lệ trả lời (không phải `unknown`) trên test | 94.8% |
| Accuracy trên ảnh được trả lời | 97.8% |
| Tỉ lệ ảnh test bị gắn OOD | 5.2% |
| Ảnh tổng hợp không phải lá (nhiễu, màu phẳng, sọc...) bị từ chối | 80.0% |

Tỉ lệ trả lời theo nguồn: BRACOL (Brazil, nguyên lá nền trắng + crop vết bệnh) 95.0%, coffee-leaf-diseases (Brazil, nền trắng) 95.8%, JMuBEN (Kenya, ảnh hiện trường) 91.5%, JMuBEN2 (Kenya, lá khoẻ) 95.3%.

Chi tiết từng ảnh tổng hợp:

| Ảnh | Nhãn | Confidence | OOD |
|---|---|---|---|
| noise | cercospora | 1.00 | False |
| flat_gray | unknown | 0.63 | True |
| flat_blue | unknown | 0.54 | True |
| stripes | unknown | 0.70 | True |
| gradient | unknown | 0.93 | True |

## Giới hạn và rủi ro

- Ảnh train chủ yếu đến từ Kenya (JMuBEN) và Brazil (nền trắng). Chưa có ảnh vườn cà phê Việt Nam (Robusta, Tây Nguyên), nên độ chính xác ngoài thực địa có thể thấp hơn số liệu ở trên.
- **Ảnh vườn chụp xa, nền nhiều lá vẫn ngoài phân bố dữ liệu.** Model v1 (chưa có BRACOL) học lối tắt *nguyên lá có đốm tròn nhỏ ⇒ Phoma* vì ảnh đốm mắt cua khi đó chỉ có ảnh JMuBEN siêu cận: recall đốm mắt cua trên lá nguyên BRACOL = 0%. Bản này thêm BRACOL nên recall đó lên 95% (21 ảnh test). Nhưng một ảnh vườn đốm mắt cua (mặt trên lá, nhiều lá, nền đất) vẫn bị đoán sai và bị lớp OOD từ chối, vì cả 4 nguồn đều không có ảnh kiểu này. Cần bổ sung ảnh thực địa (ưu tiên vườn Việt Nam) rồi train lại.
- **Ảnh nhiều lá** được tách bằng leaf detector zero-shot (OWLv2) rồi phân loại từng lá. Bộ phân loại chưa từng học lá cắt từ ảnh vườn: trên ảnh thử nghiệm 5 lá, 4 lá bị đánh dấu OOD và 1 lá trông khoẻ bị đoán Phoma 99%. Kết quả từng lá vì vậy chỉ để tham khảo cho tới khi có dữ liệu thực địa gán nhãn theo lá.
- Một lá có thể mắc nhiều bệnh, nhưng model chỉ trả một nhãn chính (`labels_all` trong metadata chưa được dùng).
- Phát hiện OOD bằng energy score chỉ là heuristic. Ảnh lá cây khác có thể vẫn bị gắn một bệnh với độ tin cậy cao.
- Heatmap là CAM (lớp cuối) nên chỉ cho biết vùng ảnh ảnh hưởng tới dự đoán. Nó không phải bằng chứng bệnh lý.
- Tư vấn đi kèm dựa trên knowledge base **chưa được kiểm chứng**, xem [mvp.md §4](mvp.md#4-giới-hạn-cần-biết).
