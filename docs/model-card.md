# Model card – CoffeeDoc Vision

> Sinh tự động bởi `scripts/model_card.py` từ `models/vision/model_meta.json` và `reports/vision/benchmark.json`. Không sửa tay.

## Tổng quan

| | |
|---|---|
| Phiên bản | `efficientnet_b0-20261208-f303eeaf` |
| Kiến trúc | efficientnet_b0 (pretrained ImageNet, fine-tune toàn bộ), đầu vào 224×224 |
| Lớp | healthy, rust, miner, phoma, cercospora (+ `unknown` khi không chắc chắn) |
| Epoch tốt nhất | 7 (early stopping theo val macro-F1) |
| Temperature | 0.70 |
| Ngưỡng | confidence < 0.6 hoặc energy > -2.118 (p95 val) → `unknown` |
| MLflow run | `f303eeaf576d4e168ce50448b17d07fc` (`mlflow.db`) |

**Mục đích:** gợi ý bệnh trên ảnh một lá cà phê cho nông dân và cán bộ khuyến nông, kèm tư vấn từ knowledge base. **Không dùng** để thay thế chẩn đoán của chuyên gia, cho cây trồng khác, hay cho bệnh ngoài 5 lớp trên.

## Dữ liệu

Dataset gộp trong `dataset/` (xem [dataset/README.md](../dataset/README.md), [eda-summary](data/eda-summary.md)). Split được chia theo nhóm ảnh gần trùng nên không bị rò rỉ giữa train/val/test. Nhóm gần trùng được gom lại bằng ORB + RANSAC (08/12/2026) để bắt các bản sao bị dịch, zoom hoặc đổi màu. Kiểm tra độc lập: 0/3.426 ảnh val/test trùng cảnh với ảnh train. Test set của coffee-leaf-diseases là test set gốc của nguồn.

## Kết quả (sau temperature scaling)

| Split | n | Accuracy | Macro-F1 | Loss (CE) | ECE |
|---|---|---|---|---|---|
| train (eval transform) | 7464 | 98.3% | 0.977 | 0.168 | 0.036 |
| val | 1474 | 93.6% | 0.921 | 0.293 | 0.020 |
| test | 1952 | 94.6% | 0.913 | 0.273 | 0.029 (trước calibration 0.111) |

Loss là cross-entropy thường (không label smoothing, không trọng số lớp), tính trên ảnh không augment.
Accuracy trên train cao hơn test 3.7 điểm %. Model khớp train tốt hơn ảnh mới (bình thường khi fine-tune), nhưng không học thuộc: train chưa đạt 100%, và model được chọn theo val macro-F1 (early stopping).

### Theo lớp (test)

| Lớp | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| healthy | 0.994 | 1.000 | 0.997 | 329 |
| rust | 0.970 | 0.931 | 0.950 | 449 |
| miner | 0.992 | 0.909 | 0.949 | 681 |
| phoma | 0.933 | 0.983 | 0.957 | 412 |
| cercospora | 0.576 | 0.938 | 0.714 | 81 |

### Ma trận nhầm lẫn (test; hàng = nhãn thật, cột = dự đoán)

| | healthy | rust | miner | phoma | cercospora |
|---|---|---|---|---|---|
| **healthy** | 329 | 0 | 0 | 0 | 0 |
| **rust** | 1 | 418 | 2 | 0 | 28 |
| **miner** | 0 | 12 | 619 | 27 | 23 |
| **phoma** | 0 | 0 | 2 | 405 | 5 |
| **cercospora** | 1 | 1 | 1 | 2 | 76 |

### Theo nguồn ảnh (slice analysis, test)

| Nguồn | n | Accuracy | Macro-F1 |
|---|---|---|---|
| BRACOL (Brazil, nguyên lá nền trắng + crop vết bệnh) | 583 | 93.0% | 0.914 |
| coffee-leaf-diseases (Brazil, nền trắng) | 824 | 95.1% | 0.954 |
| JMuBEN (Kenya, ảnh hiện trường) | 283 | 97.9% | 0.959 |
| JMuBEN2 (Kenya, lá khoẻ + sâu vẽ bùa) | 262 | 93.1% | 0.981 |

Macro-F1 theo nguồn chỉ tính trên các lớp có mặt trong nguồn đó. Ví dụ JMuBEN chỉ có 3 bệnh, JMuBEN2 chỉ có lá khoẻ và sâu vẽ bùa.

## Hành vi khi serve (ONNX Runtime CPU)

| | |
|---|---|
| Độ trễ predict, batch 1, không heatmap | p50 4.4 ms · p95 5.4 ms |
| Độ trễ predict, có heatmap | p50 8.4 ms · p95 12.9 ms |
| Tỉ lệ trả lời (không phải `unknown`) trên test | 91.1% |
| Accuracy trên ảnh được trả lời | 97.4% |
| Tỉ lệ ảnh test bị gắn OOD | 8.2% |
| Ảnh tổng hợp không phải lá (nhiễu, màu phẳng, sọc...) bị từ chối | 80.0% |

Tỉ lệ trả lời theo nguồn: BRACOL (Brazil, nguyên lá nền trắng + crop vết bệnh) 91.9%, coffee-leaf-diseases (Brazil, nền trắng) 95.3%, JMuBEN (Kenya, ảnh hiện trường) 88.0%, JMuBEN2 (Kenya, lá khoẻ + sâu vẽ bùa) 79.4%.

Chi tiết từng ảnh tổng hợp:

| Ảnh | Nhãn | Confidence | OOD |
|---|---|---|---|
| noise | miner | 1.00 | False |
| flat_gray | unknown | 0.30 | True |
| flat_blue | unknown | 0.30 | True |
| stripes | unknown | 0.34 | True |
| gradient | unknown | 0.55 | True |

## Ảnh thực địa ([datasets/field_test](../datasets/field_test/README.md))

11 ảnh chụp ngoài vườn, không thuộc nguồn nào trong train. **Nhãn chưa được chuyên gia xác nhận** (0/11 đã xác nhận) và bộ ảnh rất nhỏ, nên chỉ dùng để thấy lỗi lớn. Leaf detector: không (cả ảnh được coi là một lá).

Chấm 8 ảnh có nhãn rõ: **đúng 3**, từ chối (`unknown`) 2, **sai 3** (tự tin đưa ra một bệnh sai).

| Ảnh | Nhãn (tạm) | Model | Confidence | Kết quả |
|---|---|---|---|---|
| field_01.png | healthy | unknown | 0.77 | từ chối |
| field_02.png | healthy | phoma | 0.98 | **sai** |
| field_03.png | cercospora | phoma | 0.96 | **sai** |
| field_04.png | unsure | phoma | 0.92 | không chấm |
| field_05.png | rust | unknown | 0.38 | từ chối |
| field_06.png | rust | rust | 0.86 | đúng |
| field_07.png | unsure | phoma | 0.91 | không chấm |
| field_08.png | unknown | unknown | 0.91 | đúng |
| field_09.png | unsure | unknown | 0.59 | không chấm |
| field_10.png | cercospora | phoma | 0.90 | **sai** |
| field_11.png | rust | rust | 0.95 | đúng |

## Giới hạn và rủi ro

- Ảnh train chủ yếu đến từ Kenya (JMuBEN) và Brazil (nền trắng). Chưa có ảnh vườn cà phê Việt Nam (Robusta, Tây Nguyên), nên độ chính xác ngoài thực địa có thể thấp hơn số liệu ở trên.
- **Ảnh chụp ngoài vườn vẫn là điểm yếu lớn nhất.** Trong dữ liệu train, ảnh kiểu vườn duy nhất là ảnh Phoma của JMuBEN, còn lá khoẻ đều nằm trên giấy trắng. Vì vậy model trước đây coi *nền vườn ⇒ Phoma*: trên 11 ảnh thực địa nó đoán sai 6/8 ảnh, phần lớn là Phoma với confidence > 0,9. Bản này train thêm với bước thay nền (`train.background_swap`, [src/vision/background.py](../src/vision/background.py)): lá trên giấy được đưa vào cảnh vườn tổng hợp. Kết quả: sai 3/8, đúng 3/8. Trên lá test chuyển sang nền vườn, accuracy tăng từ 33% lên 88% (bộ này dùng cùng cách tạo nền với lúc train nên hơi lạc quan). Vẫn còn sai: lá khoẻ chụp mặt trên, bóng nước và đốm mắt cua trên cây con bị đoán Phoma. Dữ liệu train gần như không có mặt trên lá chụp ngoài trời, ngoài ảnh JMuBEN. Cần ảnh thực địa có nhãn (ưu tiên vườn Việt Nam).
- **Precision của đốm mắt cua (cercospora) thấp.** Model hay gán nhầm sang lớp này, có thể vì đây là lớp ít ảnh nhất nên được tăng trọng số khi train. Ảnh bị gán nhầm chủ yếu là lá BRACOL có nhãn chính gỉ sắt hoặc sâu vẽ bùa. Lá BRACOL thường mắc nhiều bệnh nhưng chỉ có một nhãn chính. Kết quả đốm mắt cua cần được người xem lại ảnh xác nhận. Recall đốm mắt cua trên lá nguyên BRACOL: 16/18 ảnh test.
- **Số liệu JMuBEN2 chỉ đo trên vài cảnh.** 1.701 ảnh JMuBEN2 thực ra chỉ là 44 cảnh, đã được augment sẵn. Test có 5 cảnh, val có 8 cảnh. Hầu hết lỗi trên nguồn này đến từ một cảnh, nên accuracy theo nguồn JMuBEN2 dao động mạnh và không đại diện cho ảnh mới.
- **Ảnh nhiều lá** được tách bằng leaf detector zero-shot (OWLv2) rồi phân loại từng lá. Bộ phân loại chưa từng học lá cắt từ ảnh vườn: trên ảnh thử nghiệm 5 lá, 4 lá bị đánh dấu OOD và 1 lá trông khoẻ bị đoán Phoma 99%. Kết quả từng lá vì vậy chỉ để tham khảo cho tới khi có dữ liệu thực địa gán nhãn theo lá.
- Một lá có thể mắc nhiều bệnh, nhưng model chỉ trả một nhãn chính (`labels_all` trong metadata chưa được dùng).
- Phát hiện OOD bằng energy score chỉ là heuristic. Ảnh lá cây khác có thể vẫn bị gắn một bệnh với độ tin cậy cao.
- Heatmap là CAM (lớp cuối) nên chỉ cho biết vùng ảnh ảnh hưởng tới dự đoán. Nó không phải bằng chứng bệnh lý.
- Tư vấn đi kèm dựa trên knowledge base **chưa được kiểm chứng**, xem [mvp.md §4](mvp.md#4-giới-hạn-cần-biết).
