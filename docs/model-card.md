# Model card – CoffeeDoc Vision

> Sinh tự động bởi `scripts/model_card.py` từ `models/vision/model_meta.json` và `reports/vision/benchmark.json`. Không sửa tay.

## Tổng quan

| | |
|---|---|
| Phiên bản | `efficientnet_b0-20261209-a9a4fe5b` |
| Kiến trúc | efficientnet_b0 (pretrained ImageNet, fine-tune toàn bộ), đầu vào 224×224 |
| Lớp | healthy, rust, miner, phoma, cercospora (+ `unknown` khi không chắc chắn) |
| Epoch tốt nhất | 8 (early stopping theo val macro-F1) |
| Temperature | 0.60 |
| Ngưỡng | confidence < 0.6 hoặc energy > -1.927 (p95 val) → `unknown` |
| MLflow run | `a9a4fe5be0c44e13a91bf9271ae5fd1f` (`mlflow.db`) |

**Mục đích:** gợi ý bệnh trên ảnh một lá cà phê cho nông dân và cán bộ khuyến nông, kèm tư vấn từ knowledge base. **Không dùng** để thay thế chẩn đoán của chuyên gia, cho cây trồng khác, hay cho bệnh ngoài 5 lớp trên.

## Dữ liệu

Dataset gộp trong `dataset/` (xem [dataset/README.md](../dataset/README.md), [eda-summary](data/eda-summary.md)). Split được chia theo nhóm ảnh gần trùng nên không bị rò rỉ giữa train/val/test. Nhóm gần trùng được gom lại bằng ORB + RANSAC (08/12/2026) để bắt các bản sao bị dịch, zoom hoặc đổi màu. Kiểm tra độc lập: 0/3.426 ảnh val/test trùng cảnh với ảnh train. Test set của coffee-leaf-diseases là test set gốc của nguồn.

## Kết quả (sau temperature scaling)

| Split | n | Accuracy | Macro-F1 | Loss (CE) | ECE |
|---|---|---|---|---|---|
| train (eval transform) | 7464 | 98.8% | 0.982 | 0.163 | 0.019 |
| val | 1474 | 94.9% | 0.933 | 0.271 | 0.018 |
| test | 1952 | 94.3% | 0.913 | 0.269 | 0.022 (trước calibration 0.113) |

Loss là cross-entropy thường (không label smoothing, không trọng số lớp), tính trên ảnh không augment.
Accuracy trên train cao hơn test 4.5 điểm %. Model khớp train tốt hơn ảnh mới (bình thường khi fine-tune), nhưng không học thuộc: train chưa đạt 100%, và model được chọn theo val macro-F1 (early stopping).

### Theo lớp (test)

| Lớp | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| healthy | 0.985 | 0.997 | 0.991 | 329 |
| rust | 0.935 | 0.964 | 0.950 | 449 |
| miner | 0.986 | 0.913 | 0.948 | 681 |
| phoma | 0.955 | 0.922 | 0.938 | 412 |
| cercospora | 0.606 | 0.951 | 0.740 | 81 |

### Ma trận nhầm lẫn (test; hàng = nhãn thật, cột = dự đoán)

| | healthy | rust | miner | phoma | cercospora |
|---|---|---|---|---|---|
| **healthy** | 328 | 1 | 0 | 0 | 0 |
| **rust** | 0 | 433 | 0 | 0 | 16 |
| **miner** | 4 | 15 | 622 | 17 | 23 |
| **phoma** | 0 | 12 | 9 | 380 | 11 |
| **cercospora** | 1 | 2 | 0 | 1 | 77 |

### Theo nguồn ảnh (slice analysis, test)

| Nguồn | n | Accuracy | Macro-F1 |
|---|---|---|---|
| BRACOL (Brazil, nguyên lá nền trắng + crop vết bệnh) | 583 | 93.5% | 0.922 |
| coffee-leaf-diseases (Brazil, nền trắng) | 824 | 96.8% | 0.969 |
| JMuBEN (Kenya, ảnh hiện trường) | 283 | 91.5% | 0.900 |
| JMuBEN2 (Kenya, lá khoẻ + sâu vẽ bùa) | 262 | 90.8% | 0.975 |

Macro-F1 theo nguồn chỉ tính trên các lớp có mặt trong nguồn đó. Ví dụ JMuBEN chỉ có 3 bệnh, JMuBEN2 chỉ có lá khoẻ và sâu vẽ bùa.

## Hành vi khi serve (ONNX Runtime CPU)

| | |
|---|---|
| Độ trễ predict, batch 1, không heatmap | p50 10.5 ms · p95 13.2 ms |
| Độ trễ predict, có heatmap | p50 15.0 ms · p95 24.3 ms |
| Tỉ lệ trả lời (không phải `unknown`) trên test | 92.8% |
| Accuracy trên ảnh được trả lời | 97.8% |
| Tỉ lệ ảnh test bị gắn OOD | 6.6% |
| Ảnh tổng hợp không phải lá (nhiễu, màu phẳng, sọc...) bị từ chối | 100.0% |

Tỉ lệ trả lời theo nguồn: BRACOL (Brazil, nguyên lá nền trắng + crop vết bệnh) 93.3%, coffee-leaf-diseases (Brazil, nền trắng) 97.0%, JMuBEN (Kenya, ảnh hiện trường) 92.2%, JMuBEN2 (Kenya, lá khoẻ + sâu vẽ bùa) 79.4%.

Chi tiết từng ảnh tổng hợp:

| Ảnh | Nhãn | Confidence | OOD |
|---|---|---|---|
| noise | unknown | 1.00 | True |
| flat_gray | unknown | 0.44 | True |
| flat_blue | unknown | 0.69 | True |
| stripes | unknown | 0.70 | True |
| gradient | unknown | 0.82 | True |

## Ảnh thực địa ([datasets/field_test](../datasets/field_test/README.md))

11 ảnh chụp ngoài vườn, không thuộc nguồn nào trong train. **Nhãn chưa được chuyên gia xác nhận** (0/11 đã xác nhận) và bộ ảnh rất nhỏ, nên chỉ dùng để thấy lỗi lớn. Leaf segmenter: có (từng lá được cắt khỏi nền rồi mới phân loại).

Chấm 8 ảnh có nhãn rõ: **đúng 6**, từ chối (`unknown`) 0, **sai 2** (tự tin đưa ra một bệnh sai).

| Ảnh | Nhãn (tạm) | Model | Confidence | Kết quả |
|---|---|---|---|---|
| field_01.png | healthy | healthy | 0.99 | đúng |
| field_02.png | healthy | healthy | 0.93 | đúng |
| field_03.png | cercospora | cercospora | 0.98 | đúng |
| field_04.png | unsure | phoma | 0.89 | không chấm |
| field_05.png | rust | rust | 0.82 | đúng |
| field_06.png | rust | rust | 0.97 | đúng |
| field_07.png | unsure | rust | 0.84 | không chấm |
| field_08.png | unknown | phoma | 0.97 | **sai** |
| field_09.png | unsure | phoma | 0.98 | không chấm |
| field_10.png | cercospora | rust | 0.95 | **sai** |
| field_11.png | rust | rust | 0.97 | đúng |

## Giới hạn và rủi ro

- Ảnh train chủ yếu đến từ Kenya (JMuBEN) và Brazil (nền trắng). Chưa có ảnh vườn cà phê Việt Nam (Robusta, Tây Nguyên), nên độ chính xác ngoài thực địa có thể thấp hơn số liệu ở trên.
- **Ảnh chụp ngoài vườn vẫn là điểm yếu lớn nhất.** Trong dữ liệu train, ảnh kiểu vườn duy nhất là ảnh Phoma của JMuBEN, còn lá khoẻ đều nằm trên giấy trắng. Vì vậy model trước đây coi *nền vườn ⇒ Phoma*: trên 11 ảnh thực địa nó đoán sai 6/8 ảnh, phần lớn là Phoma với confidence > 0,9. Bản này train thêm với bước thay nền (`train.background_swap`, [src/vision/background.py](../src/vision/background.py)): lá trên giấy được đưa vào cảnh vườn tổng hợp (sai 3/8, đúng 3/8). Bản hiện tại train thêm với lá cắt khỏi nền (`train.leaf_mask`, nền phẳng giống lúc leaf segmenter cắt lá khi serve). Qua segmenter: đúng 5/8, sai 1/8; không có segmenter (cả ảnh): đúng 3/8, sai 2/8. Đổi lại, accuracy trên ảnh cận cảnh JMuBEN giảm từ 0,98 xuống 0,92 so với bản trước (f303eeaf). Vẫn còn sai: lá khoẻ chụp mặt trên, bóng nước và đốm mắt cua trên cây con bị đoán Phoma. Dữ liệu train gần như không có mặt trên lá chụp ngoài trời, ngoài ảnh JMuBEN. Cần ảnh thực địa có nhãn (ưu tiên vườn Việt Nam).
- **Precision của đốm mắt cua (cercospora) thấp.** Model hay gán nhầm sang lớp này, có thể vì đây là lớp ít ảnh nhất nên được tăng trọng số khi train. Ảnh bị gán nhầm chủ yếu là lá BRACOL có nhãn chính gỉ sắt hoặc sâu vẽ bùa. Lá BRACOL thường mắc nhiều bệnh nhưng chỉ có một nhãn chính. Kết quả đốm mắt cua cần được người xem lại ảnh xác nhận. Recall đốm mắt cua trên lá nguyên BRACOL: 16/18 ảnh test.
- **Số liệu JMuBEN2 chỉ đo trên vài cảnh.** 1.701 ảnh JMuBEN2 thực ra chỉ là 44 cảnh, đã được augment sẵn. Test có 5 cảnh, val có 8 cảnh. Hầu hết lỗi trên nguồn này đến từ một cảnh, nên accuracy theo nguồn JMuBEN2 dao động mạnh và không đại diện cho ảnh mới.
- **Ảnh nhiều lá**: lá được tìm bằng leaf segmenter YOLO11n-seg (train trên ảnh vườn BRACOT, CC BY 4.0; weights tạo bằng Ultralytics, AGPL-3.0), các lá nó bỏ sót được SAM 2.1 tiny (Apache-2.0) tách thêm (`src/vision/sam_leaves.py`, ~10–20 s/ảnh trên CPU). Mỗi lá được cắt khỏi nền rồi phân loại riêng và luôn nhận nhãn khả năng cao nhất; khoảng 2/3 số lá tìm được khác ảnh train (OOD) hoặc dưới ngưỡng tin cậy, các lá này được đánh dấu *chưa chắc*. Kết quả từng lá chỉ để tham khảo cho tới khi có dữ liệu thực địa gán nhãn theo lá.
- Một lá có thể mắc nhiều bệnh, nhưng model này (head softmax) chỉ trả một nhãn chính. Đã thử head multi-label (`--multilabel`, học theo `labels_all`): tìm đủ cả hai bệnh trên 50% lá có hai bệnh, nhưng quá tự tin khi chạy không có segmenter (sai 4/8 ảnh thực địa) nên chưa dùng.
- Phát hiện OOD bằng energy score chỉ là heuristic. Ảnh lá cây khác có thể vẫn bị gắn một bệnh với độ tin cậy cao.
- Heatmap là CAM (lớp cuối) nên chỉ cho biết vùng ảnh ảnh hưởng tới dự đoán. Nó không phải bằng chứng bệnh lý.
- Tư vấn đi kèm dựa trên knowledge base **chưa được kiểm chứng**, xem [mvp.md §4](mvp.md#4-giới-hạn-cần-biết).
