# Ảnh thực địa (field test)

Bộ ảnh nhỏ chụp lá cà phê **ngoài vườn**. Dùng để kiểm tra model trên đúng loại ảnh người dùng sẽ gửi. Test set
thường (`dataset/test`) lấy từ cùng nguồn với train (lá trên giấy trắng, ảnh cận JMuBEN), nên không đo được
trường hợp này.

Chạy: `make field-test` (hoặc `PYTHONPATH=src python -m vision.field_eval`). Kết quả ghi vào
`reports/vision/field_test.json` và được đưa vào `docs/model-card.md`.

## Ảnh

- 11 ảnh nhóm gửi để thử (08/12/2026). Ít nhất ảnh 8 và 9 lấy từ trang web (có logo của trang).
- Ảnh nằm trong `images/` (có trong git từ 08/12/2026). Ảnh là của người khác, nên chỉ dùng nội bộ để test. Cột
  `md5` trong `labels.csv` giúp kiểm tra đúng ảnh.
- **Chỉ dùng để test, không bao giờ dùng để train hay làm nền augment.** Nếu dùng, số liệu trên bộ này mất ý nghĩa.

## Nhãn (`labels.csv`)

| Cột | Ý nghĩa |
|---|---|
| `expected` | Nhãn đúng: 1 trong 5 lớp; `unknown` = không thuộc 5 lớp (model nên từ chối); `unsure` = không xác định được bệnh từ ảnh (không chấm điểm, chỉ báo cáo) |
| `accept` | Nhãn khác cũng tính là đúng, ngăn bằng `;` (lá mắc 2 bệnh) |
| `confirmed` | `yes` khi đã được người có chuyên môn xác nhận |
| `note` | Mô tả ngắn những gì thấy trên ảnh |

**Toàn bộ nhãn hiện tại là nhãn tạm (`confirmed = no`).** Nhãn được gán bằng cách nhìn ảnh, không phải chẩn đoán
của chuyên gia. Cần cán bộ BVTV / khuyến nông xác nhận rồi đổi `confirmed` thành `yes`.

## Cách chấm

- Ảnh có `expected` là một lớp bệnh: **đúng** nếu model trả một nhãn trong `expected`/`accept`; **từ chối** nếu
  model trả `unknown`; **sai** nếu model trả nhãn bệnh khác.
- Ảnh `unknown`: đúng nếu model trả `unknown`, còn lại là sai.
- Chỉ số quan trọng nhất là **sai**: model tự tin đưa ra một bệnh sai. Từ chối thì người dùng còn biết để hỏi
  chuyên gia.

Thêm ảnh: chép vào `images/`, thêm một dòng vào `labels.csv` kèm `md5`. Bộ này càng lớn thì số liệu càng có ý nghĩa.
11 ảnh chỉ đủ để thấy lỗi lớn.
