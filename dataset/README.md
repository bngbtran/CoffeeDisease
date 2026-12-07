# CoffeeDoc dataset (merged, ready to train)

Một dataset duy nhất, gộp từ 3 nguồn (JMuBEN/JMuBEN2, Kaggle coffee-leaf-diseases, BRACOL), đã clean và chia sẵn train/val/test.
Tạo bởi [`src/data/build_dataset.py`](../src/data/build_dataset.py) dựa trên kết quả EDA ([docs/data/eda-summary.md](../docs/data/eda-summary.md)),
sau đó gộp thêm BRACOL bằng [`src/data/add_bracol.py`](../src/data/add_bracol.py) (07/12/2026, xem mục *BRACOL* bên dưới).
Nguồn gốc và giấy phép: [PROVENANCE.md](PROVENANCE.md).

Ảnh **không nằm trong git** (~140 MB). Repo chỉ chứa `metadata.csv`, `manifest.csv.gz` và tài liệu.

## Cấu trúc

```
dataset/
├── train/<label>/*.jpg     7.427 ảnh (68%)
├── val/<label>/*.jpg       1.487 ảnh (14%)
├── test/<label>/*.jpg      1.976 ảnh (18%)
├── metadata.csv            1 dòng / ảnh (xem bên dưới)
├── manifest.csv.gz         SHA-256 từng file để kiểm tra bản local
├── README.md, PROVENANCE.md
```

- `<label>` ∈ `healthy`, `rust`, `cercospora`, `phoma`, `miner` (5 lớp, khớp `DiseasePrediction.label`).
- Mọi ảnh là **JPEG RGB 224×224**, không EXIF. Đọc trực tiếp bằng `torchvision.datasets.ImageFolder("dataset/train")`.

## Thành phần

| Nhãn | train | val | test | Tổng | JMuBEN/JMuBEN2 | coffee-leaf-diseases | BRACOL | Nhóm |
|---|---|---|---|---|---|---|---|---|
| healthy | 897 | 176 | 317 | 1.390 | 62 | 800 | 528 | 404 |
| rust | 1.996 | 396 | 466 | 2.858 | 1.042 | 680 | 1.136 | 1.086 |
| cercospora | 532 | 105 | 104 | 741 | 322 | 0 | 419 | 302 |
| phoma | 1.700 | 331 | 428 | 2.459 | 691 | 968 | 800 | 634 |
| miner | 2.302 | 479 | 661 | 3.442 | 1.639 | 880 | 923 | 850 |
| **Tổng** | **7.427** | **1.487** | **1.976** | **10.890** | 3.756 | 3.328 | 3.806 | 3.061 |

Bản trước khi thêm BRACOL (7.084 ảnh, cercospora chỉ 322 ảnh JMuBEN) được dùng cho model v1 (`efficientnet_b0-20261207-05cf59d8`).

## Cách tạo (quyết định đã chốt)

| Bước | Quyết định |
|---|---|
| Nhãn | `Cerscospora` → `cercospora`, `Leaf rust` → `rust`; tên thư mục khác giữ nguyên dạng chữ thường |
| Khử trùng | JMuBEN/JMuBEN2: giữ **1 file mỗi MD5** (58.549 → 3.756). Các bản lật/xoay/chỉnh màu khác MD5 vẫn giữ |
| Nhóm trùng (`group`) | pHash bất biến lật/xoay, Hamming ≤ 4. **Mọi ảnh cùng nhóm nằm chung 1 split**, không có rò rỉ train ↔ val/test |
| Chia JMuBEN | Phân tầng theo nhãn, chia theo nhóm 70/15/15, seed 42 |
| Chia coffee-leaf-diseases | Giữ split gốc: `test` gốc → test; `train` gốc → train/val 85/15 theo nhóm (4 ảnh lật/xoay của mỗi lá luôn đi cùng nhau) |
| 2 phiên bản coffee-leaf-diseases | Mỗi ảnh xuất **2 bản** cùng nhóm: `full` = nguyên lá, pad vuông bằng màu nền giấy; `crop` = khung vuông cận cảnh quanh vết bệnh của nhãn chính (lá khoẻ: giữa lá), xác định bằng mask |
| Ảnh 2 bệnh (miner+rust, 60 ảnh) | Giữ. `label` = bệnh có diện tích vết lớn hơn trong mask (miner 40, rust 20); `labels_all` ghi đủ. Với bản `crop`, `labels_all` chỉ ghi bệnh thực sự nằm trong khung (20 crop chỉ còn 1 bệnh) |
| Ảnh JMuBEN không vuông (cạnh dài 256) | Crop vuông giữa ảnh (không pad gương vì tạo hoa văn giả, không kéo giãn) |
| Kích thước | Resize về 224×224 (Lanczos), JPEG chất lượng 95, xoá EXIF |
| Ảnh mờ / tối / quá sáng | **Không loại**, chỉ gắn cờ `flag_*` trong metadata (ngưỡng = phân vị 1%/99% của JMuBEN) |
| Mask | Chỉ dùng để crop, không đưa vào dataset |
| BRACOL (thêm sau) | `full` = nguyên lá 512×256 trên nền trắng, pad vuông bằng màu nền; `symptom` = ảnh crop vết bệnh do tác giả cắt sẵn (file `<id lá>_x_y_w_h.jpg`), **luôn cùng split và cùng nhóm với lá gốc**. 62 lá không có nhãn bệnh chính (`predominant_stress = 5`) không xuất ra nhưng vẫn được chia split để crop của chúng đi theo. 9 crop không có lá gốc bị bỏ. Lá chia theo nhóm 70/15/15, seed 42. So pHash với toàn bộ ảnh đã có: **0 ảnh trùng** (gần nhất cách 6, là 2 lá khác nhau) |

## `metadata.csv`

| Cột | Ý nghĩa |
|---|---|
| `path` | Đường dẫn ảnh, tương đối với `dataset/` |
| `split`, `label` | train/val/test và nhãn chính (= tên thư mục) |
| `labels_all` | Tất cả bệnh có trên ảnh, nối bằng `+` (VD `miner+rust`) |
| `source` | `jmuben`, `jmuben2`, `cld` (coffee-leaf-diseases) hoặc `bracol` |
| `variant` | `orig` (JMuBEN), `full` hoặc `crop` (coffee-leaf-diseases), `full` hoặc `symptom` (BRACOL) |
| `group` | Nhóm ảnh gần trùng (cùng ảnh gốc). Dùng cho GroupKFold nếu cần cross-validation |
| `orig_relpath`, `orig_md5`, `orig_width`, `orig_height` | File gốc trong bộ dữ liệu nguồn |
| `flag_too_dark`, `flag_too_bright`, `flag_low_contrast`, `flag_blurry` | Cờ chất lượng (BRACOL: ngưỡng phân vị 1%/99% của dataset trước khi thêm) |

## Lưu ý khi train

- **Mất cân bằng:** miner 3.442 so với cercospora 741 (4,6 lần; trước BRACOL là 7,8 lần). Dùng class weight hoặc `WeightedRandomSampler`; báo cáo macro-F1 và recall từng lớp.
- **Trước BRACOL, Cercospora chỉ có ảnh JMuBEN siêu cận** (79 ảnh gốc). Model v1 đã học đúng lối tắt này: ảnh vườn chụp nguyên lá đốm mắt cua bị đoán Phoma 98% (xem [model card](../docs/model-card.md)). BRACOL bổ sung 147 lá nguyên + 272 crop Cercospora. Vẫn nên xem kết quả theo `source`.
- **Shortcut màu sắc** (EDA mục 7): dùng color jitter mạnh, kiểm tra Grad-CAM.
- **Chỉ số theo nguồn:** báo cáo riêng `test` của JMuBEN và `test` của coffee-leaf-diseases (lọc theo `source`), vì 2 kiểu ảnh rất khác nhau.
- Nhiều ảnh JMuBEN vẫn là bản lật/chỉnh màu của nhau (3.756 file từ khoảng 1.066 ảnh gốc). Không cần augment lật/xoay thêm quá nhiều.

## Kiểm tra bản local

```bash
python -m data.provenance verify   # phải in "-> OK"
python -m data.provenance lock     # (tuỳ chọn) bật read-only
```
