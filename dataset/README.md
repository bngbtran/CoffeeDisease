# CoffeeDoc dataset (merged, ready to train)

Một dataset duy nhất, gộp từ 2 nguồn (JMuBEN/JMuBEN2 và Kaggle coffee-leaf-diseases), đã clean và chia sẵn train/val/test.
Tạo bởi [`src/data/build_dataset.py`](../src/data/build_dataset.py) dựa trên kết quả EDA ([docs/data/eda-summary.md](../docs/data/eda-summary.md)).
Nguồn gốc và giấy phép: [PROVENANCE.md](PROVENANCE.md).

Ảnh **không nằm trong git** (~95 MB). Repo chỉ chứa `metadata.csv`, `manifest.csv.gz` và tài liệu.

## Cấu trúc

```
dataset/
├── train/<label>/*.jpg     4.776 ảnh (67%)
├── val/<label>/*.jpg         948 ảnh (13%)
├── test/<label>/*.jpg      1.360 ảnh (19%)
├── metadata.csv            1 dòng / ảnh (xem bên dưới)
├── manifest.csv.gz         SHA-256 từng file để kiểm tra bản local
├── README.md, PROVENANCE.md
```

- `<label>` ∈ `healthy`, `rust`, `cercospora`, `phoma`, `miner` (5 lớp, khớp `DiseasePrediction.label`).
- Mọi ảnh là **JPEG RGB 224×224**, không EXIF. Đọc trực tiếp bằng `torchvision.datasets.ImageFolder("dataset/train")`.

## Thành phần

| Nhãn | train | val | test | Tổng | Từ JMuBEN/JMuBEN2 | Từ coffee-leaf-diseases | Ảnh gốc (nhóm) |
|---|---|---|---|---|---|---|---|
| healthy | 522 | 98 | 242 | 862 | 62 | 800 | 112 |
| rust | 1.210 | 236 | 276 | 1.722 | 1.042 | 680 | 553 |
| cercospora | 225 | 48 | 49 | 322 | 322 | 0 | 79 |
| phoma | 1.141 | 224 | 294 | 1.659 | 691 | 968 | 301 |
| miner | 1.678 | 342 | 499 | 2.519 | 1.639 | 880 | 437 |
| **Tổng** | **4.776** | **948** | **1.360** | **7.084** | 3.756 | 3.328 | 1.482 |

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

## `metadata.csv`

| Cột | Ý nghĩa |
|---|---|
| `path` | Đường dẫn ảnh, tương đối với `dataset/` |
| `split`, `label` | train/val/test và nhãn chính (= tên thư mục) |
| `labels_all` | Tất cả bệnh có trên ảnh, nối bằng `+` (VD `miner+rust`) |
| `source` | `jmuben`, `jmuben2` hoặc `cld` (coffee-leaf-diseases) |
| `variant` | `orig` (JMuBEN), `full` hoặc `crop` (coffee-leaf-diseases) |
| `group` | Nhóm ảnh gần trùng (cùng ảnh gốc). Dùng cho GroupKFold nếu cần cross-validation |
| `orig_relpath`, `orig_md5`, `orig_width`, `orig_height` | File gốc trong bộ dữ liệu nguồn |
| `flag_too_dark`, `flag_too_bright`, `flag_low_contrast`, `flag_blurry` | Cờ chất lượng (chỉ tính cho JMuBEN) |

## Lưu ý khi train

- **Mất cân bằng:** miner 2.519 so với cercospora 322 (7,8 lần). Dùng class weight hoặc `WeightedRandomSampler`; báo cáo macro-F1 và recall từng lớp.
- **Cercospora chỉ có ảnh JMuBEN** (79 ảnh gốc), các lớp khác có cả 2 kiểu ảnh. Model có thể học "ảnh cận cảnh ngoài vườn ⇒ không phải lá nguyên"; nên xem kết quả theo `source` (cột trong metadata).
- **Shortcut màu sắc** (EDA mục 7): dùng color jitter mạnh, kiểm tra Grad-CAM.
- **Chỉ số theo nguồn:** báo cáo riêng `test` của JMuBEN và `test` của coffee-leaf-diseases (lọc theo `source`), vì 2 kiểu ảnh rất khác nhau.
- Nhiều ảnh JMuBEN vẫn là bản lật/chỉnh màu của nhau (3.756 file từ khoảng 1.066 ảnh gốc). Không cần augment lật/xoay thêm quá nhiều.

## Kiểm tra bản local

```bash
python -m data.provenance verify   # phải in "-> OK"
python -m data.provenance lock     # (tuỳ chọn) bật read-only
```
