# CoffeeDoc dataset (merged, ready to train)

Một dataset duy nhất, gộp từ 3 nguồn (JMuBEN/JMuBEN2, Kaggle coffee-leaf-diseases, BRACOL), đã clean và chia sẵn train/val/test.
Tạo bởi [`src/data/build_dataset.py`](../src/data/build_dataset.py) dựa trên kết quả EDA ([docs/data/eda-summary.md](../docs/data/eda-summary.md)),
sau đó gộp thêm BRACOL bằng [`src/data/add_bracol.py`](../src/data/add_bracol.py) (07/12/2026, xem mục *BRACOL* bên dưới),
rồi **gom nhóm lại và chia lại split** bằng [`src/data/regroup.py`](../src/data/regroup.py) (08/12/2026, xem mục *Gom nhóm lại* bên dưới).
Nguồn gốc và giấy phép: [PROVENANCE.md](PROVENANCE.md).

Ảnh (~140 MB) **nằm trong git** từ 08/12/2026, cùng với `metadata.csv`, `near_duplicates.csv`, `manifest.csv.gz`,
`eda/` và tài liệu. Bản nén của cả thư mục là `datasets/dataset.zip` (Git LFS).

## Cấu trúc

```
dataset/
├── train/<label>/*.jpg     7.464 ảnh (68,5%)
├── val/<label>/*.jpg       1.474 ảnh (13,5%)
├── test/<label>/*.jpg      1.952 ảnh (17,9%)
├── metadata.csv            1 dòng / ảnh (xem bên dưới)
├── near_duplicates.csv     các cặp ảnh đã so khớp ORB khi gom nhóm lại (a, b, cos, inliers)
├── manifest.csv.gz         SHA-256 từng file để kiểm tra bản local
├── README.md, PROVENANCE.md
```

- `<label>` ∈ `healthy`, `rust`, `cercospora`, `phoma`, `miner` (5 lớp, khớp `DiseasePrediction.label`).
- Mọi ảnh là **JPEG RGB 224×224**, không EXIF. Đọc trực tiếp bằng `torchvision.datasets.ImageFolder("dataset/train")`.

## Thành phần

| Nhãn | train | val | test | Tổng | JMuBEN/JMuBEN2 | coffee-leaf-diseases | BRACOL | Nhóm |
|---|---|---|---|---|---|---|---|---|
| healthy | 875 | 186 | 329 | 1.390 | 62 | 800 | 528 | 378 |
| rust | 1.997 | 412 | 449 | 2.858 | 1.042 | 680 | 1.136 | 1.018 |
| cercospora | 574 | 86 | 81 | 741 | 322 | 0 | 419 | 260 |
| phoma | 1.726 | 321 | 412 | 2.459 | 691 | 968 | 800 | 451 |
| miner | 2.292 | 469 | 681 | 3.442 | 1.639 | 880 | 923 | 516 |
| **Tổng** | **7.464** | **1.474** | **1.952** | **10.890** | 3.756 | 3.328 | 3.806 | 2.406 |

Cột *Nhóm* đếm nhóm (sau khi gom lại) có ảnh mang nhãn đó; 184 nhóm có nhiều nhãn nên tổng các dòng lớn hơn 2.406.

Lịch sử: bản trước khi thêm BRACOL (7.084 ảnh) dùng cho model v1 (`efficientnet_b0-20261207-05cf59d8`); bản có BRACOL
nhưng chưa gom nhóm lại (train 7.427 / val 1.487 / test 1.976, 3.061 nhóm pHash) dùng cho model `efficientnet_b0-20261207-dabeea73`.
Hai model đó có điểm val/test bị thổi phồng do rò rỉ (mục *Gom nhóm lại*).

## Cách tạo (quyết định đã chốt)

| Bước | Quyết định |
|---|---|
| Nhãn | `Cerscospora` → `cercospora`, `Leaf rust` → `rust`; tên thư mục khác giữ nguyên dạng chữ thường |
| Khử trùng | JMuBEN/JMuBEN2: giữ **1 file mỗi MD5** (58.549 → 3.756). Các bản lật/xoay/chỉnh màu khác MD5 vẫn giữ |
| Nhóm trùng (`group_phash`) | pHash bất biến lật/xoay, Hamming ≤ 4. Chỉ bắt được bản giống hệt / lật / xoay, **không đủ** (xem *Gom nhóm lại*) |
| Chia JMuBEN | Phân tầng theo nhãn, chia theo nhóm 70/15/15, seed 42 |
| Chia coffee-leaf-diseases | Giữ split gốc: `test` gốc → test; `train` gốc → train/val 85/15 theo nhóm (4 ảnh lật/xoay của mỗi lá luôn đi cùng nhau) |
| 2 phiên bản coffee-leaf-diseases | Mỗi ảnh xuất **2 bản** cùng nhóm: `full` = nguyên lá, pad vuông bằng màu nền giấy; `crop` = khung vuông cận cảnh quanh vết bệnh của nhãn chính (lá khoẻ: giữa lá), xác định bằng mask |
| Ảnh 2 bệnh (miner+rust, 60 ảnh) | Giữ. `label` = bệnh có diện tích vết lớn hơn trong mask (miner 40, rust 20); `labels_all` ghi đủ. Với bản `crop`, `labels_all` chỉ ghi bệnh thực sự nằm trong khung (20 crop chỉ còn 1 bệnh) |
| Ảnh JMuBEN không vuông (cạnh dài 256) | Crop vuông giữa ảnh (không pad gương vì tạo hoa văn giả, không kéo giãn) |
| Kích thước | Resize về 224×224 (Lanczos), JPEG chất lượng 95, xoá EXIF |
| Ảnh mờ / tối / quá sáng | **Không loại**, chỉ gắn cờ `flag_*` trong metadata (ngưỡng = phân vị 1%/99% của JMuBEN) |
| Mask | Chỉ dùng để crop, không đưa vào dataset |
| BRACOL (thêm sau) | `full` = nguyên lá 512×256 trên nền trắng, pad vuông bằng màu nền; `symptom` = ảnh crop vết bệnh do tác giả cắt sẵn (file `<id lá>_x_y_w_h.jpg`), **luôn cùng split và cùng nhóm với lá gốc**. 62 lá không có nhãn bệnh chính (`predominant_stress = 5`) không xuất ra nhưng vẫn được chia split để crop của chúng đi theo. 9 crop không có lá gốc bị bỏ. Lá chia theo nhóm 70/15/15, seed 42. So pHash với toàn bộ ảnh đã có: 0 cặp ≤ 4. *Kết luận "không trùng" này sai: so khớp ORB khi gom nhóm lại cho thấy nhiều lá coffee-leaf-diseases chính là lá BRACOL (xem dưới)* |
| Gom nhóm lại (`group`), chia lại | `python -m data.regroup` (chi tiết ở mục dưới). **Mọi ảnh cùng nhóm nằm chung 1 split.** Quy tắc chia giữ nguyên: JMuBEN 70/15/15; coffee-leaf-diseases giữ test gốc, train gốc → train/val 85/15; BRACOL 70/15/15; phân tầng theo nhãn, seed 42. Nhóm có ảnh test gốc của coffee-leaf-diseases → test |

## Gom nhóm lại (08/12/2026)

**Vấn đề.** Kiểm tra lại split cũ bằng so khớp đặc trưng cục bộ (ORB + RANSAC) cho thấy pHash ≤ 4 bỏ sót các bản sao
bị **dịch, zoom hoặc đổi màu** của cùng một cảnh. Các bản này có sẵn trong JMuBEN/JMuBEN2 (bản augment của tác giả).
BRACOL còn có lá được chụp 2 lần ở 2 khoảng cách, và nhiều lá coffee-leaf-diseases là lá BRACOL đã cắt/thu nhỏ.
Ở split cũ, số ảnh val/test có một ảnh train **cùng cảnh** là:

| Nguồn | test | val |
|---|---|---|
| JMuBEN2 | 234/253 (92%) | 236/256 (92%) |
| JMuBEN | 123/307 (40%) | 112/308 (36%) |
| BRACOL | 5/616 | 4/539 |
| coffee-leaf-diseases | 6/800 | 6/384 |

Điểm test theo nguồn JMuBEN/JMuBEN2 của các model cũ vì vậy chủ yếu đo khả năng **nhớ ảnh**.

**Cách làm** ([`src/data/regroup.py`](../src/data/regroup.py), tham số trong `configs/data.yaml` → `regroup`):

1. Mỗi ảnh lấy 10 ảnh giống nhất **ngoài nhóm hiện tại** theo đặc trưng ImageNet (EfficientNet-B0).
2. Mỗi cặp ứng viên được so khớp ORB + RANSAC; đủ số inlier thì coi là cùng cảnh. Ngưỡng theo loại ảnh, lấy loại khắt khe hơn:
   `tile` (JMuBEN) 12, `crop` (crop vết bệnh) 30, `whole_leaf` (nguyên lá trên giấy) 25. Ngưỡng được chọn để cặp **khác nhãn**
   (gần như chắc chắn khác cảnh) nằm dưới ngưỡng, rồi kiểm tra bằng mắt.
3. Gộp nhóm pHash với các cặp đã xác minh (union-find). Lặp bước 1–3 tới khi không gộp thêm (4 vòng).
4. Chia lại split theo nhóm mới, di chuyển file, ghi `metadata.csv` và `near_duplicates.csv`.

**Kết quả.** 3.061 nhóm pHash → 2.406 nhóm, 4.107 ảnh đổi split so với bản cũ. 167 nhóm chứa cả ảnh BRACOL lẫn
coffee-leaf-diseases (1.981 ảnh). 24 ảnh train gốc của coffee-leaf-diseases chuyển sang test vì trùng một lá trong test gốc.
Kiểm tra độc lập bằng một model khác (ConvNeXt-tiny + ORB): **0/3.426** ảnh val/test cùng cảnh với một ảnh train
(split cũ: 726/3.463).

**Ảnh hưởng tới model.** EfficientNet-B0, cùng cấu hình, train trên mỗi split. Log nằm trong `reports/train/`
(`train_v2_oldsplit_gpu.log`, `train_v3.log`).

| | Split cũ | Split mới |
|---|---|---|
| Train, ảnh không augment | 98,4% | 98,7% |
| Val accuracy | 96,6% | 93,7% |
| Test accuracy / macro-F1 | 95,9% / 0,941 | **94,4% / 0,912** |
| Test cũ, chỉ ảnh **không** trùng cảnh với train (1.391 ảnh) | 94,9% / 0,927 | – |
| Test cũ, ảnh trùng cảnh với train (585 ảnh) | 98,3% | – |
| Test JMuBEN2 | 100% (243/253 ảnh trùng train) | 93,1% (5 cảnh) |

Điểm của split cũ cao hơn chủ yếu nhờ ảnh trùng. Trên phần test sạch, model cũ chỉ ngang model mới. Số liệu của split
mới là ước lượng trung thực hơn.

**Giới hạn.** Chuỗi pHash cũ đã gộp nhầm một số lá BRACOL khác nhau trên nền trắng vào cùng nhóm (184 nhóm có nhiều nhãn).
Việc này chỉ làm nhóm to hơn, không gây rò rỉ, nên được giữ nguyên.

Chạy lại: `make data-regroup` (cần torch; tự unlock → regroup → build manifest → lock). Kết quả chỉ phụ thuộc
`group_phash` và `near_duplicates.csv`, nên chạy lại không đổi gì. Đổi ngưỡng thì chạy với `--refresh`.

## `metadata.csv`

| Cột | Ý nghĩa |
|---|---|
| `path` | Đường dẫn ảnh, tương đối với `dataset/` |
| `split`, `label` | train/val/test và nhãn chính (= tên thư mục) |
| `labels_all` | Tất cả bệnh có trên ảnh, nối bằng `+` (VD `miner+rust`) |
| `source` | `jmuben`, `jmuben2`, `cld` (coffee-leaf-diseases) hoặc `bracol` |
| `variant` | `orig` (JMuBEN), `full` hoặc `crop` (coffee-leaf-diseases), `full` hoặc `symptom` (BRACOL) |
| `group` | Nhóm ảnh cùng cảnh sau khi gom lại (pHash + ORB). Split được chia theo cột này. Dùng cho GroupKFold nếu cần cross-validation |
| `group_phash` | Nhóm pHash ban đầu của bước build (đầu vào của `data.regroup`) |
| `orig_relpath`, `orig_md5`, `orig_width`, `orig_height` | File gốc trong bộ dữ liệu nguồn |
| `flag_too_dark`, `flag_too_bright`, `flag_low_contrast`, `flag_blurry` | Cờ chất lượng (BRACOL: ngưỡng phân vị 1%/99% của dataset trước khi thêm) |

## Lưu ý khi train

- **Mất cân bằng:** miner 3.442 so với cercospora 741 (4,6 lần; trước BRACOL là 7,8 lần). Dùng class weight hoặc `WeightedRandomSampler`; báo cáo macro-F1 và recall từng lớp.
- **Trước BRACOL, Cercospora chỉ có ảnh JMuBEN siêu cận** (79 ảnh gốc). Model v1 đã học đúng lối tắt này: ảnh vườn chụp nguyên lá đốm mắt cua bị đoán Phoma 98% (xem [model card](../docs/model-card.md)). BRACOL bổ sung 147 lá nguyên + 272 crop Cercospora. Vẫn nên xem kết quả theo `source`.
- **Shortcut màu sắc** (EDA mục 7): dùng color jitter mạnh, kiểm tra Grad-CAM.
- **Chỉ số theo nguồn:** báo cáo riêng `test` của JMuBEN và `test` của coffee-leaf-diseases (lọc theo `source`), vì 2 kiểu ảnh rất khác nhau.
- **Ảnh JMuBEN phần lớn là bản sao của nhau:** 2.055 ảnh JMuBEN thuộc 551 cảnh; **1.701 ảnh JMuBEN2 chỉ thuộc 44 cảnh** (nhóm lớn nhất 131 ảnh). Số ảnh không phản ánh độ đa dạng thật; điểm test trên JMuBEN2 chỉ đo trên vài cảnh. Không cần augment lật/xoay thêm quá nhiều.
- **Nguồn và nhãn trùng nhau:** JMuBEN2 chỉ có healthy/miner, JMuBEN chỉ có cercospora/phoma/rust, coffee-leaf-diseases không có cercospora. Model có thể đoán nhãn dựa vào "kiểu ảnh" của nguồn; tập test có cùng độ lệch nên không phát hiện được điều này.
- **Nền giấy ⇒ nhãn:** mọi lá khoẻ nguyên lá đều nằm trên giấy trắng, còn ảnh kiểu vườn duy nhất là Phoma của JMuBEN. Model không có biện pháp gì sẽ đoán ảnh vườn là Phoma. `train.background_swap` (bật mặc định, [src/vision/background.py](../src/vision/background.py)) đưa ảnh nguyên lá vào cảnh vườn tổng hợp khi train. Kiểm tra bằng ảnh thực địa trong [datasets/field_test](../datasets/field_test/README.md) (`make field-test`), vì test set ở đây không đo được lỗi này.

## Kiểm tra bản local

```bash
python -m data.provenance verify   # phải in "-> OK"
python -m data.provenance lock     # (tuỳ chọn) bật read-only
```
