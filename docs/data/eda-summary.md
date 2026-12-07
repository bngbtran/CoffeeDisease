# Tóm tắt EDA và các vấn đề cần clean

> Task #12 · Module 2. Data – Thu thập & EDA · Notebook: [notebooks/01_eda.ipynb](../../notebooks/01_eda.ipynb) · Nguồn dữ liệu: [dataset/PROVENANCE.md](../../dataset/PROVENANCE.md)

EDA chạy trên **dữ liệu raw** (06/12/2026). Raw đã được xoá sau khi build dataset gộp ([dataset/README.md](../../dataset/README.md)), nên notebook
được giữ cùng output làm hồ sơ. Muốn chạy lại thì tải raw về `raw/` ([PROVENANCE §4](../../dataset/PROVENANCE.md)), đặt `raw_root: raw`, rồi chạy
`jupyter nbconvert --execute` với `uv sync --extra data`.

## 1. Kết luận chính

1. **JMuBEN gần như toàn ảnh trùng.** 58.540 / 58.549 ảnh có ít nhất một bản sao y hệt (cùng MD5). Chỉ có **3.756 file khác nhau**
   và khoảng **1.066 ảnh gốc** sau khi gộp các bản lật/xoay/chỉnh màu. Trung bình mỗi ảnh gốc có khoảng 55 ảnh trong dataset.
2. **Lớp Healthy của JMuBEN gần như vô dụng để train.** 18.983 ảnh chỉ có 62 file khác nhau, gồm 12 nhóm lật/xoay. Nhìn bằng mắt
   thì đó chỉ là **2 vùng lá** được chỉnh màu/độ sáng ([hình](figures/09b_healthy_bases.png)).
3. **Nguy cơ shortcut cao.** Chỉ 5 đặc trưng màu (RGB trung bình, độ sáng, độ tương phản) đã phân biệt được 5 lớp với
   **balanced accuracy 0,80** (ngẫu nhiên 0,20), kể cả khi chia fold theo nhóm trùng. Nếu chia ngẫu nhiên thì con số là 1,00
   ([hình](figures/07_color_scatter.png)). Rust có màu bạc và tương phản thấp, Healthy xanh đậm bão hoà. Một CNN có thể đạt điểm rất cao
   nhờ màu ảnh thay vì triệu chứng bệnh.
4. **Chia tập ngẫu nhiên theo ảnh sẽ rò rỉ dữ liệu nặng.** Bản sao của cùng một ảnh sẽ nằm ở cả train và test, khiến
   accuracy gần 100% nhưng vô nghĩa. Bắt buộc **chia tập theo nhóm trùng** (`dup_group`).
5. **coffee-leaf-diseases sạch hơn nhưng nhỏ.** Mỗi lá có đúng 4 ảnh (lật/xoay), tổng cộng **416 lá gốc** (train 316, test 100).
   Không có lá nào nằm ở cả train và test. Nhãn CSV khớp 100% với mask. Bộ này không có lớp Cercospora.
6. **Hai bộ dữ liệu khác hẳn nhau.** JMuBEN là ô cắt cận cảnh 128×128 chụp ngoài vườn (Kenya). coffee-leaf-diseases là ảnh nguyên lá
   trên nền giấy trắng, 2048×1024 ([hình](figures/12_domain_examples.png)). Ảnh người dùng chụp bằng điện thoại sẽ khác cả hai.
7. **Không có file hỏng.** Toàn bộ là JPEG RGB; mỗi ảnh coffee-leaf-diseases đều có mask và dòng nhãn tương ứng.

## 2. Số liệu

### 2.1. Kiểm kê

| Bộ dữ liệu | Thư mục | Ảnh | Ghi chú |
|---|---|---|---|
| JMuBEN | `JMuBEN/{Cerscospora, Leaf rust, Phoma}` | 22.588 | Mendeley công bố 22.591; mỗi lớp thiếu 1 ảnh |
| JMuBEN2 | `JMuBEN/{Healthy, Miner}` | 35.961 | |
| coffee-leaf-diseases | `coffee-leaf-diseases/{train,test}` | 1.264 + 400 | Đủ 1.664 mask và 1.664 dòng nhãn |
| **Tổng** | | **60.213** | README cũ ghi nhầm "JMuBEN 60.213"; đã sửa |

### 2.2. Phân phối lớp: theo số ảnh và theo số ảnh gốc

| Nhãn | JMuBEN: ảnh | JMuBEN: file khác nhau (MD5) | JMuBEN: ảnh gốc ước tính (nhóm d≤4) | Ảnh / nhóm | coffee-leaf-diseases: ảnh có nhãn (lá gốc) |
|---|---|---|---|---|---|
| healthy | 18.983 | 62 | **12** | 1.582 | 400 (100) |
| rust | 8.336 | 1.042 | 468 | 18 | 380 (95) |
| cercospora | 7.681 | 322 | 79 | 97 | 0 |
| phoma | 6.571 | 691 | 180 | 37 | 484 (121) |
| miner | 16.978 | 1.639 | 327 | 52 | 460 (115) |
| **Tổng** | 58.549 | 3.756 | 1.066 | 55 | 1.664 (416) |

- Tính theo số ảnh, độ mất cân bằng của JMuBEN chỉ là 2,9 lần (Healthy nhiều nhất). Tính theo ảnh gốc thì **ngược lại và lệch 39 lần**
  (Rust 468 so với Healthy 12).
- Số nhóm ổn định khi nới ngưỡng Hamming (d≤0 → d≤16): Healthy 12 → 11, Cercospora 82 → 65, Rust 518 → 230. Ngưỡng **d≤4** được chọn vì
  gộp được các bản chỉnh màu nhẹ mà không gộp các lá khác nhau. Không có nhóm nào chứa 2 nhãn khác nhau.
- coffee-leaf-diseases: số nhãn mỗi ảnh là 0 (400 ảnh), 1 (1.204 ảnh) hoặc 2 (60 ảnh). Tổ hợp nhãn: phoma 484, healthy 400,
  miner 400, rust 320, **miner+rust 60**.

### 2.3. Định dạng và kích thước

| Mục | JMuBEN | coffee-leaf-diseases |
|---|---|---|
| Định dạng | JPEG RGB (144 file đuôi `.jpeg` trong Leaf rust) | JPEG RGB; mask PNG RGBA (alpha luôn 255) |
| Kích thước | 95% là 128×128; **2.953 ảnh không vuông** (Cercospora 1.345, Miner 1.608), cạnh dài 256 | 2048×1024, mask cùng kích thước |
| EXIF | 55.181 file có EXIF | Không có |
| Ảnh hỏng | 0 | 0 |

### 2.4. Chất lượng ảnh (JMuBEN, ngưỡng = phân vị 1% / 99%)

| Cờ | Ngưỡng | Healthy | Rust | Cercospora | Phoma | Miner |
|---|---|---|---|---|---|---|
| Quá tối (brightness < 60,6) | | 0 | 0 | 384 | 128 | 0 |
| Quá sáng (brightness > 192,8) | | 0 | 256 | 96 | 200 | 0 |
| Tương phản thấp (std < 11,1) | | 0 | 496 | 0 | 0 | 0 |
| Mờ (Laplacian var < 4,3) | | 0 | 576 | 0 | 0 | 0 |

Các ảnh bị gắn cờ dồn vào vài lớp và vài nhóm trùng (cùng một ảnh gốc nhân bản), không phân bố ngẫu nhiên.
Ví dụ: [mờ](figures/05_flag_blurry.png), [quá tối](figures/05_flag_too_dark.png), [quá sáng](figures/05_flag_too_bright.png).

### 2.5. Mask (coffee-leaf-diseases)

- Palette (`mask_colors.csv`, có BOM): background, leaf, miner, rust, phoma.
- Lá chiếm 17–47% ảnh (trung vị 31%). Vết bệnh nhỏ: tối đa 11% ảnh với rust, khoảng 5% với miner và phoma.
- Nhãn CSV khớp 100% với mask: nhãn = 1 khi và chỉ khi mask có pixel của bệnh đó.
- 8 mask có vài pixel không thuộc palette (tối đa 0,014% số pixel), nhiều khả năng do khử răng cưa ở biên.

## 3. Vấn đề → hành động cleaning

| # | Vấn đề | Mức độ | Hành động đề xuất (Module 3 – Cleaning) |
|---|---|---|---|
| 1 | Tên lớp sai chính tả / không chuẩn (`Cerscospora`, `Leaf rust`) | Thấp | Map sang nhãn chuẩn theo `configs/data.yaml` (`cercospora`, `rust`) |
| 2 | 54.793 bản sao y hệt (MD5) | **Cao** | Khử trùng MD5, giữ 1 file mỗi nhóm → 3.756 file JMuBEN. Ghi lại danh sách file bị loại |
| 3 | Bản augment (lật/xoay/chỉnh màu) của cùng ảnh gốc | **Cao** | Gán `dup_group` (pHash bất biến lật/xoay, Hamming ≤ 4). **Chia train/val/test theo nhóm**, không theo ảnh. Augment lại khi train thay vì dùng bản augment có sẵn |
| 4 | Healthy chỉ có khoảng 2 vùng lá | **Cao** | Không thể sửa bằng cleaning. **Cần nhóm quyết định** (xem mục 4) |
| 5 | Mất cân bằng tính theo ảnh gốc (12 so với 468) | Cao | Tính class weight / sampler theo số nhóm, không theo số file. Báo cáo macro-F1 và recall từng lớp |
| 6 | Shortcut màu sắc (Rust bạc màu, Healthy xanh bão hoà) | Cao | Color jitter mạnh khi train; kiểm tra Grad-CAM; luôn đánh giá thêm trên coffee-leaf-diseases (ảnh khác điều kiện chụp) |
| 7 | 2.953 ảnh không vuông, kích thước khác nhau | Trung bình | Resize về 224×224: pad cho đủ vuông (giữ tỉ lệ) rồi resize; không kéo giãn |
| 8 | EXIF trong 55.181 file | Thấp | Xoá EXIF khi ghi ra `data/processed` (cũng tránh xoay ảnh nhầm theo EXIF orientation) |
| 9 | Ảnh mờ / tối / quá sáng | Thấp | **Gắn cờ**, không xoá tự động. Xem lại theo nhóm; chỉ loại khi cả nhóm không nhìn thấy triệu chứng |
| 10 | coffee-leaf-diseases multi-label (60 ảnh miner+rust), không có Cercospora | Trung bình | Classifier 1 nhãn → loại 60 ảnh 2 nhãn khỏi tập đánh giá 1 nhãn (hoặc chấm "đúng nếu trùng 1 trong 2 nhãn"). Cercospora chỉ đánh giá được trên JMuBEN |
| 11 | 4 bản lật/xoay của mỗi lá trong coffee-leaf-diseases | Trung bình | Giữ split train/test gốc (đã sạch); khi tách validation từ train, chia theo nhóm 4 ảnh |
| 12 | Nền trắng chiếm 51–81% ảnh coffee-leaf-diseases | Trung bình | Tuỳ chọn: dùng mask để crop sát lá (bounding box của leaf + bệnh) trước khi resize, cho gần với ảnh cận cảnh |
| 13 | Pixel mask ngoài palette (8 mask) | Thấp | Map về màu palette gần nhất khi dùng mask |

## 4. Quyết định đã chốt (07/12/2026)

Nhóm chọn **gộp cả 2 bộ thành 1 dataset để train một lần** ([dataset/README.md](../../dataset/README.md)):

1. **Healthy:** chủ yếu lấy từ coffee-leaf-diseases (100 lá, 800 ảnh với 2 phiên bản); JMuBEN Healthy giữ 62 file. Tổng 112 ảnh gốc.
2. **coffee-leaf-diseases** được đưa vào train/val/test. Split gốc được giữ: test gốc → test, train gốc → train/val.
   Mỗi ảnh có 2 bản: nguyên lá và crop cận cảnh vết bệnh.
3. Khử trùng MD5, chia theo nhóm trùng, ảnh 224×224, raw đã xoá. Các vấn đề 1–3 và 7–13 ở mục 3 đã được xử lý khi build.
   Vấn đề 5–6 (mất cân bằng, shortcut) xử lý khi train.
4. **Còn mở:** ngưỡng macro-F1 ≥ 0,90 trong [goals-metrics](../design/03-goals-metrics.md) nên đặt lại sau khi có baseline, và báo cáo riêng theo nguồn ảnh.
