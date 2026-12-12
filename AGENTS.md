# AGENTS.md: đọc trước khi làm việc với repo

Dành cho AI assistant (Claude Code, Codex, Cursor, Copilot, …) và người mới pull repo về. Cách chạy dự án nằm ở
[README.md](README.md). File này trả lời ba câu hỏi:
- Repo đã có sẵn những gì?
- Kiểm tra thế nào để biết đã đủ chưa?
- Cái gì không có trong repo, và phải xin ai?

**Người giữ các file nằm ngoài repo: TuNV** (người tạo nhánh `TuNV_Dev`, cập nhật ngày 08/12/2026). Thiếu gì mà các
bước dưới đây không lấy được thì báo người dùng để họ xin TuNV gửi tay.

## 1. Kiểm tra repo đã đủ chưa

Chạy trong cmd / Anaconda Prompt, từ thư mục gốc repo, môi trường conda `msa` (cách tạo: README mục 2):

```bat
git lfs install
git lfs pull
git lfs ls-files
set PYTHONPATH=src
python -m data.provenance verify
python -m vision.field_eval
```

Kết quả đúng:

| Lệnh | Kết quả đúng | Nếu sai |
|---|---|---|
| `git lfs ls-files` | 17 dòng, dòng nào cũng có dấu `*` sau mã | Dấu `-` nghĩa là mới có con trỏ, chưa có file thật. Cài Git LFS rồi chạy lại `git lfs pull`. Vẫn lỗi (ví dụ hết hạn mức LFS của repo) thì xin TuNV gửi tay đúng file đó |
| `python -m data.provenance verify` | `checked=10892 missing=0 modified=0 extra=0 -> OK` | `missing` thì chạy `git pull`. `extra` là ảnh thừa từ bản giải nén cũ: xem README mục 1, phần "Đã có repo trên máy". `modified` thì chạy `git checkout -- dataset` |
| `python -m vision.field_eval` | Dòng cuối: `scored 8/11: correct 6, abstain 0, wrong 2 (labels confirmed: 0/11)` (khoảng 3 phút; thêm `--no-detector`: `correct 3, abstain 3, wrong 2`) | Báo thiếu ảnh thì kiểm tra `datasets/field_test/images/` (phải có 11 file). Báo thiếu model thì quay lại `git lfs pull` |

Không có `models/segmenter/` và `models/sam/`, các lệnh vẫn chạy được (mọi ảnh được coi là ảnh một lá), nhưng `field_eval`
sẽ ra kết quả như `--no-detector`. Khi đó chạy lại `git lfs pull`.

## 2. Repo có sẵn những gì (không cần tạo lại)

| Đường dẫn | Nội dung | Lưu bằng |
|---|---|---|
| `dataset/train/`, `val/`, `test/` | 7.464 / 1.474 / 1.952 ảnh JPG 224×224, mỗi nhãn một thư mục | git |
| `dataset/metadata.csv`, `manifest.csv.gz`, `near_duplicates.csv` | Nhãn, split, nguồn của từng ảnh; SHA-256 để `verify`; các cặp ảnh trùng cảnh | git |
| `dataset/eda/` | Notebook EDA trên dữ liệu raw và bảng thống kê ảnh | git |
| `datasets/dataset.zip` | 144 MB, đúng các file trong `dataset/`. **Không cần giải nén**, chỉ để chia sẻ qua Drive hoặc USB | Git LFS |
| `datasets/field_test/` | 11 ảnh chụp ngoài vườn (`images/`) và nhãn tạm (`labels.csv`) | git |
| `models/vision/` | **Model chính** `efficientnet_b0-20261209-a9a4fe5b` (thay nền + cắt lá khỏi nền, `--leaf-mask 0.5`): `model.onnx`, `model.pt`, `model_meta.json` | Git LFS (`.onnx`, `.pt`) |
| `models/vision_noswap/`, `models/vision_oldsplit/`, `models/vision_mask_ml/` | Model để so sánh: không thay nền (`73ffd17f`); dataset chia cũ (`c3a5b6da`); head multi-label (`e2550af4`). Model chính trước đó (`f303eeaf`) còn trong lịch sử git | Git LFS |
| `models/segmenter/` | Leaf segmenter YOLO11n-seg (`leaf_segmenter.onnx`, `.pt`, `.json`): tách từng lá và cắt khỏi nền. Train trên BRACOT (CC BY 4.0); weights tạo bằng Ultralytics (AGPL-3.0) | Git LFS (`.onnx`, `.pt`) |
| `models/sam/sam2.1_t.pt` | SAM 2.1 tiny (Apache-2.0, ~78 MB): tìm các lá mà segmenter bỏ sót (`src/vision/sam_leaves.py`). Cần `torch` + `ultralytics` (có trong `msa`). `SAM_MODEL_DIR=none` để tắt | Git LFS |
| `.cache/leaf_masked/` | **Không có trong git**: ảnh lá đã cắt khỏi nền, chỉ cần khi train với `--leaf-mask`. Tạo lại: `python -m vision.leaf_masks` (khoảng 5 phút) | |
| `mlflow.db`, `mlruns/` | Lịch sử các lần train ngày 08/12/2026. Đường dẫn artifact là đường dẫn tương đối, phải chạy từ thư mục gốc repo | git, `.onnx` qua LFS |
| `reports/train/*.log`, `reports/vision/*.json`, `docs/model-card.md` | Log train, benchmark, kết quả ảnh thực địa, model card | git |
| `data/coffeedoc.db` | Database SQLite rỗng của web demo | git |

## 3. Không có trong repo

| Thứ | Cần khi nào | Lấy ở đâu | Đặt vào đâu |
|---|---|---|---|
| **Dữ liệu raw** (khoảng 2,3 GB: JMuBEN, coffee-leaf-diseases, BRACOL) | **Chỉ khi build lại dataset từ đầu** (`make data-build`, `make data-add-bracol`). Train, đánh giá, chạy web demo đều **không cần** | **Xin TuNV gửi tay** (Drive hoặc USB). Hoặc tự tải từ nguồn gốc theo [docs/team-guide.md](docs/team-guide.md) §7 | Chép nguyên nội dung thư mục `data_raw` của TuNV vào `raw/` ở thư mục gốc repo, để có `raw/JMuBEN/`, `raw/coffee-leaf-diseases/`, `raw/bracol/`, `raw/README.md` và các file `*.csv` (layout khai báo trong `configs/data.yaml`). `raw/` bị `.gitignore` chặn, không commit |
| **`.env`** | Chỉ khi bật LLM cho trợ lý tư vấn hoặc dùng Postgres. Mặc định app chạy không cần | `copy .env.example .env` rồi điền. Key API dùng của mình hoặc xin TuNV | Thư mục gốc repo. **Không bao giờ commit `.env`** |
| **Model Ollama** | Chỉ khi chạy LLM trên máy (`LLM_PROVIDER=ollama`) | `ollama pull qwen2.5:3b-instruct` | Ollama tự quản lý |
| **Môi trường Python** | Luôn cần | README mục 2 (conda `msa`, Python 3.12) | |

**Mọi thứ khác** (một file trong bảng mục 2 bị thiếu hoặc hỏng):
1. Chạy `git pull` và `git lfs pull`.
2. Vẫn thiếu thì báo người dùng đường dẫn chính xác của file để họ xin TuNV gửi tay.

## 4. Quy tắc cho AI assistant

- **Thiếu file thì hỏi, đừng tự tạo lại.** Đừng train lại model, build lại dataset hay tải một dataset khác thay
  thế chỉ vì thấy thiếu file. Nhãn và split sẽ khác, kết quả không còn so sánh được với model card. Hãy báo người
  dùng: thiếu gì, đường dẫn mong đợi, và "xin TuNV gửi tay".
- **`python -m vision.train` ghi đè `models/vision/`** (model đã chọn). Chỉ train khi người dùng yêu cầu. Chạy thử
  dùng `--limit` (ghi vào `models/smoke/`), thử nghiệm dùng `--out-dir models/<tên>`. Lỡ ghi đè thì khôi phục bằng
  `git checkout -- models/vision`.
- **Ảnh `datasets/field_test/images/` chỉ để test.** Không dùng để train hay làm nền augment, nếu không số liệu trên
  bộ này mất ý nghĩa.
- **Không sửa, thêm hay xoá ảnh trong `dataset/` bằng tay.** `verify` phải luôn OK.
- **Ba file thay đổi khi dùng bình thường:** `.coverage` (mỗi lần pytest), `data/coffeedoc.db` (mỗi lần dùng web
  demo), `mlflow.db` (mỗi lần train). Đừng commit chúng trừ khi người dùng yêu cầu. Khôi phục bằng
  `git checkout -- .coverage data/coffeedoc.db mlflow.db`.
- **Commit `mlflow.db` mới có thể bị GitHub chặn khi push**, với cảnh báo "Lob Test API Key" tại `mlflow.db`. Đây là
  báo nhầm: tên chỉ số `test_ece` / `test_macro_f1` đứng sát mã lần train trong file SQLite. Báo người dùng để người
  có quyền trên repo mở link GitHub in ra và chọn "false positive".
- **Pull bị từ chối** với `untracked working tree files would be overwritten`: máy còn bản dataset đã giải nén
  hoặc file nhận riêng từ trước. Làm theo README mục 1, phần "Đã có repo trên máy".
- **Mọi lệnh Python** chạy từ thư mục gốc repo với `PYTHONPATH=src`, trong môi trường conda `msa`.
- **Trước khi push** chạy `ruff check src tests scripts`, `ruff format --check src tests scripts` và `pytest` (hiện
  có 111 test đạt, 1 test bị bỏ qua).

## 5. Tài liệu

| Muốn biết | Đọc |
|---|---|
| Cách chạy, các cải tiến ngày 08/12/2026, hạn chế còn lại | [README.md](README.md) |
| Hướng dẫn đầy đủ cho thành viên (LLM, Docker, dữ liệu raw) | [docs/team-guide.md](docs/team-guide.md) |
| Kết quả model | [docs/model-card.md](docs/model-card.md) |
| Dataset được làm sạch và chia thế nào | [dataset/README.md](dataset/README.md), [dataset/PROVENANCE.md](dataset/PROVENANCE.md) |
| Bộ ảnh thực địa và cách chấm | [datasets/field_test/README.md](datasets/field_test/README.md) |
| Quy ước nhánh, commit | [CONTRIBUTING.md](CONTRIBUTING.md) |
