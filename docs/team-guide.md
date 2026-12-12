# Hướng dẫn cho thành viên nhóm: lấy code, dữ liệu và chạy CoffeeDoc

Tài liệu này dành cho người mới clone repo. Làm theo thứ tự từ §1 đến §5 là chạy được web demo trên máy mình. Các lệnh viết cho **cmd / Anaconda Prompt trên Windows**. Dùng Git Bash hoặc macOS/Linux thì thay `set X=Y` bằng `export X=Y`.

## 1. Clone repo (cần Git LFS)

Repo chứa ảnh dataset đã chia, ảnh thực địa, model đã train và lịch sử MLflow. File lớn (`datasets/dataset.zip` 144 MB, các file `.onnx` và `.pt` trong `models/` và `mlruns/`) được lưu bằng **Git LFS**. Nếu máy chưa có Git LFS, clone về chỉ nhận được những file text nhỏ thay cho file thật.

```bat
git lfs install
git clone https://github.com/bngbtran/CoffeeDisease.git
cd CoffeeDisease
git checkout dev
git lfs pull
```

Kiểm tra: `datasets\dataset.zip` phải nặng khoảng 144 MB, `models\vision\model.onnx` khoảng 16 MB. Nếu chỉ vài trăm byte, nghĩa là chưa có Git LFS: cài Git LFS (<https://git-lfs.com>, Git for Windows thường đã có sẵn) rồi chạy lại `git lfs pull`.

**Đã có repo trên máy từ trước:** lấy bản mới bằng các lệnh dưới (cần môi trường `msa` ở §2).

```bat
set PYTHONPATH=src
python -m data.provenance unlock
rmdir /s /q dataset\train dataset\val dataset\test datasets\field_test\images mlruns
del mlflow.db data\coffeedoc.db .coverage
git fetch origin
git checkout TuNV_Dev
git pull
git lfs pull
```

Từ 08/12/2026, ảnh dataset, ảnh thực địa và lịch sử MLflow đã nằm trong git. Bản đã giải nén hoặc nhận riêng trước
đó phải xoá trước khi pull (hai dòng `rmdir`, `del` ở trên), nếu không git báo `untracked working tree files would be
overwritten` và dừng. Dòng nào báo "cannot find" thì bỏ qua. Đã tự train và muốn giữ lịch sử MLflow của mình thì đổi
tên `mlflow.db` và `mlruns` thay vì xoá.

## 2. Môi trường Python (conda `msa`)

Cả nhóm dùng chung một môi trường conda tên `msa` (Python 3.12). Không cài vào môi trường `base`.

```bat
conda create -n msa python=3.12 -y
conda activate msa
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[data,vision,advisory,api]" pytest pytest-cov ruff
```

Dòng `torch` cài bản CPU, nhẹ hơn nhiều so với bản GPU. Máy có GPU NVIDIA thì cài bản CUDA: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128` (trên Windows, `pip install torch` không kèm `--index-url` chỉ cài bản CPU).

Mọi lệnh Python bên dưới cần `PYTHONPATH=src`. Mỗi lần mở terminal mới, chạy:

```bat
conda activate msa
set PYTHONPATH=src
```

## 3. Kiểm tra dataset

Ảnh đã có sẵn trong `dataset/` sau khi clone, **không cần giải nén**. `datasets/dataset.zip` chứa đúng các file đó,
dùng khi cần chia sẻ dataset qua Drive hoặc USB. Kiểm tra từ thư mục gốc repo:

```bat
python -m data.provenance verify
```

Kết quả đúng: `checked=10892 missing=0 modified=0 extra=0 -> OK`. Dataset đã được chia lại ngày 08/12/2026 (xem
[dataset/README.md](../dataset/README.md), mục "Gom nhóm lại").

Lệnh `unlock` ở §1 chỉ cần khi trước đó đã chạy `lock`; nếu chưa thì lệnh này không làm gì.

Thư mục `dataset/` có:

| Đường dẫn | Nội dung |
|---|---|
| `dataset/train/`, `val/`, `test/` | 7.464 / 1.474 / 1.952 ảnh 224×224, mỗi nhãn một thư mục: `healthy`, `rust`, `miner`, `phoma`, `cercospora` |
| `dataset/metadata.csv` | Một dòng mỗi ảnh: split, nhãn, nguồn, nhóm near-duplicate, file raw gốc (`orig_relpath`, `orig_md5`), cờ chất lượng ảnh |
| `dataset/manifest.csv.gz` | SHA-256 từng ảnh, dùng cho lệnh `verify` ở trên |
| `dataset/near_duplicates.csv` | Các cặp ảnh cùng một cảnh tìm được bằng ORB + RANSAC (đầu vào của `make data-regroup`) |
| `dataset/README.md`, `dataset/PROVENANCE.md` | Cách dataset được làm sạch và chia, nguồn, giấy phép, cách trích dẫn |
| `dataset/eda/` | Notebook EDA (`01_eda.ipynb`) và bảng thống kê ảnh (`image_stats.csv.gz`) |

Dataset đã được làm sạch và chia sẵn: bỏ ảnh trùng và gần trùng, các ảnh gần trùng luôn nằm cùng một split để tránh rò rỉ train/test. Có thể train ngay, không cần chạy lại bước xử lý dữ liệu. Ảnh trong `dataset/` có trong git: đừng sửa hay thêm ảnh bằng tay. Muốn đổi dataset thì build lại bằng script (§7) rồi commit cả ảnh, `metadata.csv`, `manifest.csv.gz` và `datasets/dataset.zip`.

## 4. Model phân loại

Model đã train có sẵn trong git (Git LFS, tải về cùng `git lfs pull` ở §1), nên **có thể bỏ qua bước train** và chạy
web demo ngay:
- `models/vision/`: model chính, API dùng mặc định.
- `models/vision_noswap/`, `models/vision_oldsplit/`, `models/vision_mask_ml/`: model để so sánh (không thay nền; dataset chia cũ; head multi-label).
- `models/segmenter/`: leaf segmenter, tách từng lá và cắt khỏi nền trước khi phân loại.

Mỗi thư mục có `model.onnx`, `model.pt` và `model_meta.json`. Kết quả từng model xem README, mục "Cải tiến".

Muốn train lại:

```bat
python -m vision.train --epochs 1 --limit 64
python -m vision.train
```

- Lệnh đầu là chạy thử nhanh (vài phút) để kiểm tra môi trường. Kết quả ghi vào `models/smoke/` (không có trong git).
- Lệnh sau là train đầy đủ: khoảng 1 giờ trên CPU 8 nhân, khoảng 5 phút trên GPU NVIDIA (cần torch bản CUDA; dòng
  đầu tiên in ra `device: cuda`).
- Train đầy đủ ghi đè `models/vision/`. Muốn giữ model trong git, thêm `--out-dir models/thu_nghiem`. Lỡ ghi đè thì
  khôi phục bằng `git checkout -- models/vision`. Chỉ commit model mới khi kết quả tốt hơn.
- Kiểm tra model trên 11 ảnh chụp ngoài vườn trong `datasets/field_test/images/`: `python -m vision.field_eval` (xem
  [datasets/field_test/README.md](../datasets/field_test/README.md)).

Kết quả ghi vào thư mục model (`model.onnx`, `model_meta.json`, `model.pt`) và MLflow (`mlflow.db`, artifact trong `mlruns/`). Repo đã có sẵn lịch sử các lần train ngày 08/12/2026. Xem bằng `mlflow ui --backend-store-uri sqlite:///mlflow.db`, chạy từ thư mục gốc repo vì đường dẫn artifact là đường dẫn tương đối. Cấu hình train nằm ở `configs/vision.yaml`.

API chỉ cần `model.onnx` và `model_meta.json` trong `models/vision/`.

## 5. Chạy web demo

```bat
python -m uvicorn api.main:app --port 8000
```

Mở <http://localhost:8000>. Giao diện có 4 tab: Chẩn đoán, Lịch sử, Thư viện bệnh, Thống kê. API docs ở <http://localhost:8000/docs>.

### Tuỳ chọn

**Tách từng lá trong ảnh nhiều lá.** Dùng leaf segmenter YOLO11n-seg (`models/segmenter/`, khoảng 12 MB, khoảng 0,1–0,3 s/ảnh trên CPU). Model này train trên ảnh cây cà phê ngoài vườn (BRACOT, CC BY 4.0). Mỗi lá tìm được sẽ được cắt khỏi nền, phần nền tô một màu phẳng rồi mới phân loại. Nếu thiếu file `.onnx`, tạo lại từ file `.pt` (cần `pip install ultralytics` một lần):

```bat
python scripts\export_leaf_segmenter.py --weights models\segmenter\leaf_segmenter.pt
```

Không có segmenter thì app vẫn chạy, mọi ảnh được chẩn đoán như ảnh một lá. Chẩn đoán từng lá trên ảnh chụp ngoài vườn hiện **chưa tin cậy**, xem `docs/mvp.md` §4.

**Bật LLM cho phần tư vấn.** Mặc định app không dùng LLM: câu trả lời được ghép từ knowledge base. Để bật LLM chạy trên máy:

1. Cài Ollama: <https://ollama.com>.
2. Tải model: `ollama pull qwen2.5:3b-instruct`.
3. Sao chép file mẫu: `copy .env.example .env`.
4. Trong `.env`, đặt:
   ```
   LLM_PROVIDER=ollama
   LLM_MODEL=qwen2.5:3b-instruct
   LLM_BASE_URL=http://localhost:11434
   LLM_TIMEOUT=120
   ```

Dùng API có key (OpenAI, Groq, OpenRouter, …) thì đặt `LLM_PROVIDER=openai`, `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`. **Không commit file `.env`.**

**Chạy theo kiến trúc gRPC hoặc Docker, deploy lên Supabase + Render:** xem `docs/mvp.md` và `docs/deploy.md`.

## 6. Kiểm tra trước khi push

```bat
ruff check src tests scripts
ruff format --check src tests scripts
pytest
```

Quy ước nhánh và commit message nằm trong [CONTRIBUTING.md](../CONTRIBUTING.md). Tóm tắt:
- Làm trên `dev`.
- Chạy `git pull --rebase origin dev` trước khi push.
- Commit message theo dạng `feat: ...`, `fix: ...`, `docs: ...`.

## 7. Dữ liệu raw (chỉ cần khi muốn build lại dataset)

Bình thường **không cần** raw: `dataset.zip` đã đủ để train. Raw của 3 nguồn gộp lại là `data_raw.zip` (2,3 GB). File này vượt giới hạn của GitHub nên không có trong repo; hãy xin nhóm qua Google Drive.

Muốn tự tải lại từ nguồn gốc:

| Bộ | Link | Giấy phép |
|---|---|---|
| JMuBEN (Cercospora, Leaf rust, Phoma) | <https://data.mendeley.com/datasets/t2r6rszp5c/1> | CC BY 4.0 |
| JMuBEN2 (Healthy, Miner) | <https://data.mendeley.com/datasets/tgv3zb82nd/1> | CC BY 4.0 |
| Coffee leaf diseases | <https://www.kaggle.com/datasets/badasstechie/coffee-leaf-diseases> | CC BY-SA 3.0 |
| BRACOL | <https://github.com/esgario/lara2018> (bản gốc trên Mendeley: <https://data.mendeley.com/datasets/yy2k5y8mxg/1>) | CC BY 4.0 |

Build lại dataset từ raw:

1. Giải nén `data_raw.zip`. Zip có thư mục gốc là `data_raw/`; đổi tên thành `raw/` và đặt ở thư mục gốc repo.
2. Chạy:
   ```bat
   python -m data.build_dataset --raw raw --out dataset_build
   python -m data.add_bracol --src raw/bracol/src/lara2018-master/classification/dataset
   ```

File `README.md` trong `data_raw.zip` ghi layout thư mục và SHA-256 của từng file tải về.

## 8. Giấy phép dữ liệu

Khi chia sẻ dữ liệu hoặc model ra ngoài nhóm, phải ghi công tác giả của từng bộ dữ liệu. Bộ Coffee leaf diseases dùng giấy phép **CC BY-SA 3.0**: nếu phát hành lại ảnh, kể cả ảnh đã xử lý, phải dùng cùng giấy phép đó. Trích dẫn và BibTeX có trong `dataset/PROVENANCE.md`.
