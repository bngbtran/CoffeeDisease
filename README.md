# CoffeeDisease – CoffeeDoc

Phân loại bệnh lá cà phê kèm trợ lý tư vấn tiếng Việt cho nông dân (đồ án DDM501 – AI in DevOps, DataOps, MLOps).

Người dùng tải ảnh lá cà phê lên.
- Module **Vision** đoán bệnh: khoẻ (healthy), gỉ sắt (rust), sâu vẽ bùa (miner), Phoma, đốm mắt cua (cercospora). Kết
  quả có độ tin cậy và heatmap CAM. Model trả `unknown` khi không chắc.
- Trợ lý **Advisory** (LangGraph: router → retrieval → answer → pesticide checker) giải thích triệu chứng, nguyên
  nhân, cách xử lý bằng tiếng Việt dễ hiểu. Câu trả lời có trích nguồn và chỉ gợi ý thuốc trong danh mục được phép.

- [Chạy dự án](#chạy-dự-án)
- [Cải tiến ngày 08/12/2026 (nhánh `TuNV_Dev`)](#cải-tiến-ngày-08122026-nhánh-tunv_dev)
- [Cấu trúc repo](#cấu-trúc-repo)

**Pull về mà thiếu file?** Đọc [AGENTS.md](AGENTS.md). File này ghi repo có gì, cách kiểm tra đã đủ chưa, thứ gì nằm
ngoài repo và phải xin ai. AI assistant (Claude Code, Codex, Cursor, …) tự đọc file này khi mở repo.

## Chạy dự án

Các lệnh dưới đây chạy trong **cmd / Anaconda Prompt trên Windows**, từ thư mục gốc repo. Dùng Git Bash, macOS hoặc
Linux thì thay `set X=Y` bằng `export X=Y` và `\` bằng `/`. Hướng dẫn đầy đủ hơn (bật LLM, tách từng lá, Docker,
deploy) nằm ở [docs/team-guide.md](docs/team-guide.md).

### 1. Lấy code và dataset

Repo chứa đủ mọi thứ để chạy, trừ dữ liệu raw: ảnh dataset đã chia (`dataset/`), ảnh thực địa, model đã train
(`models/`) và lịch sử train MLflow (`mlflow.db`, `mlruns/`). File lớn (`datasets/dataset.zip`, các file `.onnx`,
`.pt`) được lưu bằng **Git LFS**. Máy cần cài Git LFS, nếu không bạn chỉ nhận được những file text nhỏ thay cho file
thật.

Clone mới:

```bat
git lfs install
git clone https://github.com/bngbtran/CoffeeDisease.git
cd CoffeeDisease
git checkout TuNV_Dev
git lfs pull
```

Đã có repo trên máy (cần môi trường `msa` ở bước 2):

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

Kiểm tra: `datasets\dataset.zip` phải nặng khoảng 144 MB, `models\vision\model.onnx` khoảng 16 MB.

### 2. Môi trường Python (conda `msa`, Python 3.12)

```bat
conda create -n msa python=3.12 -y
conda activate msa
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[data,vision,advisory,api]" pytest pytest-cov ruff
```

Máy có GPU NVIDIA thì cài torch bản CUDA thay cho dòng thứ ba:
`pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128`. Train trên GPU nhanh hơn CPU
khoảng 10 lần.

Mỗi lần mở terminal mới, chạy:

```bat
conda activate msa
set PYTHONPATH=src
```

### 3. Kiểm tra dataset

Ảnh đã có sẵn trong `dataset/train`, `val`, `test` ngay sau khi clone, **không cần giải nén**. `datasets/dataset.zip`
chứa đúng các file đó, để chia sẻ qua Drive hoặc USB khi cần.

```bat
python -m data.provenance verify
```

Kết quả đúng: `checked=10892 missing=0 modified=0 extra=0 -> OK`.

### 4. Model đã train (có sẵn) và train lại

Model đã train có sẵn trong git (Git LFS), **không cần train** để chạy web demo hay đánh giá:

| Thư mục | Model | Dùng để |
|---|---|---|
| `models/vision/` | `efficientnet_b0-20261209-a9a4fe5b`: dataset chia lại + thay nền + cắt lá khỏi nền | **Model chính**, API và các script đánh giá dùng mặc định |
| `models/vision_mask_ml/` | `efficientnet_b0-20261209-e2550af4`: như trên, head multi-label | So sánh head multi-label (thấy được hai bệnh trên một lá) |
| `models/segmenter/` | YOLO11n-seg, train trên ảnh vườn BRACOT | Tách từng lá trong ảnh và cắt khỏi nền (không có thì cả ảnh coi là một lá) |
| `models/vision_noswap/` | `efficientnet_b0-20261208-73ffd17f`: dataset chia lại, không thay nền | So sánh tác dụng của bước thay nền |
| `models/vision_oldsplit/` | `efficientnet_b0-20261208-c3a5b6da`: dataset chia cũ (còn rò rỉ) | So sánh trước / sau khi gom nhóm lại |

Mỗi thư mục có `model.onnx` (chạy inference), `model.pt` (trọng số PyTorch) và `model_meta.json` (nhãn, ngưỡng,
kết quả train / val / test). Kết quả chi tiết xem [docs/model-card.md](docs/model-card.md).

Muốn train lại:

```bat
python -m vision.train --epochs 1 --limit 64
python -m vision.train
```

- Lệnh đầu là chạy thử nhanh (vài phút) để kiểm tra môi trường. Kết quả ghi vào `models/smoke/` (không có trong git),
  nên không ghi đè model chính.
- Lệnh sau train đầy đủ: khoảng 5 phút trên GPU, khoảng 1 giờ trên CPU 8 nhân. Dòng đầu tiên in `device: cuda`
  hoặc `device: cpu`.
- Train đầy đủ **ghi đè `models/vision/`**. Muốn giữ model trong git, thêm `--out-dir models/thu_nghiem`. Lỡ ghi đè
  thì khôi phục bằng `git checkout -- models/vision`. Chỉ commit model mới khi kết quả tốt hơn.
- Mỗi epoch in ra `loss`, `val_loss`, `val_acc`. Cuối cùng in accuracy và loss của train / val / test. Nhìn khoảng
  cách giữa chúng để biết model có overfit không.
- Kết quả ghi vào thư mục model và MLflow (`mlflow.db`). Xem bằng
  `mlflow ui --backend-store-uri sqlite:///mlflow.db`. Cấu hình train nằm ở `configs/vision.yaml`.

Đánh giá thêm (tuỳ chọn):

```bat
python scripts\benchmark_vision.py
python -m vision.field_eval
python scripts\model_card.py
```

Ba lệnh này lần lượt:
- Đo độ trễ và tỉ lệ từ chối trên test.
- Chấm model trên 11 ảnh chụp ngoài vườn trong `datasets\field_test\images\`.
- Sinh lại [docs/model-card.md](docs/model-card.md).

### 5. Chạy web demo

```bat
python -m uvicorn api.main:app --port 8000
```

Mở <http://localhost:8000>. Giao diện có 4 tab: Chẩn đoán (ảnh → bệnh + heatmap + chat có trích nguồn), Lịch sử,
Thư viện bệnh, Thống kê. Tài liệu API ở <http://localhost:8000/docs>.

### 6. Kiểm tra trước khi push

```bat
pytest
ruff check src tests scripts
ruff format --check src tests scripts
```

Có `make` (Git Bash, Linux) thì dùng các lệnh tắt: `make train`, `make serve-api`, `make benchmark`,
`make field-test`, `make model-card`, `make data-regroup`. Chạy `make help` để xem tất cả.

## Cải tiến ngày 08/12/2026 (nhánh `TuNV_Dev`)

Tóm tắt: dataset cũ bị rò rỉ giữa train và test, nên điểm test cao hơn thực tế. Ngoài ra model đoán gần như mọi ảnh
chụp ngoài vườn là Phoma. Cả hai lỗi đã được sửa, đo lại và ghi lại bên dưới.

### 1. Dataset bị rò rỉ train/test → gom nhóm lại và chia lại

**Vấn đề.** Ảnh gần trùng trước đây chỉ được gom bằng pHash, và cách này bỏ sót bản sao bị dịch, zoom hay đổi màu.
Kiểm tra lại cho thấy **726/3.463 ảnh val/test là cùng một cảnh với ảnh trong train**. Với JMuBEN2, con số này là
234/253 ảnh test. Có ba nguyên nhân:
- JMuBEN có sẵn các bản augment của cùng một ảnh.
- BRACOL chụp cùng một lá hai lần ở hai khoảng cách.
- Nhiều lá của coffee-leaf-diseases chính là lá BRACOL: 167 nhóm, 1.981 ảnh. Ghi chú cũ trong
  [dataset/PROVENANCE.md](dataset/PROVENANCE.md) nói ngược lại và đã được sửa.

**Cách sửa** ([src/data/regroup.py](src/data/regroup.py), `make data-regroup`):
- Tìm ứng viên trùng bằng đặc trưng ImageNet, rồi xác minh bằng so khớp điểm ảnh ORB + RANSAC.
- Ngưỡng được chỉnh trên các cặp khác nhãn và kiểm tra bằng mắt.
- Gộp nhóm lặp lại cho tới khi không còn cặp mới, rồi chia lại theo đúng quy tắc cũ.

**Kết quả:**
- 3.061 nhóm → 2.406 nhóm. Split mới là train / val / test = 7.464 / 1.474 / 1.952.
- Kiểm tra độc lập bằng một model khác (ConvNeXt + ORB): **0/3.426** ảnh val/test trùng cảnh với train.
- `dataset.zip`, `metadata.csv`, `manifest.csv.gz` đã được tạo lại. Các cặp trùng tìm được lưu ở
  `dataset/near_duplicates.csv`.

| Model EfficientNet-B0 | Split cũ | Split mới |
|---|---|---|
| Test accuracy / macro-F1 | 95,9% / 0,941 | 94,6% / 0,913 |
| Test cũ, chỉ ảnh **không** trùng với train | 94,9% / 0,927 | – |
| Test JMuBEN2 | 100% (96% số ảnh trùng train) | 93,1% |

Phần lớn mức chênh trên split cũ đến từ ảnh trùng. Số của split mới là ước lượng trung thực. Chi tiết nằm ở mục
"Gom nhóm lại" trong [dataset/README.md](dataset/README.md).

### 2. Ảnh chụp ngoài vườn bị đoán là Phoma → thay nền khi train

**Vấn đề.** Khi thử 11 ảnh chụp ngoài vườn, model đoán Phoma với độ tin cậy 0,84–0,99 cho gần như mọi ảnh, kể cả lá
khoẻ và lá gỉ sắt. Nguyên nhân nằm ở dữ liệu train:
- Ảnh kiểu vườn (mặt trên lá, nền cây và đất) chỉ có ở lớp Phoma của JMuBEN.
- Mọi lá khoẻ nguyên lá đều nằm trên giấy trắng.

Vì vậy model học lối tắt *nền vườn ⇒ Phoma*. Test set có cùng độ lệch này nên không phát hiện ra.

**Cách sửa** ([src/vision/background.py](src/vision/background.py), `train.background_swap: 0.5` trong
`configs/vision.yaml`). Khi train, mỗi ảnh nguyên lá trên giấy có 50% khả năng được tách lá và ghép vào một cảnh
vườn tổng hợp:
- Nền đất đỏ, tán lá hoặc lá khô, có làm mờ như chụp thật.
- Vài lá thật bị làm mờ phía sau.
- Lá chính được xoay theo góc bất kỳ, vì ảnh trên giấy lá luôn nằm ngang.

| | Trước | Sau |
|---|---|---|
| Test thường (accuracy / macro-F1) | 94,4% / 0,912 | 94,6% / 0,913 |
| 672 lá test được chuyển sang nền vườn | 33,3% | **87,5%** |
| Ảnh thực địa (đúng / từ chối / **sai**, trên 8 ảnh có nhãn rõ) | 0 / 2 / **6** | 3 / 2 / **3** |

Bộ "lá test chuyển sang nền vườn" dùng cùng cách tạo nền với lúc train, nên con số 87,5% hơi lạc quan.

### 3. Bộ ảnh thực địa ([datasets/field_test](datasets/field_test/README.md))

- 11 ảnh chụp ngoài vườn kèm nhãn trong `labels.csv`. Chạy bằng `python -m vision.field_eval`; kết quả được đưa vào
  model card.
- Cách chấm: **đúng**, **từ chối** (`unknown`, người dùng còn biết để hỏi chuyên gia), hoặc **sai** (tự tin đưa ra một
  bệnh sai, đây là lỗi nguy hiểm nhất).
- Ảnh là của người khác (một số có logo trang web), chỉ dùng để test, không dùng để train.
- **Nhãn hiện là nhãn tạm, chưa được chuyên gia xác nhận.**

### 4. Theo dõi overfitting khi train ([src/vision/train.py](src/vision/train.py))

- Tự dùng GPU nếu có.
- In `val_loss` mỗi epoch.
- Cuối cùng chấm lại trên train với ảnh không augment, để so train với val/test.

Model hiện tại không overfit nặng:
- Accuracy train 98,3%, test 94,6%.
- Loss (cross-entropy thường) train 0,17, test 0,27.
- Model được chọn theo val macro-F1 (early stopping).

### 5. Thay đổi nhỏ khác

- `data.provenance verify` bỏ qua thư mục `dataset/eda/` có trong zip. Trước đây lệnh này báo `extra=2` sau khi giải
  nén.
- Model card có thêm dòng train, cột loss và mục ảnh thực địa.
- Thêm test cho `regroup`, `background`, `field_eval`.

### Hạn chế còn lại

- **Ảnh vườn vẫn sai 3/8.** Lá khoẻ chụp mặt trên còn bóng nước và đốm mắt cua trên cây con vẫn bị đoán Phoma. Dữ
  liệu train gần như không có ảnh mặt trên lá chụp ngoài trời, ngoài ảnh JMuBEN. Cách sửa thật là thu thập ảnh
  vườn có nhãn, ưu tiên vườn Việt Nam.
- **Precision đốm mắt cua chỉ 0,58** (recall 0,94). Model hay gán nhầm lá BRACOL nhãn gỉ sắt / sâu vẽ bùa sang lớp này.
  Lá BRACOL thường mắc nhiều bệnh nhưng chỉ có một nhãn chính.
- **JMuBEN2 có 1.701 ảnh nhưng chỉ là 44 cảnh.** Số liệu theo nguồn này dao động mạnh.
- 11 ảnh thực địa là quá ít và nhãn chưa xác nhận, nên chỉ đủ để thấy lỗi lớn.

## Cấu trúc repo

```
src/
  data/        làm sạch, kiểm tra, gom nhóm trùng, chia dataset
  vision/      train, đánh giá, inference, thay nền, gRPC service
  advisory/    trợ lý LangGraph, knowledge base, kiểm tra thuốc
  api/         FastAPI gateway (/diagnose, /chat, /feedback, /health)
ui/static/     giao diện web (HTML/JS tĩnh, API phục vụ)
pipelines/     Airflow DAGs
infra/         Dockerfile, docker-compose, cấu hình monitoring
configs/       cấu hình YAML (không chứa secret)
protos/        hợp đồng gRPC
tests/         test unit/ và integration/
docs/          tài liệu thiết kế, model card, hướng dẫn nhóm
notebooks/     chỉ để khám phá
dataset/       dataset đã chia: ảnh 224×224, metadata, manifest, EDA (xem dataset/README.md)
datasets/      dataset.zip (Git LFS) và field_test/ (nhãn ảnh thực địa)
models/        model đã train (Git LFS): vision/ là model chính, segmenter/ tách lá, các vision_*/ để so sánh
mlflow.db      lịch sử train MLflow, artifact trong mlruns/ (xem bằng mlflow ui)
```

Docker: `docker compose up --build` (api + vision gRPC). Deploy (Supabase Postgres + Render):
[docs/deploy.md](docs/deploy.md). Chi tiết MVP và giới hạn: [docs/mvp.md](docs/mvp.md). Kết quả model:
[docs/model-card.md](docs/model-card.md).

## Đóng góp

- Hướng kỹ thuật (kiến trúc, interface, công nghệ): [docs/technical-direction.md](docs/technical-direction.md)
- Yêu cầu và thiết kế: [docs/design/](docs/design/README.md)
- Nhánh, commit message, môi trường dev: [CONTRIBUTING.md](CONTRIBUTING.md)
- Tiêu chí hoàn thành: [docs/definition-of-done.md](docs/definition-of-done.md)
