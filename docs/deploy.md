# Deploy CoffeeDoc (Supabase + Render)

Mục tiêu: chạy bản MVP trên Internet, miễn phí, không cần quản trị server.

| Thành phần | Dịch vụ | Ghi chú |
|---|---|---|
| Database (lịch sử hội thoại, request log, feedback) | **Supabase** (Postgres, gói free) | Code dùng SQLAlchemy, chỉ cần `DATABASE_URL` |
| API + web UI + model ONNX | **Render** web service (Docker, gói free) | Có thể thay bằng Railway, Koyeb, Fly.io: cùng một Dockerfile |
| File model | **GitHub Release** của repo | Image Docker không chứa model (`models/` trong git là file Git LFS); API tự tải lần đầu qua `VISION_MODEL_URL` |

Chọn Supabase thay MongoDB vì dữ liệu ở đây có dạng bảng (request, message, feedback) và code đã dùng SQLAlchemy. Dev dùng SQLite, production dùng Postgres mà không phải sửa code. Supabase còn có sẵn SQL editor để xem và xuất dữ liệu phục vụ đánh giá.

## 1. Supabase

1. Tạo project tại <https://supabase.com> (region gần Việt Nam: *Southeast Asia (Singapore)*). Lưu lại database password.
2. **SQL Editor** → dán nội dung [`infra/supabase/schema.sql`](../infra/supabase/schema.sql) → **Run**. Bước này tạo 3 bảng `requests`, `messages`, `feedback` và bật RLS. RLS chặn anon key đọc dữ liệu hội thoại qua REST API tự sinh của Supabase. API của mình kết nối bằng mật khẩu database nên không bị RLS ảnh hưởng. Bước này cũng có thể bỏ qua vì API tự tạo bảng khi khởi động.
3. **Connect** → **Transaction pooler** → copy URI, dạng:

   ```
   postgresql://postgres.<project-ref>:<PASSWORD>@aws-0-ap-southeast-1.pooler.supabase.com:6543/postgres
   ```

   Dán nguyên URI này vào `DATABASE_URL`. Code tự chuyển sang driver psycopg 3 và tắt prepared statements để tương thích với pooler (`src/api/storage.py`).

Kiểm tra từ máy local: `DATABASE_URL=<uri> make serve-api`, rồi mở <http://localhost:8000/health>. Mục `database` phải là `ok`. Chạy test với Supabase: `TEST_DATABASE_URL=<uri> pytest tests/unit/test_storage.py`.

## 2. Upload model

Model lấy từ `models/vision/` (có sẵn trong git qua Git LFS, hoặc sau khi `make train`, `make benchmark model-card`):

```bash
gh release create model-v1 models/vision/model.onnx models/vision/model_meta.json \
  --title "Vision model v1" --notes "$(python -c "import json;m=json.load(open('models/vision/model_meta.json'));print(m['model_version'], 'test macro-F1', round(m['test']['macro_f1'],3))")"
```

Khi đó `VISION_MODEL_URL=https://github.com/<owner>/<repo>/releases/download/model-v1`. Repo private thì asset cần token. Trường hợp này nên dùng một bucket public, ví dụ Supabase Storage → bucket public → upload 2 file → lấy URL thư mục.

## 3. Render

1. <https://render.com> → **New** → **Blueprint** → chọn repo (file [`render.yaml`](../render.yaml)).
2. Điền `DATABASE_URL` (bước 1) và `VISION_MODEL_URL` (bước 2). Render tự sinh `ADMIN_TOKEN`; xem giá trị trong tab *Environment*.
3. Deploy. Lần chạy đầu API tải model (khoảng 20 MB). Mở `https://<service>.onrender.com`.
   - Tab **Thống kê** cần nhập `ADMIN_TOKEN`.
   - `/docs` là trang OpenAPI.
   - `/metrics` dành cho Prometheus.

Gói free của Render sẽ "ngủ" sau 15 phút không có truy cập. Lần mở đầu tiên sau đó mất khoảng 30–60 giây.

## 4. Biến môi trường

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `DATABASE_URL` | `sqlite:///data/coffeedoc.db` | SQLite (dev) hoặc Postgres/Supabase (`postgres://`, `postgresql://` đều được) |
| `VISION_MODEL_DIR` | `models/vision` | Thư mục model |
| `VISION_MODEL_URL` | rỗng | Tải `model.onnx` + `model_meta.json` nếu chưa có |
| `DETECTOR_MODEL_DIR` | `models/detector` | Leaf detector (tách từng lá trong ảnh nhiều lá). Không có thì mọi ảnh được chẩn đoán như ảnh một lá |
| `DETECTOR_MODEL_URL` | rỗng | Tải `leaf_detector.int8.onnx` + `leaf_detector.json` nếu chưa có. File ~92 MB, khi chạy cần thêm ~1 GB RAM và ~5 s/ảnh trên CPU, nên gói free 512 MB của Render **không đủ**: để trống biến này trên gói free |
| `VISION_GRPC_ADDR` | rỗng | Rỗng = chạy model trong process. `host:50051` = gọi Vision service qua gRPC (docker compose) |
| `ADMIN_TOKEN` | rỗng | Nếu đặt, `GET /stats` cần header `X-Admin-Token` |
| `RATE_LIMIT_PER_MINUTE` | 30 | Số request mỗi IP mỗi phút cho `/diagnose`, `/chat` |
| `LLM_PROVIDER` | `none` | `none` (trả lời bằng cách ghép đoạn KB) / `ollama` / `openai` (+ `LLM_MODEL`, `LLM_API_KEY`, `LLM_BASE_URL`) |

## 5. Dữ liệu và quyền riêng tư

- Ảnh và heatmap **không được lưu**. Hệ thống chỉ lưu nhãn, độ tin cậy, câu hỏi và câu trả lời theo `session_id` ngẫu nhiên.
- Lịch sử chỉ xem được khi biết `session_id`. UI lưu danh sách phiên trong `localStorage` của trình duyệt.
- Xoá dữ liệu cũ (ví dụ sau 90 ngày) trong Supabase SQL editor:

  ```sql
  delete from messages where created_at < now() - interval '90 days';
  delete from requests where created_at < now() - interval '90 days';
  ```
