# Quy ước làm việc

## 1. Nhánh

| Nhánh | Vai trò |
|---|---|
| `dev` | **Nhánh push code chung của cả nhóm.** Mọi người commit và push trực tiếp lên `dev`. |
| `main` | Bản ổn định để nộp / demo. Chỉ cập nhật bằng cách merge `dev` vào `main` ở các mốc. Không push trực tiếp. |

Luồng làm việc hằng ngày:

```bash
git checkout dev
git pull --rebase origin dev     # luôn lấy code mới nhất trước khi làm và trước khi push
# ... code + test ...
git add <file>
git commit -m "feat(data): remove corrupt images"
git pull --rebase origin dev     # tránh merge commit thừa
git push origin dev
```

- Mỗi người commit bằng **tài khoản GitHub của chính mình** (điểm cá nhân được tính qua phân tích commit, ±20%).
- Commit nhỏ, thường xuyên; mỗi commit một thay đổi có ý nghĩa.
- Trước khi push: chạy test của phần mình sửa, không push code làm hỏng `dev`.
- Muốn thử nghiệm lớn có thể tạo nhánh riêng `feat/<stt>-<mô-tả>` rồi merge lại vào `dev` khi xong.

## 2. Commit message: Conventional Commits

```
<type>(<scope tuỳ chọn>): <mô tả ngắn, thì hiện tại>
```

| type | Khi nào |
|---|---|
| `feat` | Tính năng mới |
| `fix` | Sửa lỗi |
| `docs` | Tài liệu |
| `refactor` | Sửa code không đổi hành vi |
| `test` | Thêm / sửa test |
| `build` / `ci` | Dependency, Docker, GitHub Actions |
| `chore` | Việc lặt vặt khác |
| `perf`, `style`, `revert` | Hiệu năng, format, revert |

Scope gợi ý: `data`, `vision`, `advisory`, `api`, `ui`, `pipeline`, `infra`.
VD: `feat(advisory): add pesticide compliance checker`, `fix(api): handle empty image upload`.

Nếu đã cài hook (mục 3), hook `commit-msg` sẽ chặn message sai định dạng.

## 3. Môi trường dev

Yêu cầu: Python 3.11–3.12, Git, Docker. Khuyến nghị dùng [uv](https://docs.astral.sh/uv/) (tự tải đúng phiên bản Python vào `.venv`).

```bash
pip install uv          # một lần
uv sync                 # tạo .venv với dependency cơ bản + dev (pytest, ruff, black, mypy, pre-commit)
uv sync --extra vision  # thêm dependency của module mình làm: data | vision | advisory | api | ui
uv run pre-commit install --install-hooks
uv run pre-commit install --hook-type commit-msg
```

Lệnh thường dùng (Linux/macOS/WSL có `make`; trên Windows chạy lệnh ở cột phải):

| make | Lệnh tương đương |
|---|---|
| `make lint` | `uv run ruff check src tests` |
| `make format` | `uv run black src tests` |
| `make typecheck` | `uv run mypy src` |
| `make test` | `uv run pytest` |
| `make check` | lint + typecheck + test |

## 4. Không commit

- Dữ liệu raw (`raw/`), file nén khác (`*.rar`, `*.zip`, trừ `datasets/dataset.zip`): dùng Google Drive.
- Ảnh dataset, model (`models/vision*/`), `mlflow.db` và `mlruns/` đã có trong git từ 08/12/2026 (file `.onnx`,
  `.pt` qua Git LFS). Chỉ commit lại khi thật sự thay đổi: dataset build lại, hoặc model mới tốt hơn model đang có.
- Secrets: `.env`. Hook `detect-private-key` và `check-added-large-files` (> 5 MB) sẽ chặn.

## 5. Tài liệu liên quan

- Hướng kỹ thuật chung: [docs/technical-direction.md](docs/technical-direction.md)
- Khi nào một task được coi là xong: [docs/definition-of-done.md](docs/definition-of-done.md)
