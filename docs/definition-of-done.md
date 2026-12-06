# Definition of Done

Một task chỉ được chuyển Status sang **Xong** trong MasterSheet khi đạt đủ điều kiện chung và điều kiện theo loại task.

## Điều kiện chung (mọi task)

- [ ] Deliverable đúng như cột "Mô tả / Deliverable" của task.
- [ ] Code đã push lên `dev`, commit theo Conventional Commits.
- [ ] Lint, type-check và test chạy qua (`make check` hoặc các lệnh tương đương trong CONTRIBUTING.md).
- [ ] Không có dữ liệu, model, secrets trong git.
- [ ] Tài liệu liên quan đã cập nhật (README, `docs/`, docstring cho hàm public).

Status **Đã test** khi task đã được chạy thử end-to-end cùng các phần liên quan (VD: endpoint gọi được từ UI, pipeline chạy hết các bước).

## Theo loại task

| Loại | Thêm điều kiện |
|---|---|
| Code (data, vision, advisory, api) | Có unit test cho logic chính; coverage phần code mới ≥ 80%; type hints đầy đủ. |
| Data / cleaning | Chạy lại được bằng 1 lệnh (idempotent), tham số trong `configs/`, có số liệu trước/sau, dữ liệu version bằng DVC. |
| Model / thực nghiệm | Run được log lên MLflow (params, metrics, artifact), tái lập được với seed cố định. |
| LLM / prompt | Prompt có version, đã chạy trên golden set, compliance thuốc = 100%. |
| Service / deployment | Chạy được trong docker-compose, có healthcheck, cấu hình qua biến môi trường. |
| Tài liệu / slide | Thống nhất với `docs/technical-direction.md`. |
