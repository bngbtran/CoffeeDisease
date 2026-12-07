# Knowledge base (v0)

Tài liệu tiếng Việt mà Advisory Assistant truy xuất để trả lời. Mỗi file Markdown có front matter:

```yaml
id: rust                      # duy nhất
title: ...
disease: rust                 # healthy | rust | cercospora | phoma | miner | general
source: ...                   # nguồn hiển thị trong trích dẫn
status: draft-unverified      # draft-unverified | verified
verify_against: [...]         # tài liệu chính thống cần đối chiếu
```

Văn bản được chia theo tiêu đề `##`, mỗi mục là một chunk để truy xuất.

## Trạng thái

**Toàn bộ tài liệu v0 là `draft-unverified`.** Nội dung do nhóm tự tổng hợp từ kiến thức bảo vệ thực vật phổ biến để MVP chạy được
end-to-end, **chưa** được đối chiếu với tài liệu của Cục Trồng trọt và BVTV, Viện KHKT Nông Lâm nghiệp Tây Nguyên (WASI) hay
khuyến nông địa phương. Ứng dụng luôn hiển thị disclaimer. Trước khi demo hoặc dùng thật, cần:

1. Đối chiếu từng mục với nguồn trong `verify_against`; sửa nội dung, ghi `source` là văn bản gốc kèm trang, rồi đổi `status: verified`.
2. Thay `pesticides.csv` bằng danh mục trích từ Thông tư 75/2025/TT-BNNMT (+ 28/2026/TT-BNNMT), chỉ giữ dòng cho cà phê.

## `pesticides.csv`

| Cột | Ý nghĩa |
|---|---|
| `active_ingredient` | Tên hoạt chất (không dấu, chữ thường) |
| `aliases` | Tên khác, cách viết khác, phân cách bằng `|` |
| `status` | `allowed_coffee` (được khuyến cáo / đăng ký cho cà phê) hoặc `banned` (cấm sử dụng tại Việt Nam) |
| `target` | Đối tượng phòng trừ (tham khảo) |
| `note` | Ghi chú, nguồn cần đối chiếu |

Pesticide checker chỉ cho phép hoạt chất `allowed_coffee`. Hoạt chất `banned` hoặc không có trong danh sách sẽ bị loại khỏi câu trả lời.
