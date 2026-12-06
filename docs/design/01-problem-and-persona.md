# 1. Problem definition & user persona

> Task #4 · Module 1. Requirements & Design · PIC: TranBNB

## 1.1. Bối cảnh

| Chỉ số | Giá trị | Nguồn |
|---|---|---|
| Diện tích cà phê cả nước (niên vụ 2024–2025) | 731.900 ha, trong đó 678.500 ha cho thu hoạch | Bộ NN&MT, dẫn theo [MAE](https://en.mae.gov.vn/coffee-exports-hit-record-high-of-84-bln-9069.htm) |
| Tỉ trọng Tây Nguyên | khoảng 80–92% diện tích (tuỳ nguồn và cách tính) | [Daily Coffee News](https://dailycoffeenews.com/2025/06/05/vietnam-coffee-report-production-exports-and-consumption-all-rising), [Böll Foundation](https://th.boell.org/en/2026/01/22/brewing-billions-vietnam) |
| Kim ngạch xuất khẩu 2025 | khoảng 8,4 tỷ USD (kỷ lục) | [MAE](https://en.mae.gov.vn/coffee-exports-hit-record-high-of-84-bln-9069.htm) |
| Thiệt hại năng suất do bệnh gỉ sắt (*Hemileia vastatrix*) | thường được trích 30–50% khi không kiểm soát; Colombia 2007 giảm 31% | [Lucid fact sheet](https://apps.lucidcentral.org/ppp_v9/pdf/web_full/coffee_rust_141.pdf), [Agronomía Mesoamericana](https://www.scielo.sa.cr/pdf/am/v31n3/2215-3608-am-31-03-00517.pdf) |

Số liệu trên dùng cho slide "Problem". Khi trích trong báo cáo, ghi rõ niên vụ và nguồn như bảng.

## 1.2. Vấn đề

Bệnh trên lá cà phê (gỉ sắt, đốm mắt cua, Phoma, sâu đục lá) cần được nhận diện sớm và xử lý đúng thuốc. Trong thực tế:

1. **Nhận diện chậm hoặc sai.** Nông hộ nhỏ thường tự đoán bằng mắt hoặc hỏi người bán thuốc. Một số bệnh có triệu chứng ban đầu giống nhau (đốm vàng, đốm nâu).
2. **Thiếu người tư vấn.** Cán bộ khuyến nông phụ trách nhiều xã, không xuống vườn kịp mùa bệnh.
3. **Dùng thuốc không đúng.** Nguy cơ dùng hoạt chất không có trong danh mục được phép cho cà phê, hoặc sai liều. Điều này ảnh hưởng đến sức khoẻ, môi trường và dư lượng khi xuất khẩu.
4. **Tài liệu khó tra cứu.** Hướng dẫn của Cục BVTV, WASI và khuyến nông nằm rải rác trong PDF, khó tìm đúng đoạn khi cần.

> **Problem statement.** Nông dân trồng cà phê cần biết lá cây đang bị bệnh gì và nên xử lý thế nào **ngay tại vườn**, bằng tiếng Việt dễ hiểu, với khuyến nghị **có nguồn** và **chỉ dùng thuốc được phép**.

## 1.3. User persona

### Persona chính: Anh Y Đăm, nông dân

| Thuộc tính | Mô tả |
|---|---|
| Hồ sơ | 42 tuổi, Đắk Lắk, 1,5 ha Robusta, học hết cấp 2 |
| Thiết bị | Smartphone Android tầm trung, 4G chập chờn ngoài vườn |
| Mục tiêu | Biết lá bị bệnh gì, phun thuốc gì, phun khi nào, tốn bao nhiêu |
| Nỗi đau | Phải chờ người bán thuốc tư vấn; từng phun nhầm thuốc nhưng bệnh không giảm |
| Hành vi | Dùng Zalo và Facebook hằng ngày, thích hỏi bằng câu ngắn, không đọc tài liệu dài |
| Kỳ vọng với sản phẩm | Chụp 1 tấm là có kết quả; câu trả lời ngắn, có bước làm cụ thể |

### Persona phụ: Chị Lan, cán bộ khuyến nông xã

| Thuộc tính | Mô tả |
|---|---|
| Hồ sơ | 30 tuổi, kỹ sư nông học, phụ trách 3 thôn |
| Mục tiêu | Kiểm tra nhanh ảnh nông dân gửi; tra cứu nguồn chính thống để dẫn lại |
| Nỗi đau | Nhận quá nhiều ảnh qua Zalo; phải tự tra danh mục thuốc mỗi lần |
| Kỳ vọng với sản phẩm | Thấy độ tin cậy, vùng bệnh (heatmap) và **trích nguồn** để tự kiểm chứng |

## 1.4. Khi nào nên / không nên dùng ML

| Nên dùng ML | Không nên dùng ML (hoặc không chỉ dùng ML) |
|---|---|
| Phân loại bệnh từ ảnh lá: có dữ liệu gán nhãn (JMuBEN, coffee-leaf-diseases), mẫu hình ảnh khó viết thành luật | **Kiểm tra thuốc được phép**: là tra cứu danh mục pháp lý, dùng luật (lookup + fuzzy match), không để LLM tự quyết |
| Tìm đoạn tài liệu liên quan (retrieval): câu hỏi tự do bằng tiếng Việt | **Liều lượng, thời gian cách ly**: lấy nguyên văn từ tài liệu, LLM chỉ diễn đạt lại và phải trích nguồn |
| Diễn đạt lại tài liệu kỹ thuật thành lời dễ hiểu (LLM) | **Bệnh ở rễ, thân, quả** hoặc nguyên nhân dinh dưỡng: ngoài dữ liệu ảnh lá, chuyển sang hỏi triệu chứng và khuyên gặp cán bộ khuyến nông |

## 1.5. Phạm vi

- **Trong phạm vi:** 5 nhãn lá (`healthy`, `rust`, `cercospora`, `miner`, `phoma`) + `unknown`; tư vấn tiếng Việt có trích nguồn; kiểm tra thuốc theo danh mục; feedback.
- **Ngoài phạm vi:** app mobile native, detection vùng bệnh (YOLO), tự thu thập ảnh mới, chẩn đoán bệnh ngoài lá, tư vấn giá thuốc.
