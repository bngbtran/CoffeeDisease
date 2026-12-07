# Nguồn gốc & giấy phép dữ liệu

> Task #11 · Module 2. Data – Thu thập & EDA

`dataset/` hiện chứa **dataset đã gộp và clean** (xem [README.md](README.md)), được build từ 3 bộ dữ liệu công khai dưới đây.
Bản raw (`dataset.rar` và các thư mục giải nén) **đã được xoá** ngày 07/12/2026 theo quyết định của nhóm; thông tin bên dưới đủ để
tải lại và build lại khi cần (mục 4).

## 1. Các nguồn

| Thư mục raw (khi tải lại, đặt trong `raw/`) | Bộ dữ liệu gốc | Tác giả | Phát hành | DOI / link | Giấy phép | Số ảnh local |
|---|---|---|---|---|---|---|
| `JMuBEN/Cerscospora`, `JMuBEN/Leaf rust`, `JMuBEN/Phoma` | **JMuBEN** (v1) | Jennifer Jepkoech, Benson Kenduiywo, David Mugo, Edna Chebet | 26/03/2021, Mendeley Data | [10.17632/t2r6rszp5c.1](https://data.mendeley.com/datasets/t2r6rszp5c/1) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | 22.588 |
| `JMuBEN/Healthy`, `JMuBEN/Miner` | **JMuBEN2** (v1) | Jennifer Jepkoech, David Mugo, Benson Kenduiywo, Edna Chebet | 26/03/2021, Mendeley Data | [10.17632/tgv3zb82nd.1](https://data.mendeley.com/datasets/tgv3zb82nd/1) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | 35.961 |
| `coffee-leaf-diseases/`, `train_classes.csv`, `test_classes.csv`, `mask_colors.csv` | **Coffee leaf diseases** (Kaggle, v3) | Moses Odhiambo (`badasstechie`) | 15/10/2021, cập nhật 06/11/2021 | [kaggle.com/datasets/badasstechie/coffee-leaf-diseases](https://www.kaggle.com/datasets/badasstechie/coffee-leaf-diseases) | [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) | 1.664 ảnh + 1.664 mask |

- **Bài báo mô tả JMuBEN / JMuBEN2:** Jepkoech J., Mugo D. M., Kenduiywo B. K., Too E. C. (2021). *Arabica coffee leaf images
  dataset for coffee leaf disease detection and classification.* Data in Brief 36:107142.
  DOI [10.1016/j.dib.2021.107142](https://doi.org/10.1016/j.dib.2021.107142), [PMC8165403](https://pmc.ncbi.nlm.nih.gov/articles/PMC8165403/).
- Ảnh JMuBEN chụp lá cà phê Arabica ở Kenya, đã cắt thành ô nhỏ (chủ yếu 128×128) và **có ảnh augment** (xem EDA).
- Mô tả trên Kaggle của coffee-leaf-diseases: "1700+ images of coffee leaves with various diseases. Has annotations and image
  masks to eliminate backgrounds." Trang Kaggle **không ghi nguồn ảnh gốc**. Kiểu ảnh (nguyên lá trên nền giấy, 2048×1024)
  giống bộ BRACOL (Krohling et al., 2019, [10.17632/yy2k5y8mxg.1](https://data.mendeley.com/datasets/yy2k5y8mxg/1),
  CC BY 4.0) nhưng **chưa xác nhận**; không ghi BRACOL là nguồn khi chưa đối chiếu được.

## 2. Thông tin lấy dữ liệu

| Mục | Giá trị |
|---|---|
| Ngày tải | 06/12/2026 |
| File raw nhóm đã dùng (đã xoá) | `dataset.rar`, 988.308.295 byte, SHA-256 `39cbe8e5a6f3b1eadf8614620274375388015fc83f8777426a72390c6f29c7b5`; giải nén ra 61.880 file (2,06 GB) |
| Bố cục raw | Hai bộ JMuBEN và JMuBEN2 đặt chung trong `JMuBEN/` (giữ tên thư mục lớp gốc, kể cả lỗi chính tả `Cerscospora`); `coffee-leaf-diseases/{train,test}/{images,masks}`; `train_classes.csv`, `test_classes.csv`, `mask_colors.csv` ở gốc |
| Dataset đã build | `dataset/` – 7.084 ảnh 224×224; [`manifest.csv.gz`](manifest.csv.gz) chứa SHA-256 từng file; [`metadata.csv`](metadata.csv) truy ngược mỗi ảnh về file raw (`orig_relpath`, `orig_md5`) |
| Ngày build | 07/12/2026, `src/data/build_dataset.py` (seed 42) |

### Lệch so với số liệu công bố

| Lớp | Công bố (Mendeley) | Local | Ghi chú |
|---|---|---|---|
| Cerscospora | 7.682 | 7.681 | Thiếu 1; cả 3 lớp JMuBEN đều thiếu đúng 1 ảnh, có thể do cách đếm của tác giả hoặc bản nén |
| Leaf rust | 8.337 | 8.336 | Gồm 8.192 `.jpg` + 144 `.jpeg` |
| Phoma | 6.572 | 6.571 | |
| Healthy, Miner | Không ghi trên Mendeley | 18.983, 16.978 | |
| Tổng JMuBEN + JMuBEN2 | 58.555 (theo bài báo) | 58.549 | Thiếu 6 ảnh |
| coffee-leaf-diseases | "1700+" | 1.664 | |

## 3. Nghĩa vụ giấy phép

| Giấy phép | Áp dụng cho | Nhóm phải làm |
|---|---|---|
| CC BY 4.0 | JMuBEN, JMuBEN2 | Ghi công tác giả + link + giấy phép trong README, báo cáo, slide và model card; ghi rõ là đã chỉnh sửa (clean, resize) |
| CC BY-SA 3.0 | coffee-leaf-diseases | Ghi công như trên. **Share-alike:** nếu phát hành lại ảnh hoặc ảnh đã xử lý (VD: chia sẻ dataset đã clean công khai) thì phải dùng cùng giấy phép CC BY-SA. Model huấn luyện trên dữ liệu này nên ghi rõ nguồn trong model card |

Dataset đã build là **tác phẩm phái sinh** của cả 3 nguồn nên phải ghi công đủ 3 nguồn. Vì có ảnh từ coffee-leaf-diseases
(CC BY-SA 3.0), nếu phát hành công khai dataset này thì phải dùng giấy phép CC BY-SA. Repo không phát hành lại ảnh (ảnh không nằm
trong git). Khi chia sẻ cho nhóm qua DVC remote / Google Drive, để chế độ riêng tư và kèm file này.

**Trích dẫn đề xuất (BibTeX):**

```bibtex
@data{jepkoech2021jmuben,
  author = {Jepkoech, Jennifer and Kenduiywo, Benson and Mugo, David and Chebet, Edna},
  title  = {JMuBEN}, publisher = {Mendeley Data}, version = {V1}, year = {2021},
  doi    = {10.17632/t2r6rszp5c.1}
}
@data{jepkoech2021jmuben2,
  author = {Jepkoech, Jennifer and Mugo, David and Kenduiywo, Benson and Chebet, Edna},
  title  = {JMuBEN2}, publisher = {Mendeley Data}, version = {V1}, year = {2021},
  doi    = {10.17632/tgv3zb82nd.1}
}
@article{jepkoech2021arabica,
  author  = {Jepkoech, Jennifer and Mugo, David Muchangi and Kenduiywo, Benson K. and Too, Edna Chebet},
  title   = {Arabica coffee leaf images dataset for coffee leaf disease detection and classification},
  journal = {Data in Brief}, volume = {36}, pages = {107142}, year = {2021},
  doi     = {10.1016/j.dib.2021.107142}
}
@misc{odhiambo2021coffeeleaf,
  author = {Odhiambo, Moses}, title = {Coffee leaf diseases}, year = {2021},
  howpublished = {Kaggle, \url{https://www.kaggle.com/datasets/badasstechie/coffee-leaf-diseases}},
  note = {Version 3, CC BY-SA 3.0}
}
```

## 4. Kiểm tra dataset và build lại từ raw

Kiểm tra bản local (mỗi thành viên sau khi nhận dataset):

```bash
python -m data.provenance verify   # so sánh dataset/ với manifest.csv.gz (exit 1 nếu lệch)
python -m data.provenance lock     # (tuỳ chọn) bật read-only
python -m data.provenance build    # tạo lại manifest - CHỈ khi nhóm thống nhất thay dataset
```

Build lại từ raw (chỉ khi cần thay đổi cách xử lý):

1. Tải 3 bộ ở mục 1 về `raw/` (đã nằm trong `.gitignore`) theo đúng bố cục ở mục 2.
2. `make data-build`, tương đương `python -m data.build_dataset --raw raw --out dataset_build`. Lần đầu sẽ quét lại thống kê ảnh mất khoảng 6 phút.
3. So sánh `dataset_build/` với `dataset/`, rồi thay thế và chạy `python -m data.provenance build`.

Bản tải lại có thể khác bản cũ một vài file (số ảnh công bố và số ảnh local đã lệch nhau sẵn, xem bảng trên). `orig_md5` trong
`metadata.csv` dùng để đối chiếu.
