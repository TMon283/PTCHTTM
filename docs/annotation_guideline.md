# Hướng dẫn Gán nhãn Tập kiểm thử Vàng (Gold Test Set) trên Label Studio

- **Người biên soạn:** Trần Anh Quốc (`B24DTCN153` — Phụ trách Dữ liệu & Crawler, Nhóm 13)
- **Người đồng gán nhãn (Annotator 2):** Vũ Thu Trang (`B24DTCN172`)
- **Mục tiêu:** Xây dựng tập kiểm thử vàng ngoài miền (Out-of-Domain Gold Test Set) gồm **150 đánh giá thật đa nguồn** (**50 Tiki + 50 Shopee + 50 Google Reviews**) được gán nhãn độc lập bởi 2 thành viên, đo độ đồng thuận **Cohen's kappa** ($\kappa$) và dùng để đánh giá khả năng khái quát hóa của các mô hình huấn luyện trên UIT-ViSFD.

---

## 1. Quy ước nhãn Cảm xúc (3 lớp — bắt buộc chọn đúng 1 nhãn)

| Nhãn | Định nghĩa & Tiêu chí nhận diện | Ví dụ minh họa |
| :--- | :--- | :--- |
| **`tích cực`** | Người viết hài lòng rõ rệt, khen chất lượng sản phẩm/dịch vụ/giá/giao hàng; có thể có góp ý nhỏ không ảnh hưởng đáng kể tới trải nghiệm chung. | *"Giao hàng siêu nhanh, máy đẹp pin trâu, rất đáng tiền."* |
| **`trung tính`** | Đánh giá mang tính trung lập, "tạm ổn / bình thường / dùng được", hoặc **vừa khen vừa chê ngang nhau** (ví dụ: khen hình thức nhưng chê giao chậm / giá cao), hoặc chỉ mô tả khách quan/đặt câu hỏi. | *"Áo vải ổn nhưng form hơi rộng và giao hơi lâu."* |
| **`tiêu cực`** | Người viết không hài lòng, phàn nàn rõ rệt về lỗi sản phẩm, chất lượng kém, hàng không giống mô tả, phục vụ tệ, giá quá đắt so với chất lượng, hoặc thể hiện thất vọng/giận dữ. | *"Hàng giao sai màu, vải mỏng, nhắn shop không trả lời, quá thất vọng."* |

### Quy tắc xử lý tình huống biên (Edge Cases)
1. **Không phụ thuộc tuyệt đối vào số sao (`rating`):** Chỉ dựa trên *nội dung văn bản* (như EDA trên UIT-ViSFD đã chỉ ra 9,2% đánh giá 4–5 sao có nội dung chê).
2. **Câu mỉa mai / phủ định kép:** Gán theo ý nghĩa thực tế của người viết (*"đợi gần nửa tháng mới giao, nhanh thật sự"* → `tiêu cực`).
3. **Teencode & thiếu dấu:** Tự đọc hiểu ngữ cảnh tiếng Việt thực tế (*"sp ko dc tot lam"* → `tiêu cực`; *"hang dep giao nhanh 10d"* → `tích cực`).
4. **Khen sản phẩm nhưng chê dịch vụ/giao hàng (hoặc ngược lại):**
   - Nếu lời chê ở mức nhẹ (góp ý phụ) và lời khen áp đảo → `tích cực`.
   - Nếu khen và chê cân bằng → `trung tính`.
   - Nếu lỗi nghiêm trọng (hỏng, thiếu hàng, thái độ tệ) → `tiêu cực`.

---

## 2. Quy ước nhãn Chủ đề / Khía cạnh (Đa nhãn — tương thích 10 khía cạnh UIT-ViSFD)

Để đối chiếu trực tiếp với đầu ra đa nhãn của mô hình huấn luyện trên UIT-ViSFD, tập vàng sử dụng đúng bộ 10 khía cạnh chuẩn hóa, mở rộng ngữ nghĩa cho đa ngành hàng (Tiki / Shopee / Google Reviews):

| Mã nhãn | Ý nghĩa trên điện tử (UIT-ViSFD) | Ánh xạ mở rộng cho đa nguồn (Shopee / Google Reviews) |
| :--- | :--- | :--- |
| **`GENERAL`** | Đánh giá chung về sản phẩm/trải nghiệm | Nhận xét tổng thể (*hài lòng, ổn, đáng tiền, rất tốt, thất vọng*) |
| **`PRICE`** | Giá bán, khuyến mãi, đáng tiền | Giá cả, phí ship, chi phí so với chất lượng |
| **`SER&ACC`** | Phục vụ, nhân viên, bảo hành, phụ kiện, giao hàng | Giao hàng, đóng gói, thái độ shop/nhân viên, tư vấn, không gian phục vụ |
| **`DESIGN`** | Thiết kế, ngoại hình, màu sắc, chất liệu | Kiểu dáng, form dáng, đường may, mẫu mã, thẩm mỹ, bài trí quán |
| **`FEATURES`** | Tính năng, công dụng sản phẩm | Công dụng thực tế, hương vị/mùi hương/chất liệu nổi bật, thực đơn/món ăn |
| **`PERFORMANCE`** | Hiệu năng, tốc độ, độ mượt, độ bền hoạt động | Hiệu quả sử dụng, độ bền, tốc độ/chất lượng hoạt động thực tế |
| **`BATTERY`** | Pin, thời lượng pin, sạc | Pin, dung lượng pin, sạc nhanh/chậm |
| **`CAMERA`** | Camera, chụp ảnh, quay phim | Camera, chất lượng ống kính/ảnh chụp |
| **`SCREEN`** | Màn hình, hiển thị, cảm ứng | Màn hình, độ sáng, kích thước hiển thị |
| **`STORAGE`** | Bộ nhớ, dung lượng lưu trữ | Bộ nhớ RAM/ROM, dung lượng thẻ nhớ |

> **Lưu ý:** Mỗi đánh giá luôn có ít nhất 1 khía cạnh (mặc định `GENERAL` nếu chỉ nhận xét chung chung như *"Hài lòng"*, *"Rất tốt"*).

---

## 3. Quy trình gán nhãn 2 vòng trên Label Studio & Tính Cohen's Kappa

### Bước 1 — Cài đặt & Khởi tạo dự án Label Studio
```bash
pip install label-studio
label-studio start --port 8080
```
1. Tạo project mới: **`PTCHTTM-Nhom13-Gold-Test-Set`**.
2. Vào **Settings → Labeling Interface → Code**, dán toàn bộ nội dung từ file [`configs/label_studio_config.xml`](../configs/label_studio_config.xml).
3. Vào **Import**, nạp file [`data/gold/label_studio_tasks.json`](../data/gold/label_studio_tasks.json) (được sinh tự động bằng `python src/gold_evaluation.py export-tasks`).

### Bước 2 — Gán nhãn độc lập & Xuất kết quả
- **Annotator 1 (Trần Anh Quốc)** và **Annotator 2 (Vũ Thu Trang)** gán nhãn độc lập trên cùng 150 mẫu (không nhìn nhãn của nhau).
- Xuất kết quả dạng **JSON** từ Label Studio vào `data/gold/label_studio_annotations.json`.

### Bước 3 — Tính Cohen's Kappa, Hợp nhất (Adjudication) & Đánh giá ngoài miền
```bash
python src/gold_evaluation.py compute-kappa
python src/gold_evaluation.py evaluate
```

### Bước 4 — Thang đánh giá độ đồng thuận (Landis & Koch, 1977)
| Giá trị Cohen's $\kappa$ | Mức độ đồng thuận |
| :---: | :--- |
| $< 0,00$ | Kém (Poor) |
| $0,00 - 0,20$ | Rất thấp (Slight) |
| $0,21 - 0,40$ | Trung bình thấp (Fair) |
| $0,41 - 0,60$ | Trung bình (Moderate) |
| $0,61 - 0,80$ | Khá cao (Substantial) |
| $0,81 - 1,00$ | Rất cao / Gần như tuyệt đối (Almost Perfect) |

- **Ngưỡng đạt yêu cầu của Nhóm 13:** $\kappa \ge 0,75$ (Substantial trở lên). Mọi mẫu bất đồng giữa 2 annotator đều được thảo luận và chốt nhãn đồng thuận cuối cùng (`adjudicated_label`) trước khi dùng làm tập kiểm thử vàng.
