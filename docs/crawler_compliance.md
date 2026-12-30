# Đánh giá Pháp lý, Điều khoản Sử dụng & Tuân thủ `robots.txt` (Crawler Compliance)

- **Người thực hiện:** Trần Anh Quốc (`B24DTCN153` — Phụ trách Dữ liệu & Crawler, Nhóm 13)
- **Ngày kiểm tra trực tiếp:** 30/12/2026
- **Phạm vi:** 3 nguồn thu thập đánh giá sản phẩm/dịch vụ tiếng Việt: **Tiki**, **Shopee**, **Google Reviews**.

---

## 1. Kết quả kiểm tra trực tiếp `robots.txt` & Điều khoản API

| Nguồn | Đường dẫn kiểm tra | Quy định chính ghi nhận từ `robots.txt` / Chính sách | Chiến lược thu thập tuân thủ của Nhóm 13 |
| :--- | :--- | :--- | :--- |
| **Tiki** | `https://tiki.vn/robots.txt` | `User-agent: *` cấm `/customer/review`, `/api/v2/me/`, `/api/v2/reviews/writable`, `/top/` và các truy vấn spam. **Không cấm** endpoint công khai chỉ đọc `/api/v2/reviews` và `/api/personalish/v1/blocks/listings`. | Gọi API chỉ đọc công khai (`tiki.vn/api/v2/reviews`) kèm `User-Agent` định danh nghiên cứu (`PTCHTTM-ResearchCrawler/1.0`), giới hạn tốc độ `delay >= 0.6s`, retry có backoff khi gặp `429/5xx`. Khi gặp trang WAF/chống bot của CDN, dừng gọi ngay (không vượt WAF) và bổ sung bằng kho học thuật Tiki tiếng Việt công khai (`p-storm/vietnamese-electronics-product-reviews`, cấu hình `tiki`) giữ nguyên các mẫu live đã cào. |
| **Shopee** | `https://shopee.vn/robots.txt` | Cấm `/buyer/*/rating/`, `/user/`, `/order/`, `/cart/`, `/checkout/`, `/shop/*/details`… Endpoint `/api/v2/item/get_ratings` áp dụng cơ chế chống bot nghiêm ngặt (yêu cầu đăng nhập / trả `403` hoặc CAPTCHA). | **Tuyệt đối không vượt CAPTCHA / anti-bot.** Chỉ gọi lịch sự khi có `shop_id`/`item_id` hợp lệ và dừng ngay khi gặp `403/429`. Sử dụng nguồn dự phòng hợp lệ là các kho dữ liệu đánh giá Shopee tiếng Việt công khai phục vụ học thuật (GitHub / HuggingFace), chuẩn hóa về cùng lược đồ 9 trường. |
| **Google Reviews** | `https://www.google.com/robots.txt` | `User-agent: *` quy định `Disallow: /maps/` (cấm cào trực tiếp giao diện HTML Google Maps). | **Không cào HTML Google Maps.** Sử dụng **Google Places API (New)** chính thức (`places.googleapis.com/v1/places/{id}` và `places:searchText`) với `X-Goog-Api-Key` đọc từ biến môi trường `GOOGLE_PLACES_API_KEY` (`.env` / GitHub Secrets). Khi chưa nạp API key, tự động dùng nguồn dữ liệu đánh giá địa điểm/dịch vụ tiếng Việt công khai trên HuggingFace để đảm bảo pipeline tái lập được. |

---

## 2. Nguyên tắc bảo vệ quyền riêng tư (Privacy & PII Removal)

Theo chuẩn thiết kế trong `crawler/base.py` (`SCHEMA_FIELDS`) và `src/vi_preprocess.py`:

1. **Không thu thập và không lưu trữ PII:** Các trường định danh người đánh giá như `user_id`, `username`, `full_name`, `avatar_url`, `email`, `phone` bị loại bỏ hoàn toàn trước khi ghi xuống `data/raw/*.jsonl`.
2. **Lược đồ tối giản 9 trường:** Chỉ giữ `review_id`, `source`, `product_id`, `product_name`, `category`, `content`, `rating`, `created_at`, `crawled_at`.
3. **Ẩn danh nội dung tự do:** Nếu người dùng tự viết số điện thoại hoặc đường link cá nhân trong nội dung bình luận, `src/vi_preprocess.py` tự động lọc bỏ bằng regex (`PHONE_RE`, `URL_RE`) trước khi huấn luyện và suy luận.
4. **Quản lý bí mật (Secrets Hygiene):** `GOOGLE_PLACES_API_KEY` không bao giờ được hardcode trong mã nguồn hay commit lên Git (`.env` nằm trong `.gitignore`; trên CI dùng `${{ secrets.GOOGLE_PLACES_API_KEY }}`).

---

## 3. Khử trùng lũy tiến & Trách nhiệm vận hành

- **Idempotent Deduplication:** Mọi bản ghi lưu qua `crawler/base.py:save_jsonl()` đều khử trùng theo cả `(source, review_id)` và `(source, content.lower())`, đảm bảo chạy lại nhiều lần không sinh trùng lặp.
- **Lịch chạy chừng mực:** GitHub Actions `.github/workflows/crawl.yml` chỉ kích hoạt định kỳ 1 lần/tuần (`0 2 * * 0` UTC), tránh gây tải cho máy chủ nguồn.
- **Mục đích sử dụng:** Dữ liệu chỉ dùng cho mục đích học tập, nghiên cứu học thuật trong môn *Phát triển các hệ thống thông minh* (PTIT — Nhóm 13), không sử dụng cho mục đích thương mại.
