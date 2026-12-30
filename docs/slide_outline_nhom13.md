# Dàn ý Slide Thuyết trình Cuối kỳ — Nhóm 13 (Dành cho Vũ Thu Trang tự thiết kế PowerPoint / Canva)

> Toàn bộ số liệu bên dưới được trích trực tiếp từ kết quả chạy thật của Nhóm 13 (`results/metrics.json`, `results/gold_evaluation.json`, `results/drift_summary.json`, `results/locust_summary.json`).

---

## Slide 1 — Trang bìa
- **Tiêu đề:** Hệ thống Phân tích Cảm xúc Khách hàng & Tự động Phân loại Đánh giá Sản phẩm
- **Phụ đề:** *Customer Review Sentiment & Topic Analysis Platform*
- **Môn học:** Phát triển các hệ thống thông minh | **GVHD:** Hà Thị Thanh
- **Nhóm 13:** Hoàng Thái Minh (B24DTCN144 — Trưởng nhóm), Trần Anh Quốc (B24DTCN153), Trần Ngọc Linh (B24DTCN129), Vũ Thu Trang (B24DTCN172)
- **GitHub:** `https://github.com/TMon283/PTCHTTM`

## Slide 2 — Bài toán & Động lực thực tiễn
- Điểm sao trung bình **không phản ánh đủ** cảm xúc thật:
  - Trên UIT-ViSFD: chỉ **74,0%** đánh giá có nội dung khớp số sao; **9,2%** đánh giá 4–5 sao vẫn mang nội dung chê.
  - Trên tập vàng đa nguồn (150 mẫu): tỉ lệ khớp sao–nội dung còn thấp hơn.
- **Mục tiêu song song:**
  1. Phân loại cảm xúc **3 lớp** (`tiêu cực`, `trung tính`, `tích cực`).
  2. Phân loại **10 khía cạnh đa nhãn** (`BATTERY`, `CAMERA`, `PRICE`, `SER&ACC`, ...) + khám phá **8 chủ đề NMF** không giám sát.
  3. Đóng gói **MLOps đầu–cuối** (DVC, MLflow, ONNX INT8, FastAPI, Streamlit, Evidently, Locust, CI/CD).
- **Hình chèn:** `results/eda_star_vs_content.png`

## Slide 3 — Kiến trúc tổng thể hệ thống (CLO2)
- 3 tầng tách biệt:
  1. **Tầng Dữ liệu & Huấn luyện:** Crawler 3 nguồn → `vi_preprocess.py` (dùng chung chống Training-Serving Skew) → DVC (4 stage + Google Drive) → MLflow → ONNX INT8.
  2. **Tầng Suy luận & Lưu trữ:** FastAPI (`lifespan`, Pydantic v2, `/predict`, `/batch-predict`, `/feedback`, `/stats`) + SQLAlchemy (SQLite/PostgreSQL).
  3. **Tầng Trực quan hóa & Giám sát:** Streamlit Dashboard 6 tab + Evidently Data Drift + Locust Load Testing + GitHub Actions CI.
- **Hình chèn:** `results/so_do_he_thong.png`

## Slide 4 — Dữ liệu đa nguồn, Tiền xử lý & Tập kiểm thử vàng (Trần Anh Quốc)
- **Dữ liệu chuẩn CLO1 (UIT-ViSFD):** 11.102 đánh giá sạch sau khi khử trùng nội bộ & lọc rò rỉ dữ liệu xuyên tập (`train` 7.778 / `dev` 1.108 / `test` 2.216).
- **Dữ liệu đa nguồn chuẩn hóa:** **1.530 đánh giá** (530 Tiki, 500 Shopee đa ngành hàng, 500 Google Reviews) — tuân thủ `robots.txt`, loại bỏ 100% PII.
- **Tiền xử lý tiếng Việt (`src/vi_preprocess.py`):** Chuẩn hóa Unicode, teencode không nhập nhằng, thu gọn ký tự lặp an toàn (`oppo`, `tgdd`), emoji token, tách từ `underthesea` theo mệnh đề.
- **Tập vàng 150 mẫu trên Label Studio (2 annotator: Quốc & Trang):**
  - **Cohen's kappa = 0,8015** (Almost Perfect / Substantial cao), QWK = **0,9280**, 0 ca đảo cực.
- **Hình chèn:** `results/eda_overview.png`

## Slide 5 — So sánh 4 mô hình xử lý thông minh (CLO1 — Trần Ngọc Linh)
- Bảng so sánh trên tập test sạch leakage (2.216 mẫu):
  - **Naive Bayes + TF-IDF:** Acc 0,812 | Sent Macro-F1 **0,654** | Topic Micro-F1 0,744 | CPU 5,9 ms | 11,3 MB
  - **XGBoost + CountVectorizer (3 seeds):** Acc 0,823 | Sent Macro-F1 **0,730** | Topic Micro-F1 0,871 | CPU 8,1 ms | 9,9 MB
  - **XLM-RoBERTa Multi-task:** Sent Macro-F1 cao nhất nhưng nặng **~1,1 GB** (278M params).
  - **ViSoBERT Multi-task → ONNX INT8 (Production):** Vượt chỉ tiêu **Macro-F1 = 0,762 (≥ 0,75)**, **Topic Micro-F1 = 0,833**, nhãn hiếm `STORAGE` đạt **0,712**, nén còn **133,6 MB**, độ trễ CPU đầu–cuối **30,7 ms** (nhanh gần gấp 10 lần SLA 300 ms).
- **Hình chèn:** `results/model_comparison.png`, `results/confusion_matrices.png`

## Slide 6 — Đánh giá ngoài miền (OOD) & Khám phá chủ đề
- **Domain Shift trên tập vàng 150 mẫu:**
  - Tiki (gần miền điện tử): Macro-F1 **0,754** (rất tốt).
  - Shopee (đa ngành) & Google Reviews (dịch vụ/ẩm thực): giảm về **0,585–0,670** → khẳng định giá trị của vòng lặp `/feedback` và tái huấn luyện đa miền.
- **Khám phá 8 chủ đề NMF không giám sát:** Camera & Thiết kế, Lỗi kỹ thuật, Nhân viên phục vụ, Pin & Sạc, Chơi game, Ổn định chung, Giá & Cấu hình, Cảm biến mở khóa.
- **Hình chèn:** `results/gold_ood_eval.png`, `results/topic_f1.png`

## Slide 7 — Demo Giao diện Dashboard Streamlit 6 Tab (Vũ Thu Trang)
- Giới thiệu 6 tab đầu–cuối kết nối trực tiếp FastAPI:
  1. **Tổng quan:** KPI + bộ lọc nguồn & khoảng thời gian (`created_at`).
  2. **Theo sản phẩm & nguồn:** Khoanh vùng đánh giá tiêu cực mới nhất.
  3. **Chủ đề / Khía cạnh & NMF:** 10 khía cạnh có giám sát + biểu đồ **8 chủ đề NMF**.
  4. **Dự đoán trực tiếp:** Gọi `/predict` + biểu mẫu **Feedback Loop** (`/feedback`) lưu DB.
  5. **Phân tích hàng loạt (CSV):** Upload CSV, tự lọc dòng rỗng, chia lô ≤ 150 dòng/request gọi `/batch-predict`, tải kết quả `.csv`.
  6. **Giám sát Data Drift:** Cảnh báo tự động + nhúng báo cáo HTML tương tác Evidently.
- **Hình chèn:** Ảnh chụp màn hình thực tế Dashboard (`dashboard_overview.png`, `dashboard_nmf.png`, `dashboard_batch_csv.png`, `dashboard_drift.png`).

## Slide 8 — Giám sát Data Drift (Evidently) & Kiểm thử tải (Locust) (Vũ Thu Trang)
- **Kiểm thử tải Locust (30 concurrent users, 30 giây):**
  - Tổng **1.199 requests**, **0% lỗi**, thông lượng **43,75 req/s**.
  - Độ trễ tổng hợp: **p50 = 19 ms**, **p95 = 59 ms**, **p99 = 100 ms** (đạt chuẩn SLA < 300 ms).
  - `POST /predict`: p50 = 21 ms, p95 = 68 ms (27,0 req/s); `POST /batch-predict` (5 câu/lô): p50 = 22 ms, p95 = 53 ms.
- **Giám sát Data Drift (Evidently + KS/Chi-square):**
  - So sánh 509 mẫu tham chiếu vs 509 mẫu gần nhất: phát hiện drift trên **3/3 đặc trưng** (`word_count`, `char_count`, `sentiment`, tỉ lệ tích cực dịch chuyển 50,3% → 63,9%, p < 0,001).
  - Hệ thống tự động kích hoạt cảnh báo `CRITICAL` (`retrain_recommended = true`).
- **Chất lượng mã:** **0 lỗi Ruff**, **23/24 pytest pass** (1 skip ONNX khi chưa kéo file >100 MB).
- **Hình chèn:** `results/drift_overview.png`

## Slide 9 — Đóng gói, Triển khai & Hướng phát triển
- **Đã sẵn sàng vận hành:** Docker Compose (`api` + `dashboard`), CI GitHub Actions, hướng dẫn deploy công khai Render + Streamlit Community Cloud (`docs/deploy_public_guide.md`).
- **Hướng phát triển:**
  - Bật Google Places API live định kỳ qua GitHub Secrets.
  - Tự động hóa Active Learning từ bảng `user_feedback` + tập vàng đa ngành hàng để fine-tune ViSoBERT đa miền.
  - Cải thiện nhận diện câu mỉa mai và tiếng Việt không dấu.

## Slide 10 — Tổng kết & Q&A
- Tóm tắt 4 điểm mạnh của Nhóm 13: Dữ liệu sạch + Tập vàng κ=0,8015 | 4/4 mô hình CLO1 + ONNX INT8 (30,7 ms) | MLOps đầy đủ (DVC/MLflow/FastAPI/CI) | Dashboard 6 tab + Evidently Drift + Locust 43,75 RPS (0% lỗi).
- Cảm ơn giảng viên & mời đặt câu hỏi + Demo trực tiếp.

