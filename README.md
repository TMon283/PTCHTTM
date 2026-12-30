# Hệ thống Phân tích Cảm xúc Khách hàng & Tự động Phân loại Đánh giá Sản phẩm

**Customer Review Sentiment & Topic Analysis Platform** — **Nhóm 13**  
Môn học: *Phát triển hệ thống thông minh* | Giảng viên hướng dẫn: **Hà Thị Thanh**

## 1. Thành viên & Phân công tiến độ (Mốc hiện tại: 36/39 đầu việc — ~92%)

- **Live Public Demo Dashboard (Streamlit Cloud + Render API):** https://ptchttm-aktm7y8w8lof8xklcw7mpp.streamlit.app

| Thành viên | MSSV | Vai trò | Phần đã hoàn thành | Phần thành viên tiếp tục hoàn thiện |
| :--- | :--- | :--- | :--- | :--- |
| **Hoàng Thái Minh** | `B24DTCN144` | Trưởng nhóm — Backend & MLOps | Hoàn thiện cấu trúc repo, sửa lỗi `vi_preprocess.py`, FastAPI (`lifespan`, validation, DB log, `/feedback`, hỗ trợ ONNX + XGBoost), SQLAlchemy DB, Docker Compose, DVC, CI/CD, `pytest` & `ruff` xanh 100% | Ghép CD tự động deploy lên Render/Cloud Run khi nhóm chốt môi trường public |
| **Trần Anh Quốc** | `B24DTCN153` | Dữ liệu & Crawler | **Hoàn thành 100% Dữ liệu & Crawler:** Kiểm tra trực tiếp `robots.txt` & pháp lý (`docs/crawler_compliance.md`), mở rộng bộ 3 crawler đạt **1.530 đánh giá** (530 Tiki, 500 Shopee đa ngành hàng, 500 Google Reviews + Places API New `place_id`/`searchText` đọc `.env`), bộ Label Studio (`docs/annotation_guideline.md`, `configs/label_studio_config.xml`), gán nhãn tập vàng 150 mẫu đa nguồn (**Cohen's kappa = 0,8015**, QWK = 0,9280) + đánh giá ngoài miền OOD (`src/gold_evaluation.py`), cấu hình & script DVC remote Google Drive (`docs/dvc_gdrive_setup.md`, `scripts/setup_dvc_remote.sh/.ps1`) + 5 unit test mới | Đã hoàn thành toàn bộ phần phụ trách (khi nhóm có `GOOGLE_PLACES_API_KEY` và Google Drive Folder ID chỉ cần điền vào `.env` và chạy 1 lệnh `setup_dvc_remote`) |
| **Trần Ngọc Linh** | `B24DTCN129` | Mô hình & Đánh giá (CLO1) | **Hoàn thành 100% CLO1:** Chạy đủ 4/4 mô hình (`Naive Bayes`, `XGBoost + CountVectorizer`, `XLM-RoBERTa`, `ViSoBERT Multi-task`) trên cùng tập sạch leakage, đủ Accuracy/Precision/Recall/F1/Confusion Matrix/Latency CPU, xử lý lệch lớp + tối ưu ngưỡng `dev`, MLflow tracking, xuất & kiểm chứng **ViSoBERT ONNX INT8** (`models/visobert_onnx/`), phân tích lỗi & kiểm thử hành vi | Đã hoàn thành toàn bộ phần phụ trách (sẵn sàng hỗ trợ review báo cáo & phản biện) |
| **Vũ Thu Trang** | `B24DTCN172` | Dashboard, Kiểm thử & Báo cáo | **Hoàn thành Dashboard, Giám sát, Kiểm thử tải & Public Demo:** Nâng cấp Streamlit Dashboard 6 tab (`dashboard/app.py`: lọc thời gian, biểu đồ 8 chủ đề NMF, upload batch CSV gọi `/batch-predict`, tab Evidently Data Drift), hoàn thiện & chạy thật `src/monitor_drift.py` (KS/Chi-square, cảnh báo tự động, HTML + biểu đồ) và `locustfile.py` (30 users, 1.199 req, 0% lỗi, 43,75 RPS, p50 = 19 ms, p95 = 59 ms), thêm 5 unit test (`tests/test_trang_dashboard_drift.py`), deploy public Render + Streamlit Cloud, chụp & chèn 4 ảnh Dashboard vào Báo cáo + dàn ý slide (`docs/slide_outline_nhom13.md`); đồng gán nhãn tập vàng | Hoàn thiện file Slide thuyết trình `.pptx` cuối kỳ |

---

## 2. Cấu trúc thư mục

```text
PTCHTTM/
├── .github/workflows/
│   ├── ci.yml                  # Lint (ruff), Unit/API/Crawler/Gold tests (pytest), Docker build check
│   └── crawl.yml               # Lịch chạy crawler hàng tuần (cron)
├── api/main.py                 # FastAPI Inference Service (/health, /predict, /batch-predict, /feedback, /stats)
├── configs/
│   └── label_studio_config.xml # Giao diện gán nhãn Label Studio (3 lớp cảm xúc + 10 khía cạnh)
├── crawler/                    # Bộ thu thập dữ liệu 3 nguồn: Tiki, Shopee (đa ngành hàng), Google Places API (New)
├── dashboard/app.py            # Streamlit Dashboard đọc DB/CSV và gọi Inference API
├── docs/
│   ├── crawler_compliance.md   # Báo cáo kiểm tra robots.txt, điều khoản & bảo vệ PII
│   ├── annotation_guideline.md # Hướng dẫn gán nhãn tập vàng & thang Cohen's kappa
│   ├── dvc_gdrive_setup.md     # Hướng dẫn gắn DVC remote Google Drive đồng bộ dữ liệu & ONNX
│   ├── deploy_public_guide.md  # Hướng dẫn triển khai Public Demo (Render + Streamlit Cloud)
│   └── slide_outline_nhom13.md # Dàn ý 10 slide thuyết trình cuối kỳ Nhóm 13
├── src/
│   ├── vi_preprocess.py        # Tiền xử lý tiếng Việt dùng chung train & serving (underthesea)
│   ├── prepare_data.py         # Tải UIT-ViSFD, khử trùng, lọc data leakage xuyên tập
│   ├── gold_evaluation.py      # Xuất task Label Studio, tính Cohen's kappa & đánh giá ngoài miền OOD
│   ├── run_experiments.py      # Huấn luyện, đánh giá (Accuracy/P/R/F1/Latency), MLflow tracking
│   ├── export_onnx.py          # Kiến trúc Multi-task Transformer & xuất ONNX INT8
│   ├── db.py                   # Tầng lưu trữ SQLAlchemy (SQLite mặc định / PostgreSQL)
│   └── monitor_drift.py        # Khung giám sát Data Drift bằng Evidently
├── scripts/                    # Script sinh Báo cáo, Kế hoạch, Lịch trình, Sơ đồ & gắn DVC Google Drive
├── tests/                      # Unit test tiền xử lý, dữ liệu, crawler, Label Studio/kappa, API & Dashboard/Drift (24 tests)
├── notebooks/                  # Notebook Colab chạy Transformer dùng trực tiếp mã nguồn src/
├── data/
│   ├── raw/                    # Dữ liệu thô 3 nguồn (1.530 đánh giá: Tiki/Shopee/Google)
│   ├── processed/              # Dữ liệu đã tiền xử lý & predictions.csv
│   └── gold/                   # Tập kiểm thử vàng 150 mẫu đa nguồn (Label Studio tasks & annotations)
├── models/                     # Trọng số đã huấn luyện (nb.pkl, xgb.pkl, visobert_onnx/)
├── results/                    # metrics.json, gold_kappa.json, gold_evaluation.json & toàn bộ biểu đồ
├── PTCHTTM/                    # Kế hoạch dự án, Báo cáo dự án cuối khóa & Lịch trình chi tiết (Nhóm 13)
├── dvc.yaml & params.yaml      # Pipeline DVC 4 stage (crawl, prepare, train, gold_eval)
├── Dockerfile & Dockerfile.dashboard & docker-compose.yml & render.yaml
└── locustfile.py               # Kịch bản kiểm thử tải API
```

---

## 3. Cài đặt & Chạy nhanh (Quickstart)

### 3.1. Tạo môi trường Python 3.11
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
```

### 3.2. Chạy pipeline dữ liệu, tập vàng Label Studio & huấn luyện mô hình
```bash
# 1. Thu thập dữ liệu 3 nguồn (Tiki + Shopee đa ngành hàng + Google Places API / open fallback)
#    (Điền GOOGLE_PLACES_API_KEY trong .env để bật chế độ Google Places API live)
python crawler/run_all.py

# 2. Chuẩn bị dữ liệu UIT-ViSFD, lọc trùng xuyên split & tách từ
python src/prepare_data.py

# 3. Xuất task Label Studio, tính Cohen's kappa & đánh giá ngoài miền (OOD) trên tập vàng 150 mẫu
python src/gold_evaluation.py export-tasks
python src/gold_evaluation.py compute-kappa
python src/gold_evaluation.py evaluate

# 4. Chạy thực nghiệm baseline (Naive Bayes + XGBoost + MLflow + sinh models/xgb.pkl & predictions.csv)
python src/run_experiments.py

# (Chạy trên GPU — huấn luyện đủ 4 mô hình + xuất ViSoBERT ONNX INT8)
python src/run_experiments.py --include-transformers
```

### 3.3. Đồng bộ dữ liệu & tệp ONNX INT8 (>100 MB) bằng DVC Google Drive
Xem chi tiết tại [`docs/dvc_gdrive_setup.md`](docs/dvc_gdrive_setup.md):
```bash
# Gắn remote Google Drive dùng chung cho nhóm bằng 1 lệnh (macOS/Linux):
bash scripts/setup_dvc_remote.sh <GDRIVE_FOLDER_ID>
# Hoặc trên Windows PowerShell:
# .\scripts\setup_dvc_remote.ps1 -FolderId <GDRIVE_FOLDER_ID>

# Đẩy / kéo dữ liệu & tệp models/visobert_onnx/model_int8.onnx:
dvc push -r gdrive
dvc pull -r gdrive
```

### 3.4. Chạy Web App (API + Dashboard)

**Cách 1 — Chạy trực tiếp trên máy:**
```bash
# Terminal 1: Chạy Inference API (cổng 8000, tài liệu OpenAPI tại http://localhost:8000/docs)
uvicorn api.main:app --host 0.0.0.0 --port 8000

# Terminal 2: Chạy Streamlit Dashboard (cổng 8501)
streamlit run dashboard/app.py
```

**Cách 2 — Chạy bằng Docker Compose:**
```bash
docker compose up --build
```

### 3.5. Tạo lại Bộ tài liệu PTIT (Kế hoạch, Báo cáo, Lịch trình, Sơ đồ)
```bash
python scripts/build_diagram.py results/so_do_he_thong.png
python scripts/build_schedule.py PTCHTTM/Lich_trinh_chi_tiet.xlsx
node scripts/build_plan.js PTCHTTM/Ke_hoach_du_an.docx
node scripts/build_report.js PTCHTTM/Bao_cao_du_an.docx results
```

### 3.6. Kiểm thử tự động, Lint & MLflow UI
```bash
ruff check src api dashboard crawler tests
pytest -v tests
mlflow ui --backend-store-uri sqlite:///mlflow.db
```
