# Hệ thống Phân tích Cảm xúc Khách hàng & Tự động Phân loại Đánh giá Sản phẩm

**Customer Review Sentiment & Topic Analysis Platform** — **Nhóm 13**  
Môn học: *Phát triển các hệ thống thông minh* | Giảng viên hướng dẫn: **Hà Thị Thanh**

## 1. Thành viên & Phân công tiến độ (Mốc hiện tại: ~50% nền tảng cốt lõi)

| Thành viên | MSSV | Vai trò | Phần đã hoàn thành (~50% nền tảng) | Phần thành viên tiếp tục hoàn thiện (~50% còn lại) |
| :--- | :--- | :--- | :--- | :--- |
| **Hoàng Thái Minh** | `B24DTCN144` | Trưởng nhóm — Backend & MLOps | Hoàn thiện cấu trúc repo, sửa lỗi `vi_preprocess.py`, FastAPI (`lifespan`, validation, DB log, `/feedback`, hỗ trợ ONNX + XGBoost), SQLAlchemy DB, Docker Compose, DVC, CI/CD, `pytest` & `ruff` xanh 100% | Ghép CD tự động deploy lên Render/Cloud Run khi nhóm chốt môi trường public |
| **Trần Anh Quốc** | `B24DTCN153` | Dữ liệu & Crawler | Đã chạy crawler Tiki thật (`crawler/tiki_reviews.py`), khung crawler Shopee & Google Reviews, `src/prepare_data.py` lọc leakage | Mở rộng thu thập Shopee/Google Reviews (cấu hình `GOOGLE_PLACES_API_KEY`), gán nhãn tập vàng trên Label Studio & tính Cohen's kappa, cấu hình DVC remote Google Drive (`dvc push`) |
| **Trần Ngọc Linh** | `B24DTCN129` | Mô hình & Đánh giá (CLO1) | **Hoàn thành 100% CLO1:** Chạy đủ 4/4 mô hình (`Naive Bayes`, `XGBoost + CountVectorizer`, `XLM-RoBERTa`, `ViSoBERT Multi-task`) trên cùng tập sạch leakage, đủ Accuracy/Precision/Recall/F1/Confusion Matrix/Latency CPU, xử lý lệch lớp + tối ưu ngưỡng `dev`, MLflow tracking, xuất & kiểm chứng **ViSoBERT ONNX INT8** (`models/visobert_onnx/`), phân tích lỗi & kiểm thử hành vi | Đã hoàn thành toàn bộ phần phụ trách (sẵn sàng hỗ trợ review báo cáo & phản biện) |
| **Vũ Thu Trang** | `B24DTCN172` | Dashboard, Kiểm thử & Báo cáo | Đã chạy bản Streamlit baseline (`dashboard/app.py`) kết nối API + DB, có sẵn khung `src/monitor_drift.py` (Evidently) và `locustfile.py` | Nâng cấp Dashboard (upload batch CSV, biểu đồ NMF, tab Drift), chạy kiểm thử tải Locust & Evidently drift, deploy public URL, chụp ảnh màn hình Dashboard và hoàn thiện Slide thuyết trình cuối kỳ |

---

## 2. Cấu trúc thư mục

```text
PTCHTTM/
├── .github/workflows/
│   ├── ci.yml                  # Lint (ruff), Unit/API tests (pytest), Docker build check
│   └── crawl.yml               # Lịch chạy crawler hàng tuần (cron)
├── api/main.py                 # FastAPI Inference Service (/health, /predict, /batch-predict, /feedback, /stats)
├── crawler/                    # Bộ thu thập dữ liệu 3 nguồn: Tiki, Shopee, Google Reviews
├── dashboard/app.py            # Streamlit Dashboard đọc DB/CSV và gọi Inference API
├── src/
│   ├── vi_preprocess.py        # Tiền xử lý tiếng Việt dùng chung train & serving (underthesea)
│   ├── prepare_data.py         # Tải UIT-ViSFD, khử trùng, lọc data leakage xuyên tập
│   ├── run_experiments.py      # Huấn luyện, đánh giá (Accuracy/P/R/F1/Latency), MLflow tracking
│   ├── export_onnx.py          # Kiến trúc Multi-task Transformer & xuất ONNX INT8
│   ├── db.py                   # Tầng lưu trữ SQLAlchemy (SQLite mặc định / PostgreSQL)
│   └── monitor_drift.py        # Khung giám sát Data Drift bằng Evidently
├── tests/                      # Unit test tiền xử lý, pipeline dữ liệu và API smoke/robustness test
├── notebooks/                  # Notebook Colab chạy Transformer dùng trực tiếp mã nguồn src/
├── data/                       # Dữ liệu thô & đã xử lý (quản lý bằng DVC)
├── models/                     # Trọng số đã huấn luyện (nb.pkl, xgb.pkl, visobert_onnx/)
├── results/                    # metrics.json, biểu đồ EDA/so sánh, mẫu tiền xử lý & lỗi
├── PTCHTTM/                    # Báo cáo, Kế hoạch và Lịch trình chi tiết (Nhóm 13)
├── dvc.yaml & params.yaml      # Pipeline DVC đọc trực tiếp siêu tham số từ params.yaml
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

### 3.2. Chạy pipeline dữ liệu & huấn luyện mô hình
```bash
# 1. Thu thập dữ liệu 3 nguồn (Tiki live + Shopee/Google)
python crawler/run_all.py

# 2. Chuẩn bị dữ liệu UIT-ViSFD, lọc trùng xuyên split & tách từ
python src/prepare_data.py

# 3. Chạy thực nghiệm baseline (Naive Bayes + XGBoost + MLflow + sinh models/xgb.pkl & predictions.csv)
python src/run_experiments.py

# (Dành cho Trần Ngọc Linh chạy trên GPU — huấn luyện đủ 4 mô hình + xuất ONNX INT8)
python src/run_experiments.py --include-transformers
```

Hoặc tái lập toàn bộ bằng **DVC**:
```bash
dvc status
dvc repro
# Khi đã cấu hình remote Google Drive / S3:
# dvc remote add -d storage gdrive://<FOLDER_ID>
# dvc push / dvc pull
```

### 3.3. Chạy Web App (API + Dashboard)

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

### 3.4. Kiểm thử tự động, Lint & MLflow UI
```bash
ruff check src api dashboard crawler tests
pytest -v tests
mlflow ui --backend-store-uri sqlite:///mlflow.db
```
