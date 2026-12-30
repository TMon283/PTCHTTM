# Hướng dẫn Triển khai Public Demo (Render + Streamlit Community Cloud)

Tài liệu dành cho bước triển khai công khai (Milestone M4 — Vũ Thu Trang, Nhóm 13).

## 1. Kiến trúc triển khai Public
- **Backend Inference API (`api/main.py`):** Triển khai bằng Docker trên **Render Web Service** (tệp cấu hình có sẵn: [`render.yaml`](../render.yaml) và [`Dockerfile`](../Dockerfile)).
  - Khi chưa đồng bộ tệp `model_int8.onnx` (>100 MB), API tự động chạy mượt bằng mô hình dự phòng `models/xgb.pkl` (~8 ms/mẫu CPU) đã có sẵn trong repo.
- **Frontend Dashboard (`dashboard/app.py`):** Triển khai trực tiếp từ GitHub trên **Streamlit Community Cloud** (đọc `requirements-dashboard.txt`).

---

## 2. Bước 1 — Deploy Inference API lên Render (5 phút)
1. Truy cập https://dashboard.render.com và đăng nhập bằng tài khoản GitHub.
2. Chọn **New +** → **Blueprint** (hoặc **Web Service** → chọn repo `TMon283/PTCHTTM`, nhánh `main`).
3. Nếu dùng **Blueprint**, Render tự đọc [`render.yaml`](../render.yaml) với cấu hình sẵn:
   - **Runtime:** Docker (`./Dockerfile`)
   - **Health Check Path:** `/health`
   - **Environment Variables:**
     - `MODEL_BACKEND=auto`
     - `PORT=8000`
     - `CORS_ORIGINS=*` *(tùy chọn, mặc định đã là `*`)*
4. Bấm **Apply / Create Web Service** và chờ build hoàn tất (~3–5 phút).
5. Kiểm tra API hoạt động bằng cách mở trình duyệt:
   - `https://<ten-service-cua-ban>.onrender.com/health` → trả về `{"status": "ok", "backend": "xgboost", ...}`
   - `https://<ten-service-cua-ban>.onrender.com/docs` → giao diện Swagger UI tương tác.

> **Lưu ý gói Render Free tier:** Dịch vụ sẽ tự ngủ sau 15 phút không có truy cập; lượt gọi đầu tiên sau khi ngủ mất khoảng 30–50 giây để khởi động lại (cold start). Dashboard đã được cấu hình timeout 25–60s và thông báo thân thiện cho trạng thái này.

---

## 3. Bước 2 — Deploy Dashboard lên Streamlit Community Cloud (3 phút)
1. Truy cập https://share.streamlit.io và đăng nhập bằng GitHub.
2. Bấm **Create app** → **Yup, I have an app**:
   - **Repository:** `TMon283/PTCHTTM`
   - **Branch:** `main`
   - **Main file path:** `dashboard/app.py`
3. Bấm **Advanced settings...** → chọn **Python version: 3.11** và thêm vào mục **Secrets**:
   ```toml
   API_URL = "https://<ten-service-cua-ban>.onrender.com"
   ```
   *(Lưu ý: Streamlit Cloud tự động cài gói từ `requirements.txt` nếu có ở thư mục gốc. Nếu muốn build nhanh hơn và tránh cài `torch` trên Streamlit Cloud, đặt tên hoặc trỏ tệp dependency nhẹ gồm 4 dòng của `requirements-dashboard.txt`: `streamlit`, `pandas`, `requests`, `sqlalchemy`.)*
4. Bấm **Deploy!** và chờ khởi chạy.
5. Kiểm tra đủ 6 tab trên URL public:
   - Sidebar báo xanh **API Online**
   - Tab **Tổng quan**, **Theo sản phẩm & nguồn**, **Chủ đề / Khía cạnh & NMF** hiển thị biểu đồ
   - Tab **Dự đoán trực tiếp** và **Phân tích hàng loạt (CSV)** gọi API thành công
   - Tab **Giám sát Data Drift** hiển thị KPI cảnh báo và nhúng báo cáo Evidently HTML.

