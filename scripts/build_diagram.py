"""Generate system architecture diagram aligned with real repository code (Windows & Linux safe)."""
import math
import os
import sys

from PIL import Image, ImageDraw, ImageFont


def load_font(size: int, bold: bool = False):
    candidates = [
        r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\segoeuib.ttf" if bold else r"C:\Windows\Fonts\segoeui.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def main(out_path: str):
    W, H = 2000, 1520
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    f_title = load_font(38, bold=True)
    f_head = load_font(25, bold=True)
    f_body = load_font(21, bold=False)

    def box(x, y, w, h, head, lines, fill, outline="#333333"):
        d.rounded_rectangle([x, y, x + w, y + h], 18, fill=fill, outline=outline, width=3)
        d.text((x + w / 2, y + 16), head, font=f_head, fill="black", anchor="ma")
        for i, t in enumerate(lines):
            d.text((x + w / 2, y + 56 + i * 30), t, font=f_body, fill="#222222", anchor="ma")

    def arrow(x1, y1, x2, y2):
        d.line([x1, y1, x2, y2], fill="#444444", width=5)
        a = math.atan2(y2 - y1, x2 - x1)
        L = 20
        p1 = (x2 - L * math.cos(a - 0.4), y2 - L * math.sin(a - 0.4))
        p2 = (x2 - L * math.cos(a + 0.4), y2 - L * math.sin(a + 0.4))
        d.polygon([(x2, y2), p1, p2], fill="#444444")

    d.text((W / 2, 24), "Sơ đồ kiến trúc hệ thống — Nhóm 13 (Hoàn thành CLO1 4/4 mô hình + ONNX & Nền tảng MLOps)", font=f_title, fill="#1F3864", anchor="ma")

    BLUE, GREEN, YEL, ORG, PUR, GRAY = "#dbe9f7", "#dff2df", "#fff4cc", "#fde3cf", "#ece0f5", "#eeeeee"

    # Row 1: Sources
    srcs = [
        ("Tiki [Đã chạy thật]", ["tiki.vn/api/v2/reviews"]),
        ("Shopee [Đang mở rộng]", ["API / open VN corpus"]),
        ("Google Reviews [Đang mở rộng]", ["Places API / fallback"]),
        ("UIT-ViSFD [Đã chạy thật]", ["11.122 đánh giá gán tay"]),
    ]
    for i, (head, lines) in enumerate(srcs):
        box(60 + i * 480, 100, 420, 110, head, lines, GRAY)
        arrow(270 + i * 480, 210, 1000, 270)

    # Row 2: Crawler & DVC
    box(460, 270, 1080, 140, "Crawler Pipeline (crawler/run_all.py + GitHub Actions cron)",
        ["Thu thập chuẩn hóa schema, bỏ PII, chống trùng theo review_id",
         "Quản lý dữ liệu & pipeline bằng DVC (dvc.yaml + params.yaml)"], BLUE)
    arrow(1000, 410, 1000, 460)

    # Row 3: Preprocess + Leakage check
    box(160, 460, 820, 170, "Tiền xử lý tiếng Việt dùng chung (src/vi_preprocess.py)",
        ["Strip HTML/URL/SĐT, NFC, chuẩn hóa dấu, emoji",
         "Squeeze an toàn (>=3 ký tự), teencode không nhập nhằng",
         "Tách từ theo ranh giới mệnh đề bằng underthesea"], GREEN)
    box(1040, 460, 800, 170, "Chuẩn bị dữ liệu & Gán nhãn (src/prepare_data.py)",
        ["Khử trùng nội bộ & lọc rò rỉ xuyên tập train/dev/test",
         "Nhãn cảm xúc 3 lớp + 10 khía cạnh đa nhãn từ UIT-ViSFD",
         "Mở rộng: tập vàng Label Studio + Cohen's kappa"], GREEN)
    arrow(980, 545, 1040, 545)
    arrow(1000, 630, 1000, 690)

    # Row 4: Training + MLflow
    box(60, 690, 1300, 200, "Huấn luyện & Đánh giá CLO1 — 4/4 Mô hình [Đã hoàn thành]",
        ["Naive Bayes + TF-IDF   |   XGBoost + CountVectorizer (3 seed, balanced, scale_pos_weight)",
         "XLM-RoBERTa Multi-task   |   ViSoBERT Multi-task (RTX 3060 GPU) -> Xuất ONNX INT8",
         "Đánh giá: Accuracy, Precision, Recall, Macro/Micro-F1, Confusion Matrix, Latency CPU, CheckList",
         "Khám phá chủ đề không giám sát bằng NMF (fit riêng trên tập train, lọc stopwords)"], YEL)
    box(1420, 690, 520, 200, "MLflow Tracking [Đã tích hợp]",
        ["Lưu params, Precision/Recall/F1,", "latency, dung lượng từng mô hình", "(mlruns/ + MLflow UI)"], YEL)
    arrow(1360, 790, 1420, 790)
    arrow(1560, 890, 1300, 950)

    # Row 5: CI/CD + API + DB
    box(60, 950, 560, 180, "CI/CD (.github/workflows/ci.yml)",
        ["Ruff lint + Pytest (unit/data/API)", "Build Docker API & Dashboard", "CD lên Render/Cloud Run (P1)"], ORG)
    box(700, 950, 760, 180, "Inference API (api/main.py — FastAPI + Docker)",
        ["Nạp model 1 lần (lifespan), Pydantic v2 strict validation",
         "Phục vụ chính: ViSoBERT ONNX INT8 (dự phòng: XGBoost)",
         "GET /health, /stats | POST /predict, /batch-predict, /feedback"], ORG)
    box(1540, 950, 400, 180, "CSDL (src/db.py)",
        ["SQLAlchemy ORM:", "SQLite (local) /", "PostgreSQL (Docker)", "Lưu log & feedback"], ORG)
    arrow(620, 1040, 700, 1040)
    arrow(1460, 1040, 1540, 1040)
    arrow(1080, 1130, 1080, 1190)

    # Row 6: Dashboard + Drift
    box(360, 1190, 760, 180, "Dashboard (dashboard/app.py — Streamlit)",
        ["Tổng quan theo nguồn (Tiki/Shopee/Google/UIT-ViSFD)",
         "Theo sản phẩm, biểu đồ khía cạnh, dự đoán trực tiếp",
         "Form góp ý chỉnh nhãn (Feedback Loop)"], PUR)
    box(1200, 1190, 740, 180, "Giám sát & Tải (Evidently + Locust)",
        ["Khung sẵn: src/monitor_drift.py & locustfile.py",
         "Đang mở rộng: báo cáo Drift HTML + kiểm thử tải"], PUR)
    arrow(1740, 1130, 1600, 1190)
    d.line([1940, 1280, 1980, 1280, 1980, 340], fill="#444444", width=5)
    arrow(1980, 340, 1540, 340)
    d.text((1960, 420), "tái huấn luyện", font=f_body, fill="#444444", anchor="ra")

    d.text((W / 2, 1440), "Ghi chú: Sơ đồ phản ánh trung thực mã nguồn hiện tại (Hoàn thiện 4/4 mô hình CLO1 + ViSoBERT ONNX INT8 + API/DB/DVC/CI; phần mở rộng còn lại của Quốc & Trang).",
           font=f_body, fill="#555555", anchor="ma")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    img.save(out_path)
    print(f"Saved diagram -> {out_path}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/so_do_he_thong.png")
