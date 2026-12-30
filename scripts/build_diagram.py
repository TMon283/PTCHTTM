"""Generate system architecture diagram aligned with real repository code (Windows, macOS & Linux safe)."""
import math
import os
import sys

from PIL import Image, ImageDraw, ImageFont


def load_font(size: int, bold: bool = False):
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\segoeuib.ttf" if bold else r"C:\Windows\Fonts\segoeui.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def main(out_path: str):
    W, H = 2000, 1540
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    f_title = load_font(36, bold=True)
    f_head = load_font(24, bold=True)
    f_body = load_font(20, bold=False)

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

    d.text(
        (W / 2, 24),
        "Sơ đồ kiến trúc hệ thống — Nhóm 13 (Hoàn thành Dữ liệu 3 nguồn, CLO1 4/4 mô hình + ONNX & Nền tảng MLOps)",
        font=f_title,
        fill="#1F3864",
        anchor="ma",
    )

    BLUE, GREEN, YEL, ORG, PUR, GRAY = "#dbe9f7", "#dff2df", "#fff4cc", "#fde3cf", "#ece0f5", "#eeeeee"

    # Row 1: Sources
    srcs = [
        ("Tiki [530 mẫu]", ["tiki.vn/api/v2/reviews + open fallback"]),
        ("Shopee [500 mẫu]", ["Đa ngành hàng (điện tử, thời trang, mỹ phẩm)"]),
        ("Google Reviews [500 mẫu]", ["Places API (New) + open VN corpus"]),
        ("UIT-ViSFD [11.102 sạch]", ["11.122 gốc -> lọc trùng & leakage"]),
    ]
    for i, (head, lines) in enumerate(srcs):
        box(45 + i * 485, 95, 445, 110, head, lines, GRAY)
        arrow(267 + i * 485, 205, 1000, 265)

    # Row 2: Crawler & DVC
    box(
        390,
        265,
        1220,
        145,
        "Crawler Pipeline & DVC (crawler/run_all.py + GitHub Actions cron) [Đã hoàn thành]",
        [
            "Kiểm tra robots.txt (docs/crawler_compliance.md), chuẩn hóa 9 trường phi-PII, chống trùng theo review_id",
            "Quản lý dữ liệu & 4 stage bằng DVC (dvc.yaml + params.yaml) + cấu hình DVC remote Google Drive",
        ],
        BLUE,
    )
    arrow(1000, 410, 1000, 460)

    # Row 3: Preprocess + Gold Set
    box(
        90,
        460,
        870,
        180,
        "Tiền xử lý tiếng Việt dùng chung (src/vi_preprocess.py)",
        [
            "Strip HTML/URL/SĐT, Unicode NFC, chuẩn hóa dấu, ánh xạ emoji",
            "Squeeze an toàn (>=3 ký tự), từ điển teencode không nhập nhằng",
            "Tách từ theo ranh giới mệnh đề bằng underthesea (chống skew)",
        ],
        GREEN,
    )
    box(
        1020,
        460,
        890,
        180,
        "Chuẩn bị dữ liệu & Tập vàng Label Studio [Đã hoàn thành]",
        [
            "src/prepare_data.py: khử trùng nội bộ & lọc leakage xuyên tập train/dev/test",
            "Label Studio XML (configs/label_studio_config.xml) + Hướng dẫn gán nhãn",
            "150 mẫu vàng đa nguồn (2 Annotator): Cohen's kappa = 0,8015 + đánh giá OOD",
        ],
        GREEN,
    )
    arrow(960, 550, 1020, 550)
    arrow(1000, 640, 1000, 695)

    # Row 4: Training + MLflow
    box(
        60,
        695,
        1300,
        200,
        "Huấn luyện & Đánh giá CLO1 — 4/4 Mô hình [Đã hoàn thành 100%]",
        [
            "Naive Bayes + TF-IDF   |   XGBoost + CountVectorizer (3 seed, balanced, scale_pos_weight)",
            "XLM-RoBERTa Multi-task   |   ViSoBERT Multi-task (RTX 3060 GPU) -> Xuất ONNX INT8 (133,6 MB, 30,7 ms)",
            "Đánh giá: Accuracy, Precision, Recall, Macro/Micro-F1, Confusion Matrix, CheckList & tập vàng OOD",
            "Khám phá chủ đề không giám sát bằng NMF (fit riêng trên tập train, lọc stopwords)",
        ],
        YEL,
    )
    box(
        1420,
        695,
        520,
        200,
        "MLflow Tracking [Đã tích hợp]",
        ["Lưu params, Precision/Recall/F1,", "latency, dung lượng từng mô hình", "(mlruns/ + MLflow UI)"],
        YEL,
    )
    arrow(1360, 795, 1420, 795)
    arrow(1560, 895, 1300, 955)

    # Row 5: CI/CD + API + DB
    box(
        60,
        955,
        560,
        180,
        "CI/CD (.github/workflows/ci.yml)",
        ["Ruff lint (0 lỗi) + Pytest (19 test)", "Build Docker API & Dashboard", "CD lên Render/Cloud Run (Trang/Minh)"],
        ORG,
    )
    box(
        700,
        955,
        760,
        180,
        "Inference API (api/main.py — FastAPI + Docker)",
        [
            "Nạp model 1 lần (lifespan), Pydantic v2 strict validation",
            "Phục vụ chính: ViSoBERT ONNX INT8 (dự phòng: XGBoost)",
            "GET /health, /stats | POST /predict, /batch-predict, /feedback",
        ],
        ORG,
    )
    box(
        1540,
        955,
        400,
        180,
        "CSDL (src/db.py)",
        ["SQLAlchemy ORM:", "SQLite (local) /", "PostgreSQL (Docker)", "Lưu log & feedback"],
        ORG,
    )
    arrow(620, 1045, 700, 1045)
    arrow(1460, 1045, 1540, 1045)
    arrow(1080, 1135, 1080, 1195)

    # Row 6: Dashboard + Drift
    box(
        340,
        1195,
        780,
        185,
        "Dashboard (dashboard/app.py — Streamlit)",
        [
            "Tổng quan theo nguồn (Tiki/Shopee/Google/UIT-ViSFD)",
            "Theo sản phẩm, biểu đồ khía cạnh, dự đoán trực tiếp + Feedback Loop",
            "Đang mở rộng (Vũ Thu Trang): batch CSV, biểu đồ NMF, tab Drift",
        ],
        PUR,
    )
    box(
        1200,
        1195,
        740,
        185,
        "Giám sát & Kiểm thử tải (Evidently + Locust)",
        [
            "Khung sẵn: src/monitor_drift.py & locustfile.py",
            "Đang hoàn thiện (Vũ Thu Trang): báo cáo Drift HTML, Locust & Deploy public",
        ],
        PUR,
    )
    arrow(1740, 1135, 1600, 1195)
    d.line([1940, 1285, 1980, 1285, 1980, 340], fill="#444444", width=5)
    arrow(1980, 340, 1610, 340)
    d.text((1965, 420), "tái huấn luyện", font=f_body, fill="#444444", anchor="ra")

    d.text(
        (W / 2, 1438),
        "Ghi chú: Đã hoàn thành 100% khối Dữ liệu & Crawler (Trần Anh Quốc), 100% khối Mô hình CLO1 (Trần Ngọc Linh)",
        font=f_body,
        fill="#555555",
        anchor="ma",
    )
    d.text(
        (W / 2, 1470),
        "và nền tảng MLOps/API/DB/CI (Hoàng Thái Minh); phần Dashboard nâng cao, Evidently, Locust & Deploy public do Vũ Thu Trang hoàn tất.",
        font=f_body,
        fill="#555555",
        anchor="ma",
    )
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    img.save(out_path)
    print(f"Saved diagram -> {out_path}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/so_do_he_thong.png")
