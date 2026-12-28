"""Generate Lich_trinh_chi_tiet.xlsx for Nhóm 13 with honest ~50% completed progress."""
import sys

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

# (tuần, giai đoạn, công việc, phụ trách, đầu ra, mốc, trạng thái, ghi chú)
TASKS = [
    (1, "1. Khởi động", "Họp nhóm, chốt phạm vi đề tài, ngành hàng và nhãn chủ đề", "Cả nhóm (Nhóm 13)", "Biên bản phạm vi, danh sách nhãn", "", "Xong", "Đã thống nhất 10 khía cạnh + 3 lớp cảm xúc"),
    (1, "1. Khởi động", "Đọc tài liệu: UIT-VSFC, UIT-ViSFD, PhoBERT, ViSoBERT, XLM-R, ViLexNorm", "Cả nhóm (Nhóm 13)", "Ghi chú tổng quan tài liệu", "", "Xong", ""),
    (1, "1. Khởi động", "Lập kế hoạch dự án và lịch trình chi tiết", "Hoàng Thái Minh", "Ke_hoach_du_an.docx, Lich_trinh_chi_tiet.xlsx", "M1: Nộp kế hoạch", "Xong", ""),
    (2, "1. Khởi động", "Thiết kế kiến trúc hệ thống 3 tầng và sơ đồ luồng dữ liệu", "Hoàng Thái Minh", "Sơ đồ kiến trúc (results/so_do_he_thong.png)", "", "Xong", ""),
    (2, "1. Khởi động", "Chuẩn hóa kho GitHub, cấu trúc thư mục, .env.example, README, DVC init", "Hoàng Thái Minh", "Repo chuẩn + dvc.yaml + params.yaml", "", "Xong", "Đã khởi tạo .dvc và dvc.yaml"),
    (2, "1. Khởi động", "Tải bộ dữ liệu công khai UIT-ViSFD và thiết lập pipeline chuẩn bị dữ liệu", "Hoàng Thái Minh, Trần Anh Quốc", "src/prepare_data.py + data/processed/", "", "Xong", "Đã lọc trùng xuyên tập train/dev/test"),
    (2, "1. Khởi động", "Kiểm tra điều khoản sử dụng, robots.txt Tiki/Shopee; đăng ký Google Places API", "Trần Anh Quốc", "Ghi chú pháp lý, khóa GOOGLE_PLACES_API_KEY", "", "Đang làm", "Đã kiểm tra Tiki; cần bổ sung API key Google"),
    (3, "2. Dữ liệu", "Viết và chạy thật crawler Tiki (retry, giới hạn tốc độ, khử trùng review_id)", "Hoàng Thái Minh, Trần Anh Quốc", "crawler/tiki_reviews.py + data/raw/tiki.jsonl", "", "Xong", "Đã thu thập dữ liệu thật từ Tiki"),
    (3, "2. Dữ liệu", "Hoàn thiện crawler Shopee (mở rộng quy mô dữ liệu Shopee VN)", "Trần Anh Quốc", "crawler/shopee_reviews.py + data/raw/shopee.jsonl", "", "Đang làm", "Đã có khung + fallback corpus; cần mở rộng"),
    (3, "2. Dữ liệu", "Hoàn thiện thu thập Google Reviews qua Places API với API key thật", "Trần Anh Quốc", "crawler/google_reviews.py + data/raw/google.jsonl", "", "Đang làm", "Đã có client Places API New; cần gắn key chạy live"),
    (3, "2. Dữ liệu", "Thiết lập lịch chạy crawler định kỳ bằng GitHub Actions cron", "Hoàng Thái Minh", ".github/workflows/crawl.yml", "", "Xong", "Chạy tự động Chủ nhật hàng tuần"),
    (4, "2. Dữ liệu", "Làm sạch HTML, URL, SĐT, chuẩn hóa Unicode NFC và dấu thanh tiếng Việt", "Hoàng Thái Minh", "src/vi_preprocess.py", "", "Xong", "Dùng chung giữa train và API serving"),
    (4, "2. Dữ liệu", "Chuẩn hóa teencode, emoji, squeeze an toàn (>=3 ký tự), danh sách stopwords", "Hoàng Thái Minh", "Từ điển teencode + hàm preprocess()", "", "Xong", "Đã sửa lỗi phá từ oppo/tgdd/bên hông"),
    (4, "2. Dữ liệu", "Tách từ theo ranh giới mệnh đề bằng underthesea & viết unit tests", "Hoàng Thái Minh", "src/vi_preprocess.py + tests/test_preprocess.py", "", "Xong", "Tránh ghép từ xuyên dấu phẩy/chấm"),
    (4, "2. Dữ liệu", "Viết hướng dẫn gán nhãn cảm xúc/chủ đề và cài đặt Label Studio", "Trần Anh Quốc", "Hướng dẫn gán nhãn + dự án Label Studio", "", "Chưa bắt đầu", "Trần Anh Quốc thực hiện ở nửa sau"),
    (5, "2. Dữ liệu", "Gán nhãn tay tập kiểm thử vàng trên dữ liệu tự cào, đo Cohen's kappa", "Trần Anh Quốc, Vũ Thu Trang", "Tập kiểm thử vàng + báo cáo kappa", "", "Chưa bắt đầu", "Phục vụ kiểm chứng ngoài miền UIT-ViSFD"),
    (5, "2. Dữ liệu", "Cấu hình DVC remote (Google Drive/S3) và đồng bộ dữ liệu nhóm (dvc push)", "Trần Anh Quốc", ".dvc/config remote chia sẻ", "", "Chưa bắt đầu", "Hiện đã có local DVC; cần gắn remote chung"),
    (5, "2. Dữ liệu", "EDA phân bố nhãn, độ dài, đối chiếu số sao vs nội dung, khám phá NMF", "Hoàng Thái Minh, Trần Ngọc Linh", "Biểu đồ EDA + kết quả NMF (train-only)", "M2: Bộ dữ liệu v1 & EDA", "Xong", ""),
    (6, "3. Mô hình", "Tích hợp MLflow tracking vào pipeline huấn luyện & chuẩn hóa chỉ số P/R/F1", "Hoàng Thái Minh", "src/run_experiments.py + mlruns/", "", "Xong", "Đủ Accuracy, Precision, Recall, F1"),
    (6, "3. Mô hình", "Huấn luyện baseline Naive Bayes + TF-IDF (1–2 gram), tinh chỉnh alpha & ngưỡng dev", "Hoàng Thái Minh, Trần Ngọc Linh", "models/nb.pkl + metrics trên MLflow", "", "Xong", "Đã chạy thật trên tập sạch leakage"),
    (6, "3. Mô hình", "Huấn luyện XGBoost + CountVectorizer (3 seed, balanced + scale_pos_weight)", "Hoàng Thái Minh, Trần Ngọc Linh", "models/xgb.pkl (CPU-ready) + metrics", "", "Xong", "Đã khắc phục F1=0 nhãn hiếm STORAGE"),
    (7, "3. Mô hình", "Fine-tune XLM-RoBERTa (Multi-task Sentiment + Topic) trên GPU RTX 3060", "Trần Ngọc Linh", "Kết quả XLM-RoBERTa trên MLflow", "", "Xong", "Đủ P/R/F1, class weight + pos_weight + dev threshold"),
    (7, "3. Mô hình", "Fine-tune ViSoBERT (BERT tiếng Việt Multi-task Sentiment + Topic) trên GPU", "Trần Ngọc Linh", "Kết quả ViSoBERT trên MLflow", "", "Xong", "Đạt hiệu năng cao nhất & vượt SLA < 300ms"),
    (7, "3. Mô hình", "Gắn các stage vào DVC pipeline (dvc.yaml + params.yaml)", "Hoàng Thái Minh", "dvc.yaml + dvc.lock", "", "Xong", "params.yaml đọc trực tiếp bởi code"),
    (8, "3. Mô hình", "Phân loại chủ đề đa nhãn với pos_weight & tối ưu ngưỡng trên tập dev cho 4 mô hình", "Trần Ngọc Linh", "Bảng F1/P/R từng khía cạnh 4/4 mô hình", "", "Xong", "Đã khắc phục triệt để F1=0 nhãn hiếm STORAGE"),
    (8, "3. Mô hình", "Xuất ViSoBERT sang ONNX + lượng tử hóa INT8, kiểm chứng sai lệch & latency CPU", "Trần Ngọc Linh", "models/visobert_onnx/ + benchmark CPU", "", "Xong", "Đã tích hợp phục vụ trực tiếp trên FastAPI"),
    (8, "3. Mô hình", "So sánh đầy đủ 4 mô hình, phân tích lỗi sâu & chốt mô hình Production", "Trần Ngọc Linh", "Bảng so sánh CLO1 + phân tích lỗi + tests", "M3: Chọn mô hình (4/4)", "Xong", "Hoàn thành 100% tiêu chí CLO1"),
    (9, "4. Hệ thống", "Xây API FastAPI (lifespan, validation chặt, /predict, /batch-predict, /feedback)", "Hoàng Thái Minh", "api/main.py + tests/test_api.py", "", "Xong", "Hỗ trợ cả XGBoost và ONNX Runtime"),
    (9, "4. Hệ thống", "Xây tầng CSDL SQLAlchemy (SQLite/PostgreSQL) lưu log dự đoán & feedback", "Hoàng Thái Minh", "src/db.py + data/app.db", "", "Xong", ""),
    (9, "4. Hệ thống", "Docker hóa API & Dashboard, docker-compose, CI GitHub Actions (ruff + pytest)", "Hoàng Thái Minh", "Dockerfile, docker-compose.yml, ci.yml", "", "Xong", "Lint và toàn bộ test đều xanh"),
    (10, "4. Hệ thống", "Xây dựng Dashboard Streamlit cơ bản (4 tab + gọi API + gửi feedback)", "Hoàng Thái Minh, Vũ Thu Trang", "dashboard/app.py", "", "Xong", "Chạy thật với dữ liệu đa nguồn"),
    (10, "4. Hệ thống", "Nâng cấp Dashboard Streamlit (upload batch CSV, biểu đồ NMF, tab Drift)", "Vũ Thu Trang", "Dashboard bản hoàn chỉnh", "", "Chưa bắt đầu", "Vũ Thu Trang phát triển tiếp từ bản nền"),
    (10, "4. Hệ thống", "Chạy giám sát Data Drift bằng Evidently & xuất báo cáo HTML", "Vũ Thu Trang", "results/drift_report.html", "", "Chưa bắt đầu", "Đã có khung sẵn tại src/monitor_drift.py"),
    (11, "4. Hệ thống", "Triển khai public API (Render/Cloud Run) & Dashboard (Streamlit Cloud) + CD", "Vũ Thu Trang, Hoàng Thái Minh", "URL demo công khai + render.yaml", "", "Chưa bắt đầu", "Đã có sẵn render.yaml"),
    (11, "4. Hệ thống", "Chạy kiểm thử tải API bằng Locust (20–50 user, đo p95 & RPS)", "Vũ Thu Trang", "Báo cáo tải Locust", "", "Chưa bắt đầu", "Đã có kịch bản tại locustfile.py"),
    (11, "4. Hệ thống", "Kiểm thử đầu–cuối toàn hệ thống với mô hình Transformer ONNX", "Cả nhóm (Nhóm 13)", "Biên bản kiểm thử tích hợp", "M4: Hệ thống hoàn chỉnh", "Chưa bắt đầu", ""),
    (12, "5. Hoàn thiện", "Cập nhật báo cáo cuối kỳ đầy đủ kết quả 4 mô hình, ảnh Dashboard & Locust", "Vũ Thu Trang, Trần Ngọc Linh", "PTCHTTM/Bao_cao_du_an.docx", "", "Đang làm", "Đã cập nhật bản 50% khớp code thật"),
    (12, "5. Hoàn thiện", "Thiết kế slide thuyết trình và quay video demo hệ thống", "Vũ Thu Trang", "Slide + video demo", "", "Chưa bắt đầu", ""),
    (12, "5. Hoàn thiện", "Tổng kiểm tra kho GitHub, tài liệu và nộp sản phẩm cuối khóa", "Cả nhóm (Nhóm 13)", "Repo hoàn chỉnh", "M5: Nộp sản phẩm", "Chưa bắt đầu", ""),
]

PH = {
    "1. Khởi động": "DBE9F7",
    "2. Dữ liệu": "DFF2DF",
    "3. Mô hình": "FFF4CC",
    "4. Hệ thống": "FDE3CF",
    "5. Hoàn thiện": "ECE0F5",
}
ST_COLOR = {
    "Xong": "C6EFCE",
    "Đang làm": "FFEB9C",
    "Chưa bắt đầu": "F2F2F2",
}

thin = Side(style="thin", color="999999")
BD = Border(left=thin, right=thin, top=thin, bottom=thin)
HF = PatternFill("solid", fgColor="1F3864")
WRAP = Alignment(wrap_text=True, vertical="top")


def main(out_path: str):
    wb = Workbook()
    ws = wb.active
    ws.title = "Lịch trình chi tiết"
    ws["A1"] = "Lịch trình chi tiết theo tuần — Nhóm 13 (Customer Review Sentiment & Topic Analysis Platform)"
    ws["A1"].font = Font(bold=True, size=14)
    done_cnt = sum(1 for t in TASKS if t[6] == "Xong")
    wip_cnt = sum(1 for t in TASKS if t[6] == "Đang làm")
    ws["A2"] = f"GVHD: Hà Thị Thanh | Tiến độ hiện tại: {done_cnt}/{len(TASKS)} xong (~{done_cnt*100//len(TASKS)}%), {wip_cnt} đang làm — các đầu việc còn lại phân bổ cho thành viên hoàn thiện."
    ws["A2"].font = Font(italic=True, color="1F3864")

    head = ["Tuần", "Giai đoạn", "Công việc cụ thể", "Người phụ trách", "Đầu ra / Sản phẩm", "Mốc quan trọng", "Trạng thái", "Ghi chú"]
    for c, h in enumerate(head, 1):
        x = ws.cell(row=4, column=c, value=h)
        x.font = Font(bold=True, color="FFFFFF")
        x.fill = HF
        x.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        x.border = BD

    for r, t in enumerate(TASKS, 5):
        for c, v in enumerate(t, 1):
            x = ws.cell(row=r, column=c, value=v)
            x.alignment, x.border = WRAP, BD
            if c == 2:
                x.fill = PatternFill("solid", fgColor=PH[t[1]])
            if c == 6 and v:
                x.font = Font(bold=True, color="C00000")
            if c == 7:
                x.fill = PatternFill("solid", fgColor=ST_COLOR.get(v, "FFFFFF"))
                x.alignment = Alignment(horizontal="center", vertical="top")

    for c, w in enumerate([7, 15, 58, 24, 34, 24, 15, 32], 1):
        ws.column_dimensions[get_column_letter(c)].width = w
    ws.freeze_panes = "A5"
    ws.auto_filter.ref = f"A4:H{4 + len(TASKS)}"

    # Gantt sheet
    g = wb.create_sheet("Gantt")
    g["A1"] = "Biểu đồ Gantt theo giai đoạn — Nhóm 13 (12 tuần)"
    g["A1"].font = Font(bold=True, size=13)
    g.cell(row=3, column=1, value="Giai đoạn").font = Font(bold=True)
    for w in range(1, 13):
        x = g.cell(row=3, column=w + 1, value=f"T{w}")
        x.font, x.alignment = Font(bold=True), Alignment(horizontal="center")
        g.column_dimensions[get_column_letter(w + 1)].width = 6
    g.column_dimensions["A"].width = 18
    for i, ph in enumerate(PH, 4):
        g.cell(row=i, column=1, value=ph).border = BD
        weeks = {t[0] for t in TASKS if t[1] == ph}
        for w in range(1, 13):
            x = g.cell(row=i, column=w + 1)
            x.border = BD
            if w in weeks:
                gfill = PH[ph].replace("DBE9F7", "8DB4E2").replace("DFF2DF", "93C47D").replace("FFF4CC", "FFD966").replace("FDE3CF", "F4B183").replace("ECE0F5", "B4A7D6")
                x.fill = PatternFill("solid", fgColor=gfill)

    r = 10
    g.cell(row=r, column=1, value="Mốc").font = Font(bold=True)
    for i, t in enumerate([t for t in TASKS if t[5]], r + 1):
        g.cell(row=i, column=1, value=f"Tuần {t[0]}")
        g.cell(row=i, column=2, value=f"{t[5]} ({t[6]})")

    # Notes & Team sheet
    n = wb.create_sheet("Thành viên & Ghi chú")
    rows = [
        ("Vai trò", "Họ tên & MSSV", "Phạm vi phụ trách"),
        ("Trưởng nhóm", "Hoàng Thái Minh (B24DTCN144, D24TXCN07-B)", "Kiến trúc, Backend FastAPI, CSDL, Docker, DVC, CI/CD, tiền xử lý & baseline (~50% nền tảng đã hoàn thành)"),
        ("Thành viên 2", "Trần Anh Quốc (B24DTCN153)", "Dữ liệu & Crawler 3 nguồn (Tiki/Shopee/Google Places), pháp lý, gán nhãn Label Studio, DVC remote"),
        ("Thành viên 3", "Trần Ngọc Linh (B24DTCN129)", "Hoàn thành 100% CLO1: Huấn luyện & so sánh 4/4 mô hình, xuất ViSoBERT ONNX INT8, MLflow, phân tích lỗi & kiểm thử hành vi"),
        ("Thành viên 4", "Vũ Thu Trang (B24DTCN172)", "Dashboard Streamlit nâng cao, giám sát Drift (Evidently), kiểm thử tải (Locust), deploy & báo cáo/slide"),
        ("", "", ""),
        ("Giảng viên HD", "Hà Thị Thanh", "Môn Phát triển các hệ thống thông minh"),
        ("Kho mã nguồn", "https://github.com/binlinh06/PTCHTTM", "Quản lý mã nguồn, DVC và GitHub Actions"),
        ("Trạng thái", "Xong / Đang làm / Chưa bắt đầu", f"Hiện tại: {done_cnt} Xong, {wip_cnt} Đang làm, {len(TASKS) - done_cnt - wip_cnt} Chưa bắt đầu"),
    ]
    for i, rr in enumerate(rows, 1):
        for c, v in enumerate(rr, 1):
            x = n.cell(row=i, column=c, value=v)
            x.alignment = WRAP
            if i == 1:
                x.font, x.fill = Font(bold=True, color="FFFFFF"), HF
    for c, w in enumerate([16, 44, 62], 1):
        n.column_dimensions[get_column_letter(c)].width = w

    wb.save(out_path)
    print(f"Saved schedule ({done_cnt}/{len(TASKS)} done) -> {out_path}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "PTCHTTM/Lich_trinh_chi_tiet.xlsx")
