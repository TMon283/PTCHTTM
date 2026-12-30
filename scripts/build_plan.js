// Dựng Kế hoạch dự án Nhóm 13 — bám sát 100% cấu trúc mẫu PTIT môn Phát triển hệ thống thông minh
// Dùng: node scripts/build_plan.js PTCHTTM/Ke_hoach_du_an.docx
const fs = require('fs');
const { d, runs, table, spacer, styles, numbering, page, CW } = require('./common');
const { Document, Packer, Paragraph, AlignmentType } = d;

const L = 2500, R = CW - L;
const T = rows => table(rows, [L, R], { header: false, labelCol: true });

const t1 = T([
  ['Môn học', 'Phát triển hệ thống thông minh'],
  ['Giảng viên hướng dẫn', 'Hà Thị Thanh'],
  ['Tên nhóm', 'Nhóm 13'],
  ['Trưởng nhóm /\nCác thành viên nhóm',
    '- Trưởng nhóm: Hoàng Thái Minh (B24DTCN144, lớp D24TXCN07-B)\n' +
    '- Thành viên 2: Trần Anh Quốc (B24DTCN153)\n' +
    '- Thành viên 3: Trần Ngọc Linh (B24DTCN129)\n' +
    '- Thành viên 4: Vũ Thu Trang (B24DTCN172)'],
  ['Tên đề tài', 'Đề tài 4: Hệ thống Phân tích Cảm xúc Khách hàng và Tự động Phân loại Đánh giá Sản phẩm (Customer Review Sentiment & Topic Analysis Platform)'],
  ['Mục tiêu',
    '- Xây dựng pipeline thu thập đánh giá sản phẩm/dịch vụ tiếng Việt từ 3 nguồn Tiki, Shopee và Google Reviews tuân thủ robots.txt và bảo vệ PII, quản lý phiên bản dữ liệu và pipeline bằng DVC (kèm cấu hình DVC remote Google Drive).\n' +
    '- Phân loại cảm xúc mỗi đánh giá thành 3 lớp (tiêu cực, trung tính, tích cực) và tự động phân loại chủ đề/khía cạnh đa nhãn (10 khía cạnh) kết hợp khám phá chủ đề không giám sát bằng NMF.\n' +
    '- CLO1: so sánh hệ thống 4 mô hình Naive Bayes + TF-IDF, XGBoost + CountVectorizer, XLM-RoBERTa Multi-task và BERT tiếng Việt (ViSoBERT Multi-task + xuất ONNX INT8) theo đủ chỉ số Accuracy, Precision, Recall, Macro/Micro-F1, Confusion Matrix, độ trễ suy luận đầu–cuối CPU và kích thước mô hình.\n' +
    '- Kiểm chứng khả năng khái quát hóa ngoài miền bằng tập kiểm thử vàng 150 đánh giá đa nguồn (Tiki/Shopee/Google) gán nhãn độc lập trên Label Studio và đo độ đồng thuận Cohen’s kappa.\n' +
    '- CLO2: triển khai theo quy trình MLOps (DVC, MLflow, CI/CD GitHub Actions), Inference Microservice FastAPI đóng gói Docker/Serverless, CSDL SQLAlchemy (SQLite/PostgreSQL), Dashboard trực quan Streamlit, giám sát Data Drift (Evidently) và kiểm thử tải (Locust).\n' +
    '- Chỉ tiêu định lượng: Macro-F1 cảm xúc ≥ 0,75 trên tập chuẩn sạch leakage; Cohen’s kappa tập vàng ≥ 0,75; độ trễ API đầu–cuối (cảm xúc + chủ đề) < 300 ms/đánh giá trên CPU.'],
  ['Tóm tắt dự án',
    'Các doanh nghiệp kinh doanh trên sàn thương mại điện tử (Tiki, Shopee) và nền tảng địa điểm (Google Reviews) tiếp nhận hàng nghìn đánh giá khách hàng mỗi tháng, nhưng điểm sao trung bình không thể phản ánh chi tiết điểm khen – chê theo từng khía cạnh (thực tế khoảng 9,2% đánh giá 4–5 sao trên UIT-ViSFD vẫn chứa phàn nàn về pin, giao hàng hoặc dịch vụ).\n' +
    'Nhóm 13 phát triển nền tảng phân tích cảm xúc và tự động phân loại đánh giá sản phẩm tiếng Việt theo kiến trúc 3 tầng hoàn chỉnh: (1) Tầng dữ liệu & MLOps tự động thu thập đa nguồn định kỳ, tiền xử lý tiếng Việt chuẩn hóa dùng chung giữa huấn luyện và phục vụ, lọc rò rỉ dữ liệu xuyên tập, gán nhãn tập vàng Label Studio và quản lý bằng DVC/MLflow; (2) Tầng mô hình thông minh (CLO1) đánh giá công bằng 4 mô hình và lượng tử hóa ViSoBERT sang ONNX INT8 (133,6 MB, ~30,7 ms CPU); (3) Tầng ứng dụng Web App gồm API FastAPI kèm vòng lặp phản hồi (/feedback) lưu CSDL SQLAlchemy và Dashboard Streamlit phục vụ phân tích trực quan.'],
  ['Phương pháp',
    '- Thu thập dữ liệu & Tuân thủ pháp lý: kiểm tra trực tiếp robots.txt của Tiki, Shopee và Google (docs/crawler_compliance.md); xây dựng lớp nền crawler/base.py chuẩn hóa lược đồ 9 trường phi-PII, khử trùng lũy tiến theo review_id và nội dung. Tiki gọi API v2 công khai (có fallback hợp lệ khi gặp WAF); Shopee hỗ trợ API lịch sự không vượt anti-bot kèm tổng hợp tập mở đa ngành hàng (điện tử, thời trang, mỹ phẩm, gia dụng); Google Reviews gọi Google Places API (New) hỗ trợ cả place_id và searchText đọc GOOGLE_PLACES_API_KEY từ .env/GitHub Secrets (kèm fallback địa điểm/dịch vụ tiếng Việt). Tự động chạy hàng tuần qua GitHub Actions cron.\n' +
    '- Tiền xử lý tiếng Việt: mô-đun dùng chung src/vi_preprocess.py loại Training-Serving Skew — bỏ HTML/URL/SĐT, chuẩn hóa Unicode NFC và kiểu dấu, ánh xạ emoji/emoticon, thu gọn ký tự kéo dài an toàn (>=3 ký tự để bảo toàn oppo/tgdd/good/shopee), từ điển teencode phi nhập nhằng, tách từ underthesea theo từng mệnh đề.\n' +
    '- Kiểm soát rò rỉ & Gán nhãn tập vàng: lọc trùng nội bộ và loại bỏ 100% mẫu trùng lặp xuyên tập train/dev/test trên UIT-ViSFD (src/prepare_data.py). Xây dựng hướng dẫn gán nhãn (docs/annotation_guideline.md), giao diện Label Studio XML (configs/label_studio_config.xml), gán nhãn độc lập 2 annotator trên 150 mẫu đa nguồn, tính Cohen’s kappa bằng sklearn và đánh giá mô hình ngoài miền (src/gold_evaluation.py).\n' +
    '- Huấn luyện mô hình (CLO1): Naive Bayes + TF-IDF (1–2 gram); XGBoost + CountVectorizer (3 seed 42/43/44, balanced + sqrt scale_pos_weight + tối ưu ngưỡng dev); fine-tune Multi-task Shared Encoder XLM-RoBERTa và ViSoBERT trên GPU (chia sẻ 1 encoder cho cả Cảm xúc + 10 khía cạnh), xuất ViSoBERT ONNX INT8; khám phá 8 chủ đề NMF trên tập train.\n' +
    '- MLOps & Triển khai (CLO2): DVC 4 stage (crawl, prepare, train, gold_eval) đọc params.yaml + cấu hình DVC remote Google Drive (scripts/setup_dvc_remote.sh/.ps1); MLflow tracking; FastAPI (lifespan, Pydantic v2 strict validation, /health, /stats, /predict, /batch-predict, /feedback); SQLAlchemy; Docker Compose; GitHub Actions CI (ruff + pytest + Docker build); Evidently drift monitoring & Locust load test.'],
]);

const t2 = T([
  ['Dữ liệu',
    '- Tập chuẩn thực nghiệm (CLO1): UIT-ViSFD (11.122 đánh giá smartphone tiếng Việt gán tay 10 khía cạnh và cực tính) → còn 11.102 đánh giá sạch sau lọc trùng nội bộ và rò rỉ xuyên tập (train: 7.778, dev: 1.108, test: 2.216).\n' +
    '- Dữ liệu thu thập đa nguồn (data/raw/): 1.530 đánh giá tiếng Việt đã chuẩn hóa gồm 530 Tiki (điện tử/laptop), 500 Shopee (đa ngành hàng: điện tử 202, thời trang 113, mỹ phẩm 102, gia dụng/tổng hợp 83) và 500 Google Reviews (nhà hàng, cà phê, dịch vụ địa phương).\n' +
    '- Tập kiểm thử vàng đa nguồn (data/gold/): 150 đánh giá phân tầng (50 Tiki + 50 Shopee + 50 Google) gán nhãn độc lập bởi 2 thành viên trên Label Studio, đạt Cohen’s kappa = 0,8015 (Quadratic Weighted Kappa = 0,9280).\n' +
    '- Lược đồ 9 trường phi-PII: review_id, source, product_id, product_name, category, content, rating, created_at, crawled_at (tuyệt đối không lưu tên/ảnh/email/SĐT người đánh giá).'],
  ['Đầu ra mong muốn đạt được',
    '- Kho mã nguồn chuẩn hóa tại https://github.com/TMon283/PTCHTTM gồm README.md, .env.example, DVC 4-stage pipeline, cấu hình DVC Google Drive, Label Studio kit và GitHub Actions CI/CD xanh (0 lỗi ruff, 19 kiểm thử tự động).\n' +
    '- Bảng so sánh đủ 4/4 mô hình CLO1 trên tập chuẩn UIT-ViSFD (Accuracy, Precision, Recall, F1, Confusion Matrix, Latency CPU, Kích thước) lưu trên MLflow + mô hình triển khai ViSoBERT ONNX INT8 (133,6 MB, 30,7 ms CPU).\n' +
    '- Tập kiểm thử vàng 150 mẫu đa nguồn kèm báo cáo Cohen’s kappa và kết quả đánh giá khả năng khái quát hóa ngoài miền (OOD).\n' +
    '- Web App hoàn chỉnh gồm Inference Microservice FastAPI (Docker/Render) và Dashboard Streamlit hỗ trợ phân tích trực quan, dự đoán trực tiếp, batch CSV, biểu đồ NMF, giám sát Drift Evidently và vòng lặp phản hồi.\n' +
    '- Bộ tài liệu bàn giao đầy đủ: Bản kế hoạch dự án (Ke_hoach_du_an.docx), Lịch trình chi tiết (Lich_trinh_chi_tiet.xlsx), Báo cáo dự án cuối khóa (Bao_cao_du_an.docx) và Slide thuyết trình.'],
  ['Vai trò của từng thành viên trong nhóm',
    '- Hoàng Thái Minh (B24DTCN144 — Trưởng nhóm, Backend & MLOps): Thiết kế kiến trúc hệ thống, chuẩn hóa tiền xử lý lõi (src/vi_preprocess.py), xây dựng Inference API FastAPI (hỗ trợ ONNX + XGBoost, validation chặt, /feedback), tầng CSDL SQLAlchemy, Docker/Compose, DVC pipeline, GitHub Actions CI/CD. [Đã hoàn thành nền tảng cốt lõi; phối hợp CD deploy public]\n' +
    '- Trần Anh Quốc (B24DTCN153 — Dữ liệu & Crawler): Kiểm tra pháp lý & robots.txt (docs/crawler_compliance.md), mở rộng bộ crawler 3 nguồn Tiki/Shopee đa ngành hàng/Google Places API New (1.530 đánh giá chuẩn hóa), xây dựng hướng dẫn gán nhãn & cấu hình Label Studio XML, gán nhãn đối chiếu 2 annotator tập vàng 150 mẫu đo Cohen’s kappa (0,8015) & đánh giá ngoài miền OOD, thiết lập cấu hình & script DVC remote Google Drive (dvc-gdrive). [Đã hoàn thành 100% phần phụ trách]\n' +
    '- Trần Ngọc Linh (B24DTCN129 — Mô hình & Đánh giá CLO1): Huấn luyện và đánh giá công bằng đủ 4/4 mô hình (Naive Bayes, XGBoost 3 seed, fine-tune Multi-task XLM-RoBERTa & ViSoBERT trên GPU RTX 3060), tối ưu lệch lớp & ngưỡng dev, MLflow tracking, xuất & kiểm chứng ViSoBERT ONNX INT8, phân tích lỗi & kiểm thử hành vi CheckList. [Đã hoàn thành 100% phần phụ trách]\n' +
    '- Vũ Thu Trang (B24DTCN172 — Dashboard, Kiểm thử & Hoàn thiện sản phẩm): Đã xây dựng bản Streamlit Dashboard nền 4 tab + khung Evidently drift & Locust; đang tiếp tục nâng cấp Dashboard (upload batch CSV, biểu đồ NMF, tab Drift), chạy thực nghiệm Locust/Evidently, deploy public demo (Render + Streamlit Cloud), chụp ảnh Dashboard và làm slide thuyết trình cuối kỳ.'],
]);

const t3 = table([
  ['Tóm tắt lịch trình',
    'Dự án triển khai trong 12 tuần chia làm 5 giai đoạn (công việc cụ thể cho 39 đầu việc, người phụ trách, mốc bàn giao và trạng thái chi tiết liệt kê thêm tại file excel Lich_trinh_chi_tiet.xlsx — hiện đã hoàn thành 31/39 đầu việc, đạt ~79%):\n' +
    '- Giai đoạn 1 (Tuần 1–2 — Khởi động): Chốt phạm vi, kiến trúc 3 tầng, dựng kho GitHub chuẩn, kiểm tra pháp lý robots.txt, DVC init & khung CI. [Hoàn thành 100%]\n' +
    '- Giai đoạn 2 (Tuần 3–5 — Dữ liệu & Crawler): Thu thập 1.530 đánh giá 3 nguồn (Tiki/Shopee/Google), tiền xử lý tiếng Việt, lọc leakage UIT-ViSFD, EDA + NMF, gán nhãn tập vàng 150 mẫu trên Label Studio (Cohen’s kappa = 0,8015) và cấu hình DVC remote Google Drive. [Hoàn thành 100% — Trần Anh Quốc & Hoàng Thái Minh]\n' +
    '- Giai đoạn 3 (Tuần 6–8 — Mô hình CLO1): Huấn luyện & đánh giá 4/4 mô hình (NB, XGBoost, XLM-RoBERTa, ViSoBERT Multi-task) + MLflow + xuất ViSoBERT ONNX INT8 + phân tích lỗi & kiểm thử CheckList. [Hoàn thành 100% — Trần Ngọc Linh]\n' +
    '- Giai đoạn 4 (Tuần 9–11 — Hệ thống & Triển khai): API FastAPI, CSDL SQLAlchemy, Docker Compose, GitHub Actions CI, Dashboard nền [Hoàn thành]; nâng cấp Dashboard (CSV/NMF/Drift), chạy Locust & Evidently, deploy public demo [Vũ Thu Trang đang hoàn thiện].\n' +
    '- Giai đoạn 5 (Tuần 12 — Hoàn thiện & Bàn giao): Cập nhật bản Báo cáo dự án cuối khóa đầy đủ số liệu CLO1 & Dữ liệu/Tập vàng, bổ sung ảnh Dashboard public/Locust, hoàn thiện slide và demo sản phẩm cuối kỳ.'],
  ['Nhận xét của giáo viên', ''],
], [L, R], { header: false, labelCol: true, minHeights: { 1: 2200 } });

const doc = new Document({
  styles, numbering,
  sections: [{ properties: { page }, children: [
    new Paragraph({ children: runs('Môn học: Phát triển hệ thống thông minh', { italics: true }), alignment: AlignmentType.CENTER, spacing: { after: 100 } }),
    new Paragraph({ children: runs('KẾ HOẠCH DỰ ÁN', { bold: true, size: 38 }), alignment: AlignmentType.CENTER, spacing: { after: 80 } }),
    new Paragraph({ children: runs('Nhóm 13 — Học viện Công nghệ Bưu chính Viễn thông (PTIT)', { italics: true, size: 24 }), alignment: AlignmentType.CENTER, spacing: { after: 240 } }),
    t1, spacer(), t2, spacer(), t3,
  ] }],
});

Packer.toBuffer(doc).then(b => {
  fs.writeFileSync(process.argv[2], b);
  console.log(`Saved project plan -> ${process.argv[2]}`);
});
