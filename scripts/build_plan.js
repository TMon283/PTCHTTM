const fs = require('fs');
const { d, runs, table, spacer, styles, numbering, page, CW } = require('./common');
const { Document, Packer, Paragraph, AlignmentType } = d;

const L = 2500, R = CW - L;
const T = rows => table(rows, [L, R], { header: false, labelCol: true });

const t1 = T([
  ['Môn học', 'Phát triển các hệ thống thông minh'],
  ['Giảng viên hướng dẫn', 'Hà Thị Thanh'],
  ['Tên nhóm', 'Nhóm 13'],
  ['Trưởng nhóm / Các thành viên nhóm',
    '- Trưởng nhóm: Hoàng Thái Minh (B24DTCN144, lớp D24TXCN07-B)\n' +
    '- Thành viên 2: Trần Anh Quốc (B24DTCN153)\n' +
    '- Thành viên 3: Trần Ngọc Linh (B24DTCN129)\n' +
    '- Thành viên 4: Vũ Thu Trang (B24DTCN172)'],
  ['Tên đề tài', 'Hệ thống Phân tích Cảm xúc Khách hàng và Tự động Phân loại Đánh giá Sản phẩm (Customer Review Sentiment & Topic Analysis Platform)'],
  ['Mục tiêu',
    '- Xây dựng pipeline tự động thu thập đánh giá sản phẩm tiếng Việt từ 3 nguồn Tiki, Shopee và Google Reviews, quản lý phiên bản dữ liệu bằng DVC.\n' +
    '- Phân loại cảm xúc mỗi đánh giá thành 3 lớp (tích cực, trung tính, tiêu cực) và tự động phân loại chủ đề/khía cạnh đa nhãn.\n' +
    '- CLO1: so sánh 4 mô hình Naive Bayes, XGBoost + CountVectorizer, XLM-RoBERTa và BERT tiếng Việt (ViSoBERT/PhoBERT) theo Accuracy, Precision, Recall, Macro-F1, độ trễ suy luận đầu–cuối và kích thước mô hình.\n' +
    '- CLO2: triển khai hệ thống theo quy trình MLOps (DVC, MLflow, CI/CD GitHub Actions), dịch vụ suy luận FastAPI đóng gói Docker/Serverless, cơ sở dữ liệu SQLAlchemy và dashboard Streamlit.\n' +
    '- Chỉ tiêu dự kiến: Macro-F1 cảm xúc ≥ 0,75 trên tập kiểm thử sạch rò rỉ; độ trễ API đầu–cuối (cả cảm xúc + chủ đề) < 300 ms/đánh giá trên CPU.'],
  ['Tóm tắt dự án',
    'Doanh nghiệp bán hàng trên sàn thương mại điện tử và nền tảng bản đồ nhận hàng nghìn đánh giá mỗi tháng nhưng khó đọc thủ công để nắm khách hài lòng hay phàn nàn về khía cạnh nào. Nhóm 13 xây dựng nền tảng tự động thu thập đánh giá theo lịch, làm sạch và chuẩn hóa tiếng Việt (HTML, teencode, emoji, tách từ underthesea), phân loại cảm xúc 3 lớp kết hợp chủ đề đa nhãn, lưu trữ lịch sử dự đoán cùng vòng lặp phản hồi (feedback loop) và trực quan hóa trên dashboard Streamlit.\n' +
    'Về học thuật (CLO1), nhóm so sánh hệ thống giữa 2 mô hình học máy truyền thống và 2 mô hình Transformer trên cùng tập kiểm thử đã kiểm soát rò rỉ dữ liệu. Về kỹ thuật (CLO2), toàn bộ vòng đời dữ liệu, huấn luyện và triển khai được tự động hóa bằng DVC, MLflow, Docker và GitHub Actions.'],
  ['Phương pháp',
    '- Thu thập: crawler chuẩn hóa schema, bỏ PII, chống trùng lặp theo review_id cho Tiki (API v2 công khai), Shopee (API / nguồn dữ liệu mở tuân thủ điều khoản) và Google Reviews (Google Places API New đọc khóa từ biến môi trường); tự động chạy định kỳ bằng GitHub Actions cron.\n' +
    '- Tiền xử lý: mô-đun dùng chung src/vi_preprocess.py (tránh Training-Serving Skew): bỏ HTML/URL/SĐT, chuẩn hóa Unicode NFC và dấu thanh, ánh xạ emoji, thu gọn chữ kéo dài an toàn (>=3 ký tự), chuẩn hóa teencode không nhập nhằng, tách từ theo ranh giới mệnh đề bằng underthesea.\n' +
    '- Dữ liệu & Gán nhãn: sử dụng UIT-ViSFD (11.122 đánh giá gán tay 10 khía cạnh) đã lọc trùng xuyên tập train/dev/test làm chuẩn đối chiếu CLO1; dữ liệu tự cào 3 nguồn bổ sung cho phân tích đa nguồn và tập kiểm thử gán tay trên Label Studio.\n' +
    '- Mô hình (CLO1): Naive Bayes + TF-IDF; XGBoost + CountVectorizer (3 seed, balanced + scale_pos_weight); fine-tune Multi-task XLM-RoBERTa và ViSoBERT (chia sẻ encoder cho cả Cảm xúc + Chủ đề, tối ưu ngưỡng từng khía cạnh trên dev, xuất ONNX INT8); khám phá chủ đề không giám sát bằng NMF.\n' +
    '- MLOps & Hệ thống (CLO2): DVC pipeline gắn params.yaml, MLflow tracking, FastAPI (lifespan, Pydantic v2 strict validation, /health, /predict, /batch-predict, /feedback, /stats), SQLite/PostgreSQL, Docker Compose, GitHub Actions CI/CD, Evidently drift monitoring và Locust load testing.'],
]);

const t2 = T([
  ['Dữ liệu',
    '- Bộ chuẩn thực nghiệm (CLO1): UIT-ViSFD (11.122 đánh giá điện thoại tiếng Việt gán tay 10 khía cạnh và cực tính), đã kiểm tra và loại bỏ trùng lặp xuyên giữa train/dev/test.\n' +
    '- Dữ liệu thu thập 3 nguồn: Tiki (API công khai), Shopee (API / tập mở Shopee Việt Nam), Google Reviews (Google Places API / tập mở đánh giá địa điểm), lưu dạng JSONL tại data/raw/ và theo dõi bằng DVC.\n' +
    '- Lược đồ thống nhất: review_id, source, product_id, product_name, category, content, rating, created_at, crawled_at (tuyệt đối không lưu tên/ảnh/SĐT người đánh giá).'],
  ['Đầu ra mong muốn đạt được',
    '- Kho mã nguồn chuẩn hóa tại https://github.com/binlinh06/PTCHTTM có README.md, .env.example, DVC pipeline và GitHub Actions CI/CD xanh.\n' +
    '- Bảng so sánh đầy đủ 4 mô hình (Accuracy, Precision, Recall, F1, Confusion Matrix, Latency đầu–cuối, Kích thước) lưu trên MLflow.\n' +
    '- Web App hoàn chỉnh gồm Inference API (FastAPI + Docker) và Dashboard Streamlit hỗ trợ phân tích trực tiếp, thống kê đa nguồn và ghi nhận phản hồi chỉnh nhãn.\n' +
    '- Báo cáo đánh giá mô hình, kế hoạch dự án, lịch trình chi tiết và slide thuyết trình.'],
  ['Phân công vai trò (Nhóm 13 — 4 thành viên)',
    '- Hoàng Thái Minh (B24DTCN144 — Trưởng nhóm): Kiến trúc hệ thống, Backend FastAPI, CSDL SQLAlchemy, Docker/Compose, DVC pipeline, GitHub Actions CI/CD, tiền xử lý lõi.\n' +
    '- Trần Anh Quốc (B24DTCN153): Dữ liệu & Crawler 3 nguồn (Tiki, Shopee, Google Places API), kiểm tra pháp lý/robots.txt, gán nhãn tập vàng Label Studio & Cohen’s kappa, DVC remote lưu trữ.\n' +
    '- Trần Ngọc Linh (B24DTCN129): Thực nghiệm & đánh giá đủ 4 mô hình (Naive Bayes, XGBoost, fine-tune XLM-RoBERTa & ViSoBERT Multi-task trên GPU), xuất ONNX INT8, phân tích lỗi & kiểm thử hành vi.\n' +
    '- Vũ Thu Trang (B24DTCN172): Dashboard Streamlit nâng cao, kiểm thử tải (Locust), giám sát Data Drift (Evidently), triển khai public demo và tổng hợp báo cáo/slide.'],
]);

const t3 = table([
  ['Tóm tắt lịch trình',
    'Dự án triển khai trong 12 tuần theo 5 giai đoạn (chi tiết 39 đầu việc và trạng thái tiến độ thực tế tại file Lich_trinh_chi_tiet.xlsx):\n' +
    '- Giai đoạn 1 (tuần 1–2): Khởi động, chốt phạm vi, kiến trúc, dựng repo chuẩn, DVC & CI khung. [Hoàn thành]\n' +
    '- Giai đoạn 2 (tuần 3–5): Crawler 3 nguồn, tiền xử lý tiếng Việt, lọc leakage, EDA, gán nhãn tập vàng. [Đang triển khai — ~60%]\n' +
    '- Giai đoạn 3 (tuần 6–8): So sánh đầy đủ 4 mô hình (NB, XGBoost, XLM-RoBERTa, ViSoBERT Multi-task) + MLflow + xuất ONNX INT8 + phân tích lỗi. [Hoàn thành — Trần Ngọc Linh]\n' +
    '- Giai đoạn 4 (tuần 9–11): API FastAPI, DB, Docker Compose, Dashboard baseline [Hoàn thành]; nâng cấp Dashboard, Drift Evidently, Locust & deploy public [Thành viên đang thực hiện].\n' +
    '- Giai đoạn 5 (tuần 12): Hoàn thiện báo cáo cuối kỳ, slide và demo sản phẩm.'],
  ['Nhận xét của giảng viên hướng dẫn', ''],
], [L, R], { header: false, labelCol: true, minHeights: { 1: 2200 } });

const doc = new Document({
  styles, numbering,
  sections: [{ properties: { page }, children: [
    new Paragraph({ children: runs('Môn: Phát triển các hệ thống thông minh', { italics: true }), alignment: AlignmentType.CENTER, spacing: { after: 120 } }),
    new Paragraph({ children: runs('KẾ HOẠCH DỰ ÁN — NHÓM 13', { bold: true, size: 36 }), alignment: AlignmentType.CENTER, spacing: { after: 240 } }),
    t1, spacer(), t2, spacer(), t3,
  ] }],
});

Packer.toBuffer(doc).then(b => fs.writeFileSync(process.argv[2], b));
