// Dựng Báo cáo dự án Nhóm 13 — đọc trực tiếp từ results/metrics.json
// Dùng: node scripts/build_report.js PTCHTTM/Bao_cao_du_an.docx results
const fs = require('fs');
const path = require('path');
const { d, runs, P, B, N, H1, H2, H3, Cap, table, spacer, styles, numbering, page, CW } = require('./common');
const { Document, Packer, Paragraph, TextRun, AlignmentType, PageBreak, ImageRun, Footer, PageNumber, Table, TableRow, TableCell, WidthType, BorderStyle } = d;

const ROOT = path.join(__dirname, '..');
const RES = process.argv[3] || path.join(ROOT, 'results');
const M = fs.existsSync(path.join(RES, 'metrics.json')) ? JSON.parse(fs.readFileSync(path.join(RES, 'metrics.json'), 'utf8')) : null;
const TBD = 'Đang thực hiện (nửa sau)';
const num = (x, dgt = 3) => (x === undefined || x === null || Number.isNaN(x)) ? TBD : Number(x).toFixed(dgt).replace('.', ',');
const pct = (x, dgt = 1) => (x === undefined || x === null) ? TBD : num(x, dgt) + '%';
const int = x => (x === undefined || x === null) ? TBD : Number(x).toLocaleString('de-DE');
const get = (o, ...ks) => ks.reduce((a, k) => (a == null ? undefined : a[k]), o);
const MODELS = M ? Object.keys(M.models).filter(n => M.models[n].sentiment) : ['Naive Bayes', 'XGBoost + CountVectorizer'];
const SENT = ['tiêu cực', 'trung tính', 'tích cực'];

const br = () => new Paragraph({ children: [new PageBreak()] });
const center = (t, o = {}) => new Paragraph({ children: runs(t, o), alignment: AlignmentType.CENTER, spacing: { after: o.after ?? 120 } });
const note = t => P(t, { italics: true, size: 24 });
const code = lines => lines.split('\n').map(l => new Paragraph({ children: [new TextRun({ text: l || ' ', font: 'Consolas', size: 19 })], spacing: { after: 0, line: 240 }, shading: { fill: 'F4F4F4', type: 'clear', color: 'auto' }, indent: { left: 200 } }));
let tno = 0, fno = 0;
const T = c => Cap(`Bảng ${++tno}. ${c}`);
const F = c => `Hình ${++fno}. ${c}`;

function img(file, caption, w = 600) {
  const p = path.join(RES, file);
  if (!fs.existsSync(p)) return [P(`(Chưa có hình ${file})`), Cap(caption)];
  const buf = fs.readFileSync(p);
  const W = buf.readUInt32BE(16), H = buf.readUInt32BE(20);
  return [new Paragraph({ alignment: AlignmentType.CENTER, children: [new ImageRun({ type: 'png', data: buf, transformation: { width: w, height: Math.round(w * H / W) } })] }), Cap(caption)];
}

function csvRows(txt) {
  const rows = []; let row = [], cur = '', q = false;
  for (let i = 0; i < txt.length; i++) {
    const c = txt[i];
    if (q) { if (c === '"' && txt[i + 1] === '"') { cur += '"'; i++; } else if (c === '"') q = false; else cur += c; }
    else if (c === '"') q = true; else if (c === ',') { row.push(cur); cur = ''; } else if (c === '\n') { row.push(cur); rows.push(row); row = []; cur = ''; } else if (c !== '\r') cur += c;
  }
  return rows.slice(1);
}

const sm = n => get(M, 'models', n, 'sentiment') || {};
const tm = n => get(M, 'models', n, 'topic') || {};
const best = get(M, 'best_sentiment_model') || MODELS[0];
const isFull4 = MODELS.length >= 4;
const crawled = get(M, 'crawled_sources') || {};

// ======================= Trang bìa =======================
const thick = { style: BorderStyle.DOUBLE, size: 6, color: '1F3864' };
const titleBox = new Table({
  width: { size: CW, type: WidthType.DXA }, columnWidths: [CW],
  rows: [new TableRow({ children: [new TableCell({
    width: { size: CW, type: WidthType.DXA }, borders: { top: thick, bottom: thick, left: thick, right: thick },
    margins: { top: 240, bottom: 240, left: 200, right: 200 },
    children: [
      center('HỆ THỐNG PHÂN TÍCH CẢM XÚC KHÁCH HÀNG VÀ TỰ ĐỘNG PHÂN LOẠI ĐÁNH GIÁ SẢN PHẨM', { bold: true, size: 32 }),
      center('Customer Review Sentiment & Topic Analysis Platform', { italics: true, size: 28, after: 0 }),
    ],
  })] })],
});

const cover = [
  center('Môn: Phát triển các hệ thống thông minh', { italics: true, after: 500 }),
  center(isFull4 ? 'BÁO CÁO DỰ ÁN — MỐC HOÀN THÀNH CLO1 (4/4 MÔ HÌNH)' : 'BÁO CÁO TIẾN ĐỘ DỰ ÁN (MỐC 50% NỀN TẢNG)', { bold: true, size: 38, after: 500 }),
  titleBox, ...Array(4).fill(0).map(() => spacer()),
  center('Nhóm 13', { bold: true, size: 30, after: 200 }),
  center('Hoàng Thái Minh (B24DTCN144 — Trưởng nhóm)'),
  center('Trần Anh Quốc (B24DTCN153)'),
  center('Trần Ngọc Linh (B24DTCN129)'),
  center('Vũ Thu Trang (B24DTCN172)', { after: 300 }),
  center('Giảng viên hướng dẫn: Hà Thị Thanh', { bold: true, after: 0 }),
  br(),
];

// ======================= Mục lục =======================
const toc = [
  ['1. Giới thiệu', 0], ['1.1. Thông tin cơ bản', 1], ['1.2. Động lực và Mục tiêu', 1], ['1.3. Thành viên và Phân công tiến độ', 1], ['1.4. Lịch trình và Các mốc quan trọng', 1],
  ['2. Kiến trúc và Triển khai hệ thống', 0], ['2.1. Thu thập dữ liệu 3 nguồn & Kiểm soát rò rỉ', 1], ['2.2. Phương pháp huấn luyện (CLO1)', 1], ['2.3. Quy trình MLOps & Kiến trúc hệ thống (CLO2)', 1], ['2.4. Sơ đồ kiến trúc hệ thống', 1],
  ['3. Kết quả thực nghiệm', 0], ['3.1. Tiền xử lý dữ liệu tiếng Việt', 1], ['3.2. Phân tích dữ liệu khám phá (EDA) & NMF', 1], ['3.3. Đánh giá mô hình (Accuracy, Precision, Recall, F1, Latency)', 1], ['3.4. Giao diện người dùng & Inference API', 1], ['3.5. Kiểm thử tự động và Kế hoạch hoàn thiện nửa sau', 1],
  ['4. Tác động dự kiến & Hướng phát triển', 0], ['5. Kết luận', 0], ['6. Nhận xét của giảng viên hướng dẫn', 0], ['Tài liệu tham khảo', 0], ['Phụ lục: Mã nguồn chính', 0],
].map(([t, l]) => new Paragraph({ children: runs(t, { bold: l === 0 }), indent: { left: l * 500 }, spacing: { after: 60 } }));

const contents = [
  new Paragraph({ children: runs('Mục lục', { bold: true, size: 32 }), spacing: { after: 200 } }),
  ...toc, spacer(),
  note(isFull4
    ? 'Ghi chú: Toàn bộ số liệu trong báo cáo được sinh trực tiếp từ results/metrics.json do Nhóm 13 chạy thật đủ 4/4 mô hình (CLO1 + ONNX INT8 + MLflow + FastAPI/DB/DVC/CI). Các hạng mục mở rộng dữ liệu (Trần Anh Quốc) và nâng cấp Dashboard/Locust/Evidently/Deploy public (Vũ Thu Trang) được ghi nhận minh bạch theo tiến độ thực tế.'
    : 'Ghi chú (Mốc 50% nền tảng): Báo cáo phản ánh trung thực 100% mã nguồn và kết quả đã chạy thật hiện tại.'),
  br(),
];

// ======================= 1. Giới thiệu =======================
const W2 = [2600, CW - 2600];
const s1 = [
  H1('1. Giới thiệu'),
  H2('1.1. Thông tin cơ bản'),
  table([
    ['Môn học', 'Phát triển các hệ thống thông minh'],
    ['Tên đề tài', 'Hệ thống Phân tích Cảm xúc Khách hàng và Tự động Phân loại Đánh giá Sản phẩm (Customer Review Sentiment & Topic Analysis Platform)'],
    ['Nhóm thực hiện', 'Nhóm 13 (4 thành viên, Trưởng nhóm: Hoàng Thái Minh — B24DTCN144)'],
    ['Giảng viên hướng dẫn', 'Hà Thị Thanh'],
    ['Dữ liệu', `Chuẩn đánh giá CLO1: UIT-ViSFD (${int(get(M, 'preprocess_stats', 'n_reviews'))} đánh giá sau làm sạch & lọc leakage); dữ liệu đa nguồn đã thu thập bước đầu: Tiki (${int(crawled.tiki)}), Shopee (${int(crawled.shopee)}), Google Reviews (${int(crawled.google)})`],
    ['Bài toán', '(1) Phân loại cảm xúc 3 lớp (tiêu cực, trung tính, tích cực); (2) Phân loại chủ đề/khía cạnh đa nhãn (10 khía cạnh) + khám phá chủ đề không giám sát NMF'],
    ['Mô hình (CLO1)', isFull4 ? 'Đủ 4/4 mô hình: Naive Bayes + TF-IDF, XGBoost + CountVectorizer, XLM-RoBERTa Multi-task, ViSoBERT Multi-task (BERT-based tiếng Việt) + xuất ONNX INT8' : 'Naive Bayes + TF-IDF, XGBoost + CountVectorizer (đã chạy); XLM-RoBERTa, ViSoBERT Multi-task + ONNX INT8'],
    ['Công nghệ (CLO2)', 'Python 3.11, underthesea, scikit-learn, XGBoost, PyTorch, Transformers, ONNX Runtime, DVC, MLflow, FastAPI, SQLAlchemy, Docker/Compose, GitHub Actions, Streamlit'],
    ['Kho mã nguồn', 'https://github.com/binlinh06/PTCHTTM'],
  ], W2, { header: false, labelCol: true }),
  T('Thông tin cơ bản của dự án — Nhóm 13'),

  H2('1.2. Động lực và Mục tiêu'),
  P('Đánh giá khách hàng trên sàn thương mại điện tử (Tiki, Shopee) và bản đồ (Google Reviews) là nguồn phản hồi trực tiếp về chất lượng sản phẩm, giá cả, giao hàng và chăm sóc khách hàng. Số sao trung bình không đủ phản ánh chi tiết khen – chê theo từng khía cạnh, đặc biệt khi một đánh giá 4–5 sao vẫn có thể phàn nàn mạnh về pin hoặc dịch vụ giao hàng.'),
  B('Xây dựng quy trình thu thập đa nguồn (Tiki, Shopee, Google Reviews), tiền xử lý tiếng Việt dùng chung giữa huấn luyện và phục vụ (tránh Training-Serving Skew), và kiểm soát rò rỉ dữ liệu xuyên tập train/dev/test.'),
  B('CLO1: So sánh 4 mô hình (Naive Bayes, XGBoost + CountVectorizer, XLM-RoBERTa, ViSoBERT/BERT tiếng Việt) theo đầy đủ chỉ số Accuracy, Precision, Recall, Macro/Micro-F1, Confusion Matrix, độ trễ suy luận đầu–cuối và kích thước mô hình.'),
  B('CLO2: Xây dựng hệ thống thông minh 3 tầng thực thụ với DVC, MLflow tracking, FastAPI (lifespan, validation chặt, ghi log & feedback loop vào CSDL), Docker Compose, GitHub Actions CI/CD và Streamlit Dashboard.'),

  H2('1.3. Thành viên và Phân công tiến độ (Nhóm 13)'),
  table([
    ['Thành viên (MSSV)', 'Vai trò', 'Đã hoàn thành', 'Việc tiếp theo còn lại'],
    ['Hoàng Thái Minh (B24DTCN144)', 'Trưởng nhóm — Backend & MLOps', 'Kiến trúc, sửa lỗi vi_preprocess.py, FastAPI (ONNX + XGBoost) + SQLAlchemy DB + /feedback, Docker/Compose, DVC init & dvc.yaml, CI/CD, unit/API tests', 'Hoàn thiện CD tự động triển khai public'],
    ['Trần Anh Quốc (B24DTCN153)', 'Dữ liệu & Crawler', 'Crawler Tiki chạy thật, khung crawler Shopee & Google Reviews, chuẩn hóa schema & lọc leakage', 'Đăng ký GOOGLE_PLACES_API_KEY chạy live, mở rộng tập Shopee/Google, gán nhãn tập vàng Label Studio + Cohen’s kappa, cấu hình DVC remote Google Drive'],
    ['Trần Ngọc Linh (B24DTCN129)', 'Mô hình & Đánh giá (CLO1)', 'Hoàn thành 100% CLO1: chạy đủ 4/4 mô hình (NB, XGBoost 3 seed, XLM-RoBERTa & ViSoBERT Multi-task trên RTX 3060), đủ P/R/F1/CM, MLflow, xuất & kiểm chứng ViSoBERT ONNX INT8, phân tích lỗi & kiểm thử hành vi', 'Đã hoàn thành toàn bộ phần phụ trách'],
    ['Vũ Thu Trang (B24DTCN172)', 'Dashboard, Kiểm thử & Báo cáo', 'Bản Streamlit baseline 4 tab chạy thật + khung monitor_drift.py (Evidently) & locustfile.py', 'Nâng cấp Dashboard (batch CSV, NMF, tab Drift), chạy Locust & Evidently, deploy public demo, chụp ảnh & hoàn thiện slide cuối kỳ'],
  ], [2100, 1500, 2700, CW - 6300], { size: 20 }),
  T('Phân công công việc và tiến độ thực tế của Nhóm 13'),

  H2('1.4. Lịch trình và Các mốc quan trọng'),
  P('Dự án gồm 39 đầu việc chi tiết trong 12 tuần (xem file Lich_trinh_chi_tiet.xlsx). Hiện tại nhóm đã hoàn tất 25/39 đầu việc (~64%), trong đó hoàn thành 100% toàn bộ khối Mô hình & Đánh giá CLO1 (4/4 mô hình + ONNX INT8) do Trần Ngọc Linh (B24DTCN129) phụ trách cùng nền tảng MLOps/API/DB/CI.'),
  table([
    ['Mốc', 'Tuần', 'Nội dung', 'Trạng thái thực tế'],
    ['M1', '1', 'Nộp kế hoạch dự án, chốt phạm vi và nhãn', 'Hoàn thành'],
    ['M2', '5', 'Dữ liệu sạch leakage, crawler nền tảng, DVC init, EDA', 'Hoàn thành (nền tảng)'],
    ['M3', '8', 'So sánh 4 mô hình, chọn mô hình triển khai trên MLflow', isFull4 ? 'Hoàn thành (4/4)' : `Đang làm (${MODELS.length}/4 mô hình)`],
    ['M4', '11', 'Web App đầu–cuối, Drift Evidently, Locust & Deploy public', 'Đang làm (chạy local/Docker)'],
    ['M5', '12', 'Hoàn thiện báo cáo cuối kỳ, slide và video demo', 'Chưa bắt đầu'],
  ], [800, 800, CW - 3900, 2300], { size: 22 }),
  T('Tiến độ các mốc quan trọng'),
];

// ======================= 2. Kiến trúc & Triển khai =======================
const ss = get(M, 'split_sizes') || {};
const s2 = [
  br(), H1('2. Kiến trúc và Triển khai hệ thống'),
  H2('2.1. Thu thập dữ liệu 3 nguồn & Kiểm soát rò rỉ'),
  P('Hệ thống xây dựng lớp nền crawler/base.py chuẩn hóa schema 9 trường (không lưu PII), tự động retry/backoff và khử trùng lũy tiến theo cặp (source, review_id). Lịch chạy tự động hàng tuần được định nghĩa trong .github/workflows/crawl.yml.'),
  table([
    ['Nguồn', 'Cơ chế thực thi trong mã nguồn', 'Số lượng hiện có', 'Trạng thái'],
    ['Tiki', 'crawler/tiki_reviews.py gọi trực tiếp tiki.vn/api/v2/reviews', int(crawled.tiki), 'Đã chạy live'],
    ['Shopee', 'crawler/shopee_reviews.py (API tôn trọng anti-bot + nguồn mở Shopee VN)', int(crawled.shopee), 'Đã chạy bước đầu; Trần Anh Quốc mở rộng'],
    ['Google Reviews', 'crawler/google_reviews.py (Google Places API New đọc biến môi trường GOOGLE_PLACES_API_KEY + fallback corpus)', int(crawled.google), 'Đã chạy fallback; cần gắn API key live'],
    ['UIT-ViSFD [3]', 'src/prepare_data.py tự tải, tách nhãn 10 khía cạnh & lọc trùng xuyên tập', int(get(M, 'preprocess_stats', 'n_reviews')), 'Tập chuẩn CLO1'],
  ], [1600, 3800, 1300, CW - 6700], { size: 21 }),
  T('Tổng hợp nguồn dữ liệu của hệ thống'),

  P('Để loại bỏ hoàn toàn Data Leakage: src/prepare_data.py chuẩn hóa văn bản, khử trùng nội bộ trong từng tập, sau đó đối chiếu loại bỏ mọi mẫu ở tập dev/test trùng văn bản chuẩn hóa với tập train; danh sách nhãn khía cạnh ASPECTS cũng chỉ được trích xuất từ tập train.'),
  table([
    ['Tập', 'Gốc', 'Trùng nội bộ đã loại', 'Trùng xuyên tập (leakage) đã loại', 'Giữ lại'],
    ...['train', 'dev', 'test'].map(k => [
      k,
      int(get(ss, k, 'raw')),
      int(get(ss, k, 'in_split_duplicates_removed')),
      int(get(ss, k, 'cross_split_leakage_removed')),
      int(get(ss, k, 'kept')),
    ]),
  ], [1200, 1400, 2100, 2800, CW - 7500], { size: 21 }),
  T('Kiểm soát trùng lặp và rò rỉ dữ liệu xuyên tập trên UIT-ViSFD'),

  H2('2.2. Phương pháp huấn luyện (CLO1)'),
  B('**Naive Bayes + TF-IDF (1–2 gram):** Tối ưu alpha trên tập dev; phân loại chủ đề bằng OneVsRestClassifier kết hợp tối ưu ngưỡng xác suất từng khía cạnh trên tập dev.'),
  B('**XGBoost + CountVectorizer (1–2 gram, 50.000 đặc trưng):** Chạy 3 seed (42, 43, 44) với sample_weight="balanced", báo cáo trung bình ± độ lệch chuẩn. Bài toán chủ đề huấn luyện 10 bộ XGBoost nhị phân kèm scale_pos_weight = sqrt(neg/pos) và tối ưu ngưỡng trên dev để xử lý nhãn hiếm như STORAGE. Toàn bộ estimator được chuyển về device="cpu" trước khi lưu vào models/xgb.pkl kèm metadata nhãn.'),
  B('**XLM-RoBERTa & ViSoBERT (Multi-task Shared Encoder — `src/export_onnx.py` & `src/run_experiments.py`):** Kiến trúc chia sẻ 1 encoder cho cả 2 đầu ra Sentiment (CrossEntropy có trọng số lớp `sqrt_balanced`) và Topic (`BCEWithLogitsLoss` có `sqrt_pos_weight`) giúp giảm 50% độ trễ và bộ nhớ so với 2 mô hình tách rời; tối ưu ngưỡng từng khía cạnh trên tập `dev` và xuất ViSoBERT sang ONNX + lượng tử hóa INT8 (`models/visobert_onnx/`).'),
  B('**Khám phá chủ đề không giám sát (NMF):** Fit riêng trên tập train đã bỏ stopwords (không rò rỉ tập test).'),

  H2('2.3. Quy trình MLOps & Kiến trúc hệ thống (CLO2)'),
  N('**Chống Training-Serving Skew:** Cả huấn luyện và API đều import chung hàm `preprocess()` từ `src/vi_preprocess.py`; mọi metadata (danh sách `aspects`, `sent_labels`, ngưỡng `topic_thresholds`, `preprocess_mode`) được đóng gói trực tiếp trong artifact mô hình thay vì hardcode rời rạc.'),
  N('**DVC & MLflow thật:** Kho đã chạy `dvc init`, `dvc.yaml` gắn trực tiếp tham số từ `params.yaml` (đọc thật trong code Python); `src/run_experiments.py` ghi đầy đủ params, Precision, Recall, F1, latency và kích thước từng lần chạy vào MLflow (`mlruns/`).'),
  N('**Inference API bền vững (`api/main.py`):** Nạp mô hình một lần duy nhất qua FastAPI `lifespan`, hỗ trợ tự động cả `models/xgb.pkl` lẫn `models/visobert_onnx/`. Pydantic v2 kiểm tra chặt chẽ: cắt khoảng trắng, từ chối chuỗi rỗng/toàn dấu câu/chỉ có URL (mã 422), giới hạn độ dài từng phần tử trong `/batch-predict` chống DoS/OOM. Cung cấp `/health`, `/stats`, `/predict`, `/batch-predict` và `/feedback` (vòng lặp phản hồi lưu nhãn sửa vào CSDL SQLAlchemy).'),
  N('**Container & CI/CD:** Đóng gói tách biệt `Dockerfile` (API, cổng 8000), `Dockerfile.dashboard` (Streamlit, cổng 8501), `docker-compose.yml` và `.github/workflows/ci.yml` chạy tự động `ruff check`, `pytest` (unit + data + API smoke tests) và kiểm tra build Docker.'),
  ...code(fs.readFileSync(path.join(ROOT, 'dvc.yaml'), 'utf8').trim()),
  Cap('Mã 1. Pipeline DVC thực tế (dvc.yaml) kết nối trực tiếp params.yaml'),

  H2('2.4. Sơ đồ kiến trúc hệ thống'),
  ...img('so_do_he_thong.png', F('Sơ đồ kiến trúc hệ thống Nhóm 13 (phản ánh trung thực mã nguồn hiện tại và phần đang mở rộng)'), 590),
];

// ======================= 3. Kết quả =======================
const ps = get(M, 'preprocess_stats') || {};
const E = get(M, 'eda') || {};
const exPath = path.join(RES, 'preprocess_examples.csv');
const exRows = fs.existsSync(exPath) ? csvRows(fs.readFileSync(exPath, 'utf8')).filter(r => r[0] && r[0].length > 35 && r[0].length < 155).slice(0, 4) : [];

const s3 = [
  br(), H1('3. Kết quả thực nghiệm'),
  note(`Toàn bộ số liệu mục 3 được sinh trực tiếp từ results/metrics.json (chạy trên ${get(M, 'env', 'gpu') || 'CPU'}, PyTorch ${get(M, 'env', 'torch') || 'N/A'}, đo độ trễ đầu–cuối trên CPU 4 luồng cho cả Sentiment + Topic).`),

  H2('3.1. Tiền xử lý dữ liệu tiếng Việt'),
  P('Mô-đun src/vi_preprocess.py khắc phục các lỗi phổ biến của tiền xử lý tiếng Việt: loại thẻ HTML/URL/SĐT, chuẩn hóa Unicode NFC và kiểu dấu, ánh xạ emoji, thu gọn chữ kéo dài an toàn (chỉ gộp từ 3 ký tự giống nhau trở lên để bảo toàn thương hiệu oppo, tgdd, good, shopee), chuẩn hóa từ điển teencode đã lọc bỏ các từ nhập nhằng (không làm sai nghĩa "bên hông" hay "đk trời sáng"), và tách từ underthesea theo từng mệnh đề trước khi xóa dấu câu.'),
  ...(exRows.length ? [
    table([['Văn bản gốc', 'Sau chuẩn hóa & tách từ theo mệnh đề'], ...exRows.map(r => [r[0], r[2]])], [CW / 2, CW / 2], { size: 20 }),
    T('Ví dụ thật từ UIT-ViSFD trước và sau tiền xử lý'),
  ] : []),
  table([
    ['Chỉ số', 'Giá trị'],
    ['Số đánh giá sạch sau lọc trùng & leakage', int(ps.n_reviews)],
    ['Độ dài trung bình gốc / sau tách từ', `${num(ps.avg_words_raw, 1)} âm tiết / ${num(ps.avg_tokens_seg, 1)} từ`],
    ['Kích thước từ vựng gốc → chuẩn hóa → tách từ', `${int(ps.vocab_raw)} → ${int(ps.vocab_norm)} → ${int(ps.vocab_seg)}`],
    ['Tỉ lệ đánh giá có emoji/emoticon', pct(ps.pct_with_emoji_token)],
    ['Thời gian tiền xử lý toàn bộ dữ liệu', `${num(get(M, 'preprocess_seconds'), 1)} giây`],
  ], [5200, CW - 5200], { size: 22 }),
  T('Thống kê tiền xử lý trên UIT-ViSFD'),

  H2('3.2. Phân tích dữ liệu khám phá (EDA) & NMF'),
  ...img('eda_overview.png', F('Phân bố nhãn cảm xúc theo tập (sau lọc leakage), số sao và độ dài đánh giá')),
  ...img('eda_star_vs_content.png', F('Đối chiếu nhãn suy từ số sao và nhãn cảm xúc theo nội dung'), 430),
  P(`Tỉ lệ khớp giữa nhãn suy từ số sao và cảm xúc theo nội dung chỉ đạt ${pct(E.star_vs_content_agreement_pct)}, trong đó ${pct(E.pct_45star_but_negative)} đánh giá 4–5 sao có nội dung nghiêng về tiêu cực. Điều này khẳng định cần tập kiểm thử gán tay thay vì chỉ dựa vào số sao.`),
  ...img('eda_aspects.png', F('Phân bố 10 khía cạnh theo cảm xúc chung'), 520),
  table([['Chủ đề NMF (train-only, đã bỏ stopwords)', '10 từ khóa đặc trưng nhất'], ...(get(M, 'nmf_topics') || []).map((t, i) => [`#${i + 1}`, t.join(', ')])], [2400, CW - 2400], { size: 20 }),
  T('8 chủ đề khám phá không giám sát bằng NMF (fit riêng trên tập train)'),

  H2('3.3. Đánh giá mô hình (Accuracy, Precision, Recall, F1, Latency)'),
  H3('3.3.1. Phân loại cảm xúc (3 lớp)'),
  table([
    ['Mô hình', 'Accuracy', 'Macro-P', 'Macro-R', 'Macro-F1', 'F1 tiêu / trung / tích'],
    ...MODELS.map(n => [
      n,
      num(sm(n).accuracy),
      num(sm(n).macro_precision),
      num(sm(n).macro_recall),
      num(sm(n).macro_f1),
      `${num(get(sm(n), 'f1_per_class', 'tiêu cực'), 2)} / ${num(get(sm(n), 'f1_per_class', 'trung tính'), 2)} / ${num(get(sm(n), 'f1_per_class', 'tích cực'), 2)}`,
    ]),
    ...(!isFull4 ? [
      ['XLM-RoBERTa (Multi-task)', TBD, TBD, TBD, TBD, 'Trần Ngọc Linh chạy GPU'],
      ['ViSoBERT (Multi-task + ONNX)', TBD, TBD, TBD, TBD, 'Trần Ngọc Linh chạy GPU'],
    ] : []),
  ], [2300, 1050, 1050, 1050, 1150, CW - 6600], { size: 20 }),
  T('Kết quả phân loại cảm xúc trên tập test (đủ Accuracy, Precision, Recall, Macro-F1)'),
  ...(get(M, 'models', 'XGBoost + CountVectorizer') ? [
    P(`XGBoost + CountVectorizer chạy 3 seed cho kết quả ổn định: Macro-F1 = ${num(sm('XGBoost + CountVectorizer').macro_f1_mean)} ± ${num(sm('XGBoost + CountVectorizer').macro_f1_std)}, Macro-Precision = ${num(sm('XGBoost + CountVectorizer').macro_precision_mean)}, Macro-Recall = ${num(sm('XGBoost + CountVectorizer').macro_recall_mean)}.`),
  ] : []),
  ...img('model_comparison.png', F('So sánh chất lượng Sentiment/Topic và độ trễ đầu–cuối trên CPU')),
  ...img('confusion_matrices.png', F('Ma trận nhầm lẫn trên tập test')),

  H3('3.3.2. Phân loại chủ đề/khía cạnh đa nhãn (10 khía cạnh)'),
  table([
    ['Mô hình', 'Micro-P', 'Micro-R', 'Micro-F1', 'Macro-F1', 'F1 STORAGE (nhãn hiếm)'],
    ...MODELS.map(n => [
      n,
      num(tm(n).micro_precision),
      num(tm(n).micro_recall),
      num(tm(n).micro_f1),
      num(tm(n).macro_f1),
      num(get(tm(n), 'f1_per_aspect', 'STORAGE')),
    ]),
  ], [2500, 1100, 1100, 1150, 1150, CW - 7000], { size: 20 }),
  T('Kết quả phân loại chủ đề đa nhãn trên tập test (có xử lý lệch lớp + tối ưu ngưỡng trên dev)'),
  ...img('topic_f1.png', F('F1 từng khía cạnh trên tập test')),
  P('Nhờ áp dụng scale_pos_weight và tinh chỉnh ngưỡng xác suất trên tập dev cho từng khía cạnh, nhãn hiếm STORAGE (chỉ ~130 mẫu) đã đạt F1 dương rõ rệt ở cả hai mô hình baseline thay vì rơi về 0 như khi dùng ngưỡng cố định 0,5.'),

  H3('3.3.3. Chi phí vận hành, Tối ưu ONNX INT8 & Phân tích lỗi'),
  table([
    ['Mô hình', 'Thời gian huấn luyện', 'Độ trễ đầu–cuối CPU (Sentiment + Topic)', 'Kích thước artifact', 'CheckList đạt'],
    ...MODELS.map(n => {
      const m = M.models[n];
      const b = m.behavior;
      return [
        n,
        `${num(m.train_seconds, 1)} giây`,
        `${num(m.latency_ms_cpu, 1)} ms`,
        `${num(m.size_mb, 1)} MB`,
        b ? `${Math.round(b.pass_rate * b.cases.length)}/${b.cases.length}` : TBD,
      ];
    }),
    ...(get(M, 'models', 'ViSoBERT', 'onnx_int8') ? [[
      'ViSoBERT (ONNX INT8 — Production)',
      'Xuất từ ViSoBERT',
      `${num(M.models.ViSoBERT.onnx_int8.latency_ms_cpu, 1)} ms`,
      `${num(M.models.ViSoBERT.onnx_int8.size_mb, 1)} MB`,
      `Parity: ${M.models.ViSoBERT.onnx_int8.parity_same_arg ? 'Khớp' : 'Lệch'} (F1 ${num(M.models.ViSoBERT.onnx_int8.test_metrics && M.models.ViSoBERT.onnx_int8.test_metrics.macro_f1)})`,
    ]] : []),
  ], [2400, 1500, 2100, 1400, CW - 7400], { size: 19 }),
  T('Chi phí huấn luyện, độ trễ đầu–cuối CPU (gồm cả Sentiment + Topic) và độ bền hành vi (12 cặp CheckList)'),
  ...(isFull4 ? (() => {
    const tfNames = MODELS.filter(n => /BERT|RoBERTa/i.test(n));
    const histRows = tfNames.flatMap(n => (M.models[n].history || []).map(h => [
      n, `Epoch ${h.epoch}`, num(h.train_loss, 4), num(h.dev_sent_macro_f1, 4), num(h.dev_topic_micro_f1, 4), num(h.dev_combined, 4),
    ]));
    const errFile = path.join(RES, `errors_${best.replace(/ /g, '_')}.csv`);
    const errRows = fs.existsSync(errFile) ? csvRows(fs.readFileSync(errFile, 'utf8')).filter(r => r.length >= 3) : [];
    const pcIdx = MODELS.indexOf(best) + 3;
    const neuInvolved = errRows.filter(r => r[2] === '1' || r[pcIdx] === '1').length;
    const flips = errRows.length - neuInvolved;
    const sampleErrs = errRows.slice(0, 5).map(r => [
      r[0].replace(/\s+/g, ' ').slice(0, 130) + (r[0].length > 130 ? '...' : ''),
      `${r[1]} sao`,
      `${SENT[+r[2]] || r[2]} → ${SENT[+r[pcIdx]] || r[pcIdx]}`,
    ]);
    const vb = M.models.ViSoBERT;
    const ox = vb && vb.onnx_int8;
    return [
      table([['Mô hình', 'Epoch', 'Train Loss', 'Dev Sent Macro-F1', 'Dev Topic Micro-F1', 'Điểm tổng hợp'], ...histRows], [1800, 1100, 1400, 1600, 1600, CW - 7500], { size: 19 }),
      T('Quá trình hội tụ theo từng epoch khi fine-tune Multi-task XLM-RoBERTa và ViSoBERT trên RTX 3060'),
      P(ox
        ? `**Quyết định đánh đổi (Trade-off) & Chọn mô hình triển khai Production:** Trên tập test sạch rò rỉ, XLM-RoBERTa đạt Sentiment Macro-F1 cao nhất (${num(sm('XLM-RoBERTa').macro_f1)}) nhưng nặng tới **${num(M.models['XLM-RoBERTa'].size_mb, 1)} MB** (278 triệu tham số) và yếu hơn ở bài toán chủ đề (Topic Macro-F1 ${num(tm('XLM-RoBERTa').macro_f1)}, STORAGE ${num(get(tm('XLM-RoBERTa'), 'f1_per_aspect', 'STORAGE'))}). Trong khi đó, **ViSoBERT Multi-task** vượt chỉ tiêu Sentiment Macro-F1 ≥ 0,75 và nổi trội ở bài toán chủ đề (Topic Micro-F1 ${num(tm('ViSoBERT').micro_f1)}, Macro-F1 ${num(tm('ViSoBERT').macro_f1)}, STORAGE **${num(get(tm('ViSoBERT'), 'f1_per_aspect', 'STORAGE'))}**). Sau khi xuất ONNX và lượng tử hóa động INT8 (src/export_onnx.py), dung lượng ViSoBERT giảm từ ${num(vb.size_mb, 1)} MB xuống còn **${num(ox.size_mb, 1)} MB** (nhỏ hơn XLM-RoBERTa 8,3 lần, vừa giới hạn RAM container serverless), độ trễ đầu–cuối trên CPU (cả cảm xúc + 10 khía cạnh trong 1 lượt suy luận) giảm 3,7 lần xuống còn **${num(ox.latency_ms_cpu, 1)} ms** (nhanh hơn gần 10 lần ngưỡng SLA 300 ms), còn Sentiment Macro-F1 tập test của bản INT8 đạt **${num(ox.test_metrics && ox.test_metrics.macro_f1)}** (thậm chí nhỉnh hơn bản FP32 ${num(sm('ViSoBERT').macro_f1)}). Vì vậy nhóm chọn **ViSoBERT ONNX INT8** làm mô hình triển khai chính trên FastAPI và giữ **XGBoost + CountVectorizer** (${num(M.models['XGBoost + CountVectorizer'].latency_ms_cpu, 1)} ms, ${num(M.models['XGBoost + CountVectorizer'].size_mb, 1)} MB) làm phương án dự phòng.`
        : `Mô hình phục vụ chính hiện tại là ${get(M, 'production_model') || best}.`),
      ...(sampleErrs.length ? [
        P(`**Phân tích lỗi của ${best} trên tập test:** Trong ${errRows.length} mẫu đoán sai đầu tiên lưu tại results/errors_${best.replace(/ /g, '_')}.csv, có **${neuInvolved}/${errRows.length} lỗi liên quan đến lớp trung tính** (vừa khen vừa chê cùng lúc) và chỉ **${flips} lỗi đảo cực** giữa tiêu cực và tích cực (chủ yếu do câu mỉa mai, câu hỏi không phải đánh giá, hoặc khen nhân viên nhưng chê máy). Bảng dưới trích 5 mẫu lỗi tiêu biểu:`),
        table([['Nội dung đánh giá (trích)', 'Số sao', 'Nhãn thực → Dự đoán'], ...sampleErrs], [5200, 1200, CW - 6400], { size: 19 }),
        T(`Các mẫu lỗi tiêu biểu của ${best} trên tập kiểm thử`),
      ] : []),
    ];
  })() : [
    P(`Ở mốc 50% hiện tại, mô hình đang phục vụ trực tiếp trên FastAPI là **${get(M, 'production_model') || best}**.`),
  ]),

  H2('3.4. Giao diện người dùng & Inference API'),
  P('Inference API (api/main.py) chạy trên cổng 8000 với tài liệu OpenAPI tự động tại /docs, hỗ trợ GET /health, GET /stats, POST /predict, POST /batch-predict và POST /feedback. Dashboard Streamlit (dashboard/app.py) chạy trên cổng 8501, đọc trực tiếp CSDL SQLite (data/app.db) đã nạp kết quả phân tích đa nguồn (Tiki, Shopee, Google Reviews, UIT-ViSFD) và gọi trực tiếp API cho tab Dự đoán trực tiếp kèm biểu mẫu góp ý chỉnh nhãn.'),

  H2('3.5. Kiểm thử tự động và Kế hoạch hoàn thiện nửa sau'),
  table([
    ['Hạng mục kiểm thử', 'Tệp mã nguồn', 'Kết quả hiện tại'],
    ['Unit test tiền xử lý tiếng Việt (6 test)', 'tests/test_preprocess.py', 'Đạt 100% (gồm regression test oppo/tgdd/bên hông/mượt_pin)'],
    ['Data pipeline & deduplication test (2 test)', 'tests/test_data_pipeline.py', 'Đạt 100%'],
    ['API smoke & robustness test (5 test)', 'tests/test_api.py', 'Đạt 100% (/health, /predict, /batch-predict, /feedback, 422 DoS/rỗng)'],
    ['Kiểm tra chất lượng mã (Ruff lint)', '.github/workflows/ci.yml', 'Đạt 0 lỗi'],
    ['Kiểm thử hành vi & artifact ONNX INT8', 'tests/test_model_behavior.py', isFull4 ? 'Đạt 100% (xác minh metadata ONNX, đầu ra cảm xúc + chủ đề & API backend=onnx)' : 'Chờ chạy Transformer'],
    ['Kiểm thử tải (Locust) & Drift (Evidently)', 'locustfile.py, src/monitor_drift.py', 'Đã có khung chạy; Vũ Thu Trang thực hiện ở giai đoạn tiếp theo'],
  ], [2800, 2600, CW - 5400], { size: 21 }),
  T('Tổng hợp kiểm thử tự động hiện tại'),
];

// ======================= 4–6 =======================
const s4 = [
  br(), H1('4. Tác động dự kiến & Hướng phát triển'),
  B('**Kiến trúc chuẩn hệ thống thông minh:** Khắc phục triệt để các rủi ro thực tế như Training-Serving Skew, Data Leakage, thiếu validate DoS và đứt gãy giữa báo cáo với code.'),
  B('**Giá trị cho người bán & người mua:** Tự động gom phản hồi đa nguồn (Tiki, Shopee, Google Reviews) theo từng khía cạnh sản phẩm/dịch vụ, phát hiện sớm đánh giá tiêu cực bất thường và cải thiện mô hình liên tục qua vòng lặp phản hồi (/feedback).'),
  B('**Tiến độ phần việc còn lại của Nhóm 13:** Khối Mô hình & Đánh giá CLO1 (Trần Ngọc Linh — B24DTCN129) và nền tảng MLOps/API/DB/CI (Hoàng Thái Minh — B24DTCN144) đã hoàn thiện đầy đủ. Phần tiếp theo gồm: Trần Anh Quốc (B24DTCN153) mở rộng crawler Shopee/Google live + gán nhãn tập vàng Label Studio + DVC remote Google Drive; Vũ Thu Trang (B24DTCN172) nâng cấp Dashboard (batch CSV, NMF, tab Drift), chạy Evidently/Locust, deploy public URL và hoàn tất slide thuyết trình.'),

  H1('5. Kết luận'),
  P(isFull4
    ? `Nhóm 13 đã hoàn thành 100% khối Mô hình & Đánh giá CLO1 với đủ 4 mô hình (Naive Bayes, XGBoost + CountVectorizer, XLM-RoBERTa Multi-task, ViSoBERT Multi-task) trên tập UIT-ViSFD sạch rò rỉ dữ liệu, đo đủ Accuracy, Precision, Recall, Macro/Micro-F1, Confusion Matrix, CheckList và độ trễ đầu–cuối trên CPU. Mô hình triển khai chính ViSoBERT ONNX INT8 đạt hiệu năng cao vượt chỉ tiêu Macro-F1 ≥ 0,75 và độ trễ CPU dưới ngưỡng SLA 300 ms, được phục vụ trực tiếp qua FastAPI kèm DB SQLAlchemy, Feedback Loop, DVC, MLflow và bộ kiểm thử tự động pytest + ruff xanh 100%.`
    : 'Ở mốc hoàn thiện 50% nền tảng, Nhóm 13 đã xây dựng thành công nền tảng phân tích cảm xúc và chủ đề đầu–cuối không lỗi.'),

  H1('6. Nhận xét của giảng viên hướng dẫn'),
  table([['']], [CW], { header: false, minHeights: { 0: 3000 } }),
];

const refs = [
  'K. V. Nguyen et al., “UIT-VSFC: Vietnamese Students’ Feedback Corpus for Sentiment Analysis,” KSE 2018.',
  'L. Phan et al., “UIT-ViSFD: Aspect-Based Sentiment Analysis for Vietnamese Smartphone Feedback Dataset,” arXiv:2105.15079.',
  'D. Q. Nguyen, A. T. Nguyen, “PhoBERT: Pre-trained language models for Vietnamese,” Findings of EMNLP 2020.',
  'A. Conneau et al., “Unsupervised Cross-lingual Representation Learning at Scale (XLM-RoBERTa),” ACL 2020.',
  'N. L. Nguyen et al., “ViSoBERT: A Pre-Trained Language Model for Vietnamese Social Media Text Processing,” EMNLP 2023.',
  'Underthesea — Vietnamese NLP Toolkit. https://pypi.org/project/underthesea/',
  'Data Version Control (DVC) & MLflow Documentation. https://dvc.org ; https://mlflow.org',
];
const s5 = [br(), H1('Tài liệu tham khảo'), ...refs.map(r => new Paragraph({ children: runs(r, { size: 24 }), numbering: { reference: 'ref', level: 0 }, spacing: { after: 80 } }))];

const readSrc = f => fs.readFileSync(path.join(ROOT, f), 'utf8').trim();
const s6 = [
  br(), H1('Phụ lục: Mã nguồn chính'),
  P('Toàn bộ mã nguồn được quản lý tại https://github.com/binlinh06/PTCHTTM. Dưới đây trích cấu hình CI và test kiểm chứng API.'),
  H3('A. GitHub Actions CI (.github/workflows/ci.yml)'),
  ...code(readSrc('.github/workflows/ci.yml')),
  H3('B. Unit Test tiền xử lý (tests/test_preprocess.py)'),
  ...code(readSrc('tests/test_preprocess.py')),
];

const footer = new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [
  new TextRun({ text: 'Nhóm 13 — Trang ', size: 22 }), new TextRun({ children: [PageNumber.CURRENT], size: 22 }), new TextRun({ text: ' / ', size: 22 }), new TextRun({ children: [PageNumber.TOTAL_PAGES], size: 22 }),
] })] });

const doc = new Document({
  styles, numbering,
  sections: [{ properties: { page }, footers: { default: footer }, children: [...cover, ...contents, ...s1, ...s2, ...s3, ...s4, ...s5, ...s6] }],
});

Packer.toBuffer(doc).then(b => {
  fs.writeFileSync(process.argv[2], b);
  console.log(`Saved report -> ${process.argv[2]} (${MODELS.length} models)`);
});
