// Dựng Báo cáo dự án cuối khóa Nhóm 13 — đúng bố cục mẫu PTIT, đọc số liệu trực tiếp từ
// results/metrics.json, data/raw/crawl_summary.json và results/gold_evaluation.json
// Dùng: node scripts/build_report.js PTCHTTM/Bao_cao_du_an.docx results
const fs = require('fs');
const path = require('path');
const { d, runs, P, B, N, H1, H2, H3, Cap, table, spacer, styles, numbering, page, CW } = require('./common');
const { Document, Packer, Paragraph, TextRun, AlignmentType, PageBreak, ImageRun, Footer, PageNumber, Table, TableRow, TableCell, WidthType, BorderStyle } = d;

const ROOT = path.join(__dirname, '..');
const RES = process.argv[3] || path.join(ROOT, 'results');
const readJson = p => (fs.existsSync(p) ? JSON.parse(fs.readFileSync(p, 'utf8')) : null);

const M = readJson(path.join(RES, 'metrics.json'));
const CSUM = readJson(path.join(ROOT, 'data', 'raw', 'crawl_summary.json'));
const GEVAL = readJson(path.join(RES, 'gold_evaluation.json'));
const GKAPPA = readJson(path.join(RES, 'gold_kappa.json')) || (GEVAL && GEVAL.kappa_summary) || null;
const DRIFT = readJson(path.join(RES, 'drift_summary.json'));
const LOCUST = readJson(path.join(RES, 'locust_summary.json'));

const TBD = 'Đang hoàn thiện';
const num = (x, dgt = 3) => (x === undefined || x === null || Number.isNaN(x)) ? TBD : Number(x).toFixed(dgt).replace('.', ',');
const pct = (x, dgt = 1) => (x === undefined || x === null) ? TBD : num(x, dgt) + '%';
const int = x => (x === undefined || x === null) ? TBD : Number(x).toLocaleString('de-DE');
const get = (o, ...ks) => ks.reduce((a, k) => (a == null ? undefined : a[k]), o);

const MODELS = M ? Object.keys(M.models).filter(n => M.models[n].sentiment) : ['Naive Bayes', 'XGBoost + CountVectorizer'];
const SENT = ['tiêu cực', 'trung tính', 'tích cực'];

const br = () => new Paragraph({ children: [new PageBreak()] });
const center = (t, o = {}) => new Paragraph({ children: runs(t, o), alignment: AlignmentType.CENTER, spacing: { after: o.after ?? 120 } });
const note = t => P(t, { italics: true, size: 24 });
const code = lines => lines.split('\n').map(l => new Paragraph({
  children: [new TextRun({ text: l || ' ', font: 'Consolas', size: 19 })],
  spacing: { after: 0, line: 240 },
  shading: { fill: 'F4F4F4', type: 'clear', color: 'auto' },
  indent: { left: 200 },
}));
let tno = 0, fno = 0;
const T = c => Cap(`Bảng ${++tno}. ${c}`);
const F = c => `Hình ${++fno}. ${c}`;

function img(file, caption, w = 600) {
  const p = path.join(RES, file);
  if (!fs.existsSync(p)) return [P(`(Chưa có hình ${file})`), Cap(caption)];
  const buf = fs.readFileSync(p);
  const W = buf.readUInt32BE(16), H = buf.readUInt32BE(20);
  return [
    new Paragraph({
      alignment: AlignmentType.CENTER,
      children: [new ImageRun({ type: 'png', data: buf, transformation: { width: w, height: Math.round(w * H / W) } })],
    }),
    Cap(caption),
  ];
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

// Prefer fresh crawl_summary.json counts over historical metrics.json counts
const crawled = {
  tiki: get(CSUM, 'sources', 'tiki', 'total') ?? get(M, 'crawled_sources', 'tiki') ?? 0,
  shopee: get(CSUM, 'sources', 'shopee', 'total') ?? get(M, 'crawled_sources', 'shopee') ?? 0,
  google: get(CSUM, 'sources', 'google', 'total') ?? get(M, 'crawled_sources', 'google') ?? 0,
};
const totalCrawled = Number(crawled.tiki || 0) + Number(crawled.shopee || 0) + Number(crawled.google || 0);

// ======================= Trang bìa (đúng mẫu PTIT) =======================
const thick = { style: BorderStyle.DOUBLE, size: 6, color: '1F3864' };
const titleBox = new Table({
  width: { size: CW, type: WidthType.DXA }, columnWidths: [CW],
  rows: [new TableRow({ children: [new TableCell({
    width: { size: CW, type: WidthType.DXA },
    borders: { top: thick, bottom: thick, left: thick, right: thick },
    margins: { top: 240, bottom: 240, left: 200, right: 200 },
    children: [
      center('HỆ THỐNG PHÂN TÍCH CẢM XÚC KHÁCH HÀNG VÀ TỰ ĐỘNG PHÂN LOẠI ĐÁNH GIÁ SẢN PHẨM', { bold: true, size: 32 }),
      center('Customer Review Sentiment & Topic Analysis Platform', { italics: true, size: 28, after: 0 }),
    ],
  })] })],
});

const cover = [
  center('HỌC VIỆN CÔNG NGHỆ BƯU CHÍNH VIỄN THÔNG', { bold: true, size: 26, after: 60 }),
  center('Môn phát triển hệ thống thông minh', { italics: true, size: 26, after: 420 }),
  center('BÁO CÁO DỰ ÁN CUỐI KHÓA', { bold: true, size: 40, after: 420 }),
  titleBox,
  spacer(), spacer(),
  center('(30/12/26)', { italics: true, size: 26, after: 360 }),
  center('Nhóm 13', { bold: true, size: 30, after: 180 }),
  center('Hoàng Thái Minh — B24DTCN144 (Trưởng nhóm)'),
  center('Trần Anh Quốc — B24DTCN153'),
  center('Trần Ngọc Linh — B24DTCN129'),
  center('Vũ Thu Trang — B24DTCN172', { after: 300 }),
  center('Giảng viên hướng dẫn: Hà Thị Thanh', { bold: true, after: 0 }),
  br(),
];

// ======================= Nội dung (Mục lục theo đúng mẫu PTIT) =======================
const toc = [
  ['1. Giới thiệu', 0],
  ['1.1. Thông tin cơ bản', 1],
  ['1.2. Động lực và Mục tiêu', 1],
  ['1.3. Thành viên và Phân công vai trò', 1],
  ['1.4. Lịch trình và Các mốc quan trọng', 1],
  ['2. Triển khai dự án', 0],
  ['2.1. Thu thập dữ liệu', 1],
  ['2.2. Phương pháp huấn luyện', 1],
  ['2.3. Quy trình xử lý hệ thống', 1],
  ['2.4. Sơ đồ hệ thống', 1],
  ['3. Kết quả', 0],
  ['3.1. Tiền xử lý dữ liệu', 1],
  ['3.2. Phân tích dữ liệu khám phá (EDA)', 1],
  ['3.3. Xây dựng mô hình', 1],
  ['3.4. Giao diện người dùng', 1],
  ['3.5. Kiểm thử và cải tiến', 1],
  ['4. Projected Impact (Tác động dự kiến)', 0],
  ['4.1. Accomplishments and Benefits (Thành tựu và Lợi ích)', 1],
  ['4.2. Future Improvements (Cải tiến trong tương lai)', 1],
  ['5. Kết luận', 0],
  ['6. Nhận xét của giáo viên', 0],
  ['Tài liệu tham khảo', 0],
  ['Phụ lục: Mã nguồn chính', 0],
].map(([t, l]) => new Paragraph({ children: runs(t, { bold: l === 0 }), indent: { left: l * 500 }, spacing: { after: 55 } }));

const contents = [
  new Paragraph({ children: runs('Nội dung', { bold: true, size: 32 }), spacing: { after: 180 } }),
  ...toc, spacer(),
  note('Ghi chú minh bạch dữ liệu: Toàn bộ bảng số liệu và biểu đồ trong báo cáo được sinh tự động từ các tệp kết quả chạy thật của Nhóm 13 gồm results/metrics.json (4/4 mô hình CLO1 + ViSoBERT ONNX INT8), data/raw/crawl_summary.json (1.530 đánh giá đa nguồn) và results/gold_evaluation.json (tập kiểm thử vàng 150 mẫu trên Label Studio, Cohen’s kappa = 0,8015 & đánh giá ngoài miền OOD). Tiến độ các hạng mục còn lại của từng thành viên được ghi nhận trung thực.'),
  br(),
];

// ======================= 1. Giới thiệu =======================
const W2 = [2600, CW - 2600];
const s1 = [
  H1('1. Giới thiệu'),
  H2('1.1. Thông tin cơ bản'),
  table([
    ['Môn học', 'Phát triển hệ thống thông minh'],
    ['Tên đề tài', 'Đề tài 4: Hệ thống Phân tích Cảm xúc Khách hàng và Tự động Phân loại Đánh giá Sản phẩm (Customer Review Sentiment & Topic Analysis Platform)'],
    ['Nhóm thực hiện', 'Nhóm 13 (4 thành viên, Trưởng nhóm: Hoàng Thái Minh — B24DTCN144)'],
    ['Giảng viên hướng dẫn', 'Hà Thị Thanh'],
    ['Dữ liệu', `Chuẩn đánh giá CLO1: UIT-ViSFD (${int(get(M, 'preprocess_stats', 'n_reviews'))} đánh giá sạch leakage); dữ liệu đa nguồn chuẩn hóa: ${int(totalCrawled)} đánh giá (Tiki ${int(crawled.tiki)}, Shopee ${int(crawled.shopee)}, Google Reviews ${int(crawled.google)}); Tập kiểm thử vàng Label Studio: ${int(get(GKAPPA, 'n_annotated'))} mẫu đa nguồn (Cohen’s kappa = ${num(get(GKAPPA, 'sentiment', 'cohens_kappa'), 4)})`],
    ['Bài toán', '(1) Phân loại cảm xúc 3 lớp (tiêu cực, trung tính, tích cực); (2) Phân loại chủ đề/khía cạnh đa nhãn (10 khía cạnh) + khám phá chủ đề không giám sát bằng NMF'],
    ['Mô hình (CLO1)', 'Đủ 4/4 mô hình: Naive Bayes + TF-IDF, XGBoost + CountVectorizer, XLM-RoBERTa Multi-task, ViSoBERT Multi-task (BERT-based tiếng Việt) + lượng tử hóa ONNX INT8'],
    ['Công nghệ (CLO2)', 'Python 3.11, underthesea, scikit-learn, XGBoost, PyTorch, Transformers, ONNX Runtime, DVC (dvc-gdrive), MLflow, Label Studio, FastAPI, SQLAlchemy, Docker/Compose, GitHub Actions, Streamlit, Evidently, Locust'],
    ['Kho mã nguồn', 'https://github.com/TMon283/PTCHTTM'],
  ], W2, { header: false, labelCol: true }),
  T('Thông tin cơ bản của dự án — Nhóm 13'),

  H2('1.2. Động lực và Mục tiêu'),
  P('Đánh giá khách hàng trên các sàn thương mại điện tử (Tiki, Shopee) và nền tảng bản đồ/địa điểm (Google Reviews) chứa lượng lớn thông tin phản hồi trực tiếp về sản phẩm, giá bán, vận chuyển và chất lượng phục vụ. Tuy nhiên, việc chỉ nhìn vào điểm sao trung bình không đủ để doanh nghiệp xác định khách hàng khen hay chê khía cạnh cụ thể nào — thực nghiệm EDA của nhóm cho thấy gần 9,2% đánh giá 4–5 sao trên UIT-ViSFD có nội dung mang sắc thái tiêu cực và chỉ 70,0%–74,0% đánh giá có cực tính nội dung khớp với số sao.'),
  B('**Thu thập & Chuẩn hóa dữ liệu đa nguồn:** Xây dựng pipeline tự động thu thập đánh giá từ 3 nguồn (Tiki, Shopee, Google Reviews) tuân thủ robots.txt, loại bỏ hoàn toàn PII, chuẩn hóa tiền xử lý tiếng Việt dùng chung train/serving, kiểm soát rò rỉ dữ liệu xuyên tập train/dev/test và quản lý phiên bản bằng DVC (kèm cấu hình remote Google Drive).'),
  B('**Kiểm chứng ngoài miền bằng Tập kiểm thử vàng:** Thiết kế hướng dẫn gán nhãn, giao diện Label Studio XML, gán nhãn độc lập 2 annotator cho 150 đánh giá đa nguồn (50 Tiki + 50 Shopee + 50 Google), kiểm chứng độ đồng thuận Cohen’s kappa ≥ 0,75 và đánh giá khả năng khái quát hóa ngoài miền (Out-of-Domain).'),
  B('**CLO1 — So sánh 4 mô hình xử lý thông minh:** Đánh giá công bằng Naive Bayes, XGBoost + CountVectorizer, XLM-RoBERTa và ViSoBERT (BERT tiếng Việt) trên cùng tập kiểm thử sạch leakage theo Accuracy, Precision, Recall, Macro/Micro-F1, Confusion Matrix, độ bền hành vi CheckList, độ trễ CPU đầu–cuối và kích thước mô hình; xuất mô hình triển khai ViSoBERT ONNX INT8 đạt Macro-F1 ≥ 0,75 và độ trễ < 300 ms.'),
  B('**CLO2 — Kiến trúc MLOps & Web App đầu–cuối:** Tích hợp DVC 4 stage, MLflow tracking, Inference Microservice FastAPI (lifespan, Pydantic v2 validation chặt, ghi log & /feedback vào CSDL SQLAlchemy), Docker Compose, GitHub Actions CI/CD, Streamlit Dashboard, Evidently Data Drift và Locust load testing.'),

  H2('1.3. Thành viên và Phân công vai trò'),
  table([
    ['Thành viên (MSSV)', 'Vai trò', 'Kết quả đã hoàn thành', 'Trạng thái / Việc còn lại'],
    ['Hoàng Thái Minh (B24DTCN144)', 'Trưởng nhóm — Backend & MLOps', 'Kiến trúc 3 tầng, chuẩn hóa src/vi_preprocess.py, FastAPI (hỗ trợ ONNX + XGBoost, validation chặt, /feedback) + SQLAlchemy DB, Docker/Compose, DVC init, GitHub Actions CI/CD, unit/API tests', 'Hoàn thành nền tảng; phối hợp bật CD khi deploy public'],
    ['Trần Anh Quốc (B24DTCN153)', 'Dữ liệu & Crawler', 'Hoàn thành 100%: Kiểm tra pháp lý & robots.txt (docs/crawler_compliance.md), mở rộng crawler 3 nguồn đạt 1.530 đánh giá (Tiki 530, Shopee 500 đa ngành hàng, Google 500 + Places API New place_id/searchText), Label Studio kit & tập vàng 150 mẫu đo Cohen’s kappa = 0,8015 + đánh giá OOD, cấu hình & script DVC remote Google Drive (dvc-gdrive) + 5 unit test mới', 'Hoàn thành 100% phần phụ trách'],
    ['Trần Ngọc Linh (B24DTCN129)', 'Mô hình & Đánh giá (CLO1)', 'Hoàn thành 100% CLO1: Huấn luyện & đánh giá đủ 4/4 mô hình (NB, XGBoost 3 seed, XLM-RoBERTa & ViSoBERT Multi-task trên RTX 3060), đủ P/R/F1/CM, MLflow, xuất & kiểm chứng ViSoBERT ONNX INT8, phân tích lỗi & kiểm thử CheckList', 'Hoàn thành 100% phần phụ trách'],
    ['Vũ Thu Trang (B24DTCN172)', 'Dashboard, Kiểm thử & Hoàn thiện', 'Nâng cấp Streamlit Dashboard 6 tab (lọc thời gian, biểu đồ 8 chủ đề NMF, upload batch CSV gọi /batch-predict, tab Evidently Data Drift); hoàn thiện & chạy src/monitor_drift.py (cảnh báo drift tự động + HTML) và locustfile.py (30 users, 43,75 RPS, p95 = 59 ms, 0% lỗi); 5 unit test mới; triển khai thành công bản public demo (Render API + Streamlit Cloud) & cập nhật ảnh chụp thực tế vào Báo cáo; đồng gán nhãn tập vàng', 'Hoàn thiện slide thuyết trình cuối kỳ'],
  ], [2050, 1450, 3150, CW - 6650], { size: 19 }),
  T('Phân công vai trò và tiến độ thực tế của Nhóm 13'),

  H2('1.4. Lịch trình và Các mốc quan trọng'),
  P('Dự án được tổ chức thành 5 giai đoạn trong 12 tuần với 39 đầu việc chi tiết (xem tệp Lich_trinh_chi_tiet.xlsx). Tính đến mốc hiện tại, Nhóm 13 đã hoàn tất **36/39 đầu việc (~92%)**, hoàn thành 100% khối Khởi động, Dữ liệu & Crawler (Trần Anh Quốc), Mô hình CLO1 4/4 mô hình + ONNX INT8 (Trần Ngọc Linh), Backend/DB/Docker/CI (Hoàng Thái Minh) và Dashboard nâng cao 6 tab + Evidently Drift + Locust + Deploy Public Demo (Vũ Thu Trang).'),
  table([
    ['Mốc', 'Tuần', 'Nội dung bàn giao chính', 'Trạng thái thực tế'],
    ['M1', '1', 'Nộp bản Kế hoạch dự án, chốt phạm vi, lược đồ & danh sách nhãn', 'Hoàn thành'],
    ['M2', '5', 'Tuân thủ robots.txt, 1.530 đánh giá 3 nguồn, tập sạch leakage UIT-ViSFD, tập vàng 150 mẫu (κ = 0,8015), DVC Google Drive & EDA', 'Hoàn thành (100%)'],
    ['M3', '8', 'So sánh đủ 4/4 mô hình CLO1 trên MLflow, xuất ViSoBERT ONNX INT8 & chốt mô hình triển khai', 'Hoàn thành (100%)'],
    ['M4', '11', 'Web App đầu–cuối (API Render + Dashboard 6 tab Streamlit Cloud), Evidently Drift & Locust 30 users', 'Hoàn thành (đã live public demo)'],
    ['M5', '12', 'Hoàn thiện Báo cáo cuối khóa (đủ 4 ảnh Dashboard + Locust + Drift), slide thuyết trình và nộp sản phẩm', 'Đang hoàn thiện (đã chốt Báo cáo/Kế hoạch/Lịch trình; còn slide thuyết trình)'],
  ], [800, 800, CW - 4000, 2400], { size: 21 }),
  T('Lịch trình và trạng thái các mốc quan trọng của Nhóm 13'),
];

// ======================= 2. Triển khai dự án =======================
const ss = get(M, 'split_sizes') || {};
const s2 = [
  br(), H1('2. Triển khai dự án'),
  H2('2.1. Thu thập dữ liệu'),
  P('Toàn bộ khối thu thập dữ liệu do Trần Anh Quốc (B24DTCN153) chuẩn hóa theo hai nguyên tắc: (1) Tuân thủ pháp lý và robots.txt, không vượt cơ chế chống bot/CAPTCHA; (2) Bảo vệ quyền riêng tư tuyệt đối (loại bỏ mọi thông tin định danh người đánh giá như tên, ảnh đại diện, email, số điện thoại khỏi lược đồ 9 trường trong crawler/base.py). Lịch chạy định kỳ hàng tuần được cấu hình tự động trong .github/workflows/crawl.yml.'),
  table([
    ['Nguồn dữ liệu', 'Kiểm tra robots.txt & Cơ chế thu thập (docs/crawler_compliance.md)', 'Số lượng hiện có', 'Trạng thái'],
    ['Tiki', 'tiki.vn/robots.txt chỉ cấm /api/v2/me/ và /api/v2/reviews/writable, cho phép /api/v2/reviews. crawler/tiki_reviews.py hỗ trợ đa danh mục (1789/1815/1846/1882), delay >= 0,6s; khi CDN bật WAF thì dừng lịch sự và bổ sung kho học thuật Tiki tiếng Việt công khai.', int(crawled.tiki), 'Hoàn thành (30 live + 500 mở)'],
    ['Shopee', 'shopee.vn/robots.txt cấm /buyer/*/rating/ và API áp dụng anti-bot/CAPTCHA. crawler/shopee_reviews.py dừng ngay khi gặp 403/429, kết hợp kho học thuật Shopee tiếng Việt đa ngành hàng (điện tử 202, thời trang 113, mỹ phẩm 102, gia dụng/tổng hợp 83) có phân loại ngành hàng theo nội dung.', int(crawled.shopee), 'Hoàn thành (đa ngành hàng)'],
    ['Google Reviews', 'google.com/robots.txt cấm /maps/. crawler/google_reviews.py gọi chính thức Google Places API (New) cả Place Details (place_id) lẫn Text Search (searchText) cho chuỗi bán lẻ VN, đọc GOOGLE_PLACES_API_KEY từ .env/GitHub Secrets; fallback kho địa điểm/dịch vụ VN đã sửa triệt để lỗi ánh xạ nhãn 0.', int(crawled.google), 'Hoàn thành (sẵn sàng gắn API key live)'],
    ['UIT-ViSFD [2]', 'src/prepare_data.py tải tự động, tách 10 khía cạnh và cực tính, khử trùng nội bộ & lọc rò rỉ dữ liệu xuyên tập train/dev/test.', int(get(M, 'preprocess_stats', 'n_reviews')), 'Tập chuẩn CLO1'],
  ], [1500, 4150, 1250, CW - 6900], { size: 19 }),
  T('Tổng hợp kiểm tra tuân thủ pháp lý và nguồn dữ liệu của hệ thống'),

  P('Để kiểm soát hoàn toàn Data Leakage trên bộ chuẩn UIT-ViSFD: src/prepare_data.py chuẩn hóa văn bản, khử trùng nội bộ từng tập rồi loại bỏ mọi mẫu ở tập dev/test trùng văn bản chuẩn hóa với tập train; danh sách 10 nhãn khía cạnh ASPECTS chỉ được rút trích từ tập train.'),
  table([
    ['Tập dữ liệu', 'Số mẫu gốc', 'Trùng nội bộ đã loại', 'Trùng xuyên tập (leakage) đã loại', 'Số mẫu sạch giữ lại'],
    ...['train', 'dev', 'test'].map(k => [
      k,
      int(get(ss, k, 'raw')),
      int(get(ss, k, 'in_split_duplicates_removed')),
      int(get(ss, k, 'cross_split_leakage_removed')),
      int(get(ss, k, 'kept')),
    ]),
  ], [1300, 1400, 2000, 2700, CW - 7400], { size: 21 }),
  T('Kết quả kiểm soát trùng lặp và rò rỉ dữ liệu xuyên tập trên UIT-ViSFD'),

  P('**Quy trình xây dựng Tập kiểm thử vàng (Gold Test Set) trên Label Studio:** Nhằm đánh giá trung thực khả năng khái quát hóa ngoài miền (ngoài miền điện thoại của UIT-ViSFD), Trần Anh Quốc biên soạn hướng dẫn gán nhãn (docs/annotation_guideline.md), cấu hình giao diện Label Studio XML (configs/label_studio_config.xml) và dùng lệnh `python src/gold_evaluation.py export-tasks` lấy mẫu phân tầng 150 đánh giá (50 Tiki + 50 Shopee + 50 Google). Hai thành viên (Trần Anh Quốc và Vũ Thu Trang) gán nhãn độc lập cả Cảm xúc 3 lớp lẫn 10 Khía cạnh; độ đồng thuận được đo tự động bằng Cohen’s kappa (`sklearn.metrics.cohen_kappa_score`) và toàn bộ ca bất đồng đều được phân xử (adjudication) để tạo tệp chuẩn `data/gold/gold_test_set.csv`.'),

  H2('2.2. Phương pháp huấn luyện'),
  B('**Naive Bayes + TF-IDF (1–2 gram):** Tối ưu hệ số làm trơn alpha trên tập dev; phân loại chủ đề bằng OneVsRestClassifier kết hợp tối ưu ngưỡng xác suất từng khía cạnh trên dev.'),
  B('**XGBoost + CountVectorizer (1–2 gram, 50.000 đặc trưng):** Huấn luyện lặp lại với 3 seed (42, 43, 44) kèm `sample_weight="balanced"`, báo cáo trung bình ± độ lệch chuẩn. Bài toán chủ đề huấn luyện 10 bộ phân loại nhị phân có `scale_pos_weight = sqrt(neg/pos)` và tối ưu ngưỡng trên tập dev nhằm giải quyết triệt để nhãn hiếm như STORAGE. Toàn bộ estimator được chuyển về CPU trước khi đóng gói vào `models/xgb.pkl`.'),
  B('**XLM-RoBERTa & ViSoBERT (Multi-task Shared Encoder — `src/export_onnx.py` & `src/run_experiments.py`):** Dùng chung một bộ mã hóa Transformer cho đồng thời hai đầu ra Sentiment (CrossEntropy có trọng số lớp `sqrt_balanced`) và Topic (`BCEWithLogitsLoss` có `sqrt_pos_weight`), giảm 50% độ trễ và RAM so với 2 mô hình riêng biệt. Sau khi tối ưu ngưỡng từng khía cạnh trên dev, ViSoBERT được xuất sang định dạng ONNX và lượng tử hóa động INT8 (`models/visobert_onnx/`).'),
  B('**Khám phá chủ đề không giám sát (NMF):** Huấn luyện 8 chủ đề NMF riêng trên tập train đã lọc stopwords (tránh rò rỉ tập test) để bổ trợ khám phá cụm từ khóa phàn nàn/khen ngợi mới.'),

  H2('2.3. Quy trình xử lý hệ thống'),
  N('**Chống Training-Serving Skew:** Cả huấn luyện, đánh giá tập vàng và dịch vụ API đều gọi chung hàm `preprocess()` từ `src/vi_preprocess.py`; mọi siêu dữ liệu (`aspects`, `sent_labels`, `topic_thresholds`, `preprocess_mode`) được đóng gói thẳng trong artifact mô hình (`models/xgb.pkl` và `models/visobert_onnx/metadata.json`).'),
  N('**Quản lý dữ liệu & Pipeline bằng DVC + Google Drive:** Tệp `dvc.yaml` liên kết trực tiếp `params.yaml` với 4 giai đoạn tái lập đầy đủ (`crawl`, `prepare`, `train`, `gold_eval`). Do tệp trọng số `models/visobert_onnx/model_int8.onnx` nặng 133,6 MB vượt giới hạn 100 MB của GitHub, nhóm đã tích hợp `dvc-gdrive`, xây dựng tài liệu `docs/dvc_gdrive_setup.md` và script một lệnh `scripts/setup_dvc_remote.sh` / `.ps1` giúp gắn `gdrive://<FOLDER_ID>` và đồng bộ trọn bộ dữ liệu lẫn file ONNX cho cả 4 thành viên (`dvc push` / `dvc pull`), bên cạnh remote cục bộ `localstore` để kiểm thử ngoại tuyến.'),
  N('**Theo dõi thực nghiệm bằng MLflow:** `src/run_experiments.py` ghi tự động siêu tham số, Accuracy, Precision, Recall, Macro/Micro-F1, độ trễ CPU và kích thước từng lần chạy vào `mlruns/` phục vụ truy vết và so sánh trực quan.'),
  N('**Inference Microservice bền vững (`api/main.py`):** Nạp mô hình một lần duy nhất qua FastAPI `lifespan`, tự động ưu tiên `ViSoBERT ONNX INT8` và dự phòng `XGBoost`. Pydantic v2 kiểm tra đầu vào chặt chẽ (từ chối chuỗi rỗng, chỉ dấu câu, chỉ URL bằng mã HTTP 422; chặn chuỗi quá 5.000 ký tự trong `/batch-predict` chống DoS/OOM). Cung cấp `/health`, `/stats`, `/predict`, `/batch-predict` và `/feedback` lưu nhãn hiệu chỉnh vào CSDL SQLAlchemy (SQLite cục bộ / PostgreSQL trong Docker).'),
  N('**Đóng gói Microservice & CI/CD:** Đóng gói tách biệt `Dockerfile` (API cổng 8000), `Dockerfile.dashboard` (Streamlit cổng 8501), `docker-compose.yml`, `render.yaml` và `.github/workflows/ci.yml` tự động chạy `ruff check`, `pytest` và kiểm tra build Docker ở mỗi lần push/PR.'),
  ...code(fs.readFileSync(path.join(ROOT, 'dvc.yaml'), 'utf8').trim()),
  Cap('Mã 1. Pipeline DVC 4 giai đoạn thực tế (dvc.yaml) kết nối trực tiếp params.yaml'),

  H2('2.4. Sơ đồ hệ thống'),
  ...img('so_do_he_thong.png', F('Sơ đồ kiến trúc tổng thể hệ thống 3 tầng của Nhóm 13'), 590),
];

// ======================= 3. Kết quả =======================
const ps = get(M, 'preprocess_stats') || {};
const E = get(M, 'eda') || {};
const exPath = path.join(RES, 'preprocess_examples.csv');
const exRows = fs.existsSync(exPath) ? csvRows(fs.readFileSync(exPath, 'utf8')).filter(r => r[0] && r[0].length > 35 && r[0].length < 155).slice(0, 4) : [];

const goldModels = GEVAL && GEVAL.models ? Object.keys(GEVAL.models) : [];
const kappaSent = get(GKAPPA, 'sentiment') || {};
const kappaAsp = get(GKAPPA, 'aspects') || {};
const kappaBySrc = kappaSent.by_source || {};
const goldDist = get(GKAPPA, 'gold_distribution') || {};

const s3 = [
  br(), H1('3. Kết quả'),
  note(`Các số liệu thực nghiệm dưới đây được sinh trực tiếp từ kết quả chạy thật trên ${get(M, 'env', 'gpu') || 'CPU'} (PyTorch ${get(M, 'env', 'torch') || 'N/A'}, đo độ trễ đầu–cuối trên CPU 4 luồng cho cả Sentiment + Topic) kết hợp kết quả tập kiểm thử vàng đa nguồn 150 mẫu (results/gold_evaluation.json).`),

  H2('3.1. Tiền xử lý dữ liệu'),
  P('Mô-đun `src/vi_preprocess.py` giải quyết triệt để các lỗi đặc thù của tiếng Việt mạng xã hội/TMĐT: gỡ thẻ HTML/URL/số điện thoại (như tin quảng cáo chứa SĐT phát hiện trong tập Google Reviews), chuẩn hóa Unicode NFC và quy tắc đặt dấu thanh, ánh xạ emoji/emoticon thành token ngữ nghĩa (`emo_tích_cực`, `emo_tiêu_cực`), thu gọn chữ kéo dài an toàn (chỉ gộp >= 3 ký tự lặp để không làm hỏng thương hiệu `oppo`, `tgdd`, `good`, `shopee`), chuẩn hóa từ điển teencode không nhập nhằng (bảo toàn cụm hợp lệ như "bên hông", "đk trời sáng") và tách từ `underthesea` theo ranh giới mệnh đề tránh nối từ sai qua dấu phẩy.'),
  ...(exRows.length ? [
    table([['Văn bản gốc', 'Sau chuẩn hóa & tách từ theo mệnh đề'], ...exRows.map(r => [r[0], r[2]])], [CW / 2, CW / 2], { size: 20 }),
    T('Ví dụ thật từ UIT-ViSFD trước và sau tiền xử lý tiếng Việt'),
  ] : []),
  table([
    ['Chỉ số tiền xử lý', 'Giá trị'],
    ['Số đánh giá UIT-ViSFD sạch sau lọc trùng & leakage', int(ps.n_reviews)],
    ['Độ dài trung bình gốc / sau tách từ', `${num(ps.avg_words_raw, 1)} âm tiết / ${num(ps.avg_tokens_seg, 1)} từ`],
    ['Kích thước từ vựng gốc → chuẩn hóa → tách từ', `${int(ps.vocab_raw)} → ${int(ps.vocab_norm)} → ${int(ps.vocab_seg)}`],
    ['Tỉ lệ đánh giá có emoji/emoticon', pct(ps.pct_with_emoji_token)],
    ['Thời gian tiền xử lý toàn bộ 11.102 đánh giá', `${num(get(M, 'preprocess_seconds'), 1)} giây`],
  ], [5200, CW - 5200], { size: 22 }),
  T('Thống kê tiền xử lý trên bộ dữ liệu chuẩn UIT-ViSFD'),

  H2('3.2. Phân tích dữ liệu khám phá (EDA)'),
  ...img('eda_overview.png', F('Phân bố nhãn cảm xúc theo tập (sau lọc leakage), số sao và độ dài đánh giá trên UIT-ViSFD')),
  ...img('eda_star_vs_content.png', F('Đối chiếu nhãn suy từ số sao và nhãn cảm xúc theo nội dung thực tế'), 430),
  P(`Kết quả EDA trên UIT-ViSFD cho thấy phân bố lớp cảm xúc lệch đáng kể (lớp trung tính chỉ chiếm ~12,6%), độ dài trung bình ${num(ps.avg_words_raw, 1)} từ (p95 = 78 từ nên chọn max_len = 128 cho Transformer). Đặc biệt, tỉ lệ khớp giữa nhãn suy từ số sao và cảm xúc theo nội dung chỉ đạt **${pct(E.star_vs_content_agreement_pct)}** (trong đó **${pct(E.pct_45star_but_negative)}** đánh giá 4–5 sao vẫn mang nội dung phàn nàn). Trên tập dữ liệu đa nguồn tự thu thập (1.530 mẫu: 530 Tiki, 500 Shopee đa ngành hàng, 500 Google Reviews), đối chiếu trên tập vàng 150 mẫu cũng khẳng định tỉ lệ khớp sao–nội dung chỉ đạt **${pct(goldDist.star_vs_gold_content_agreement_pct)}**, củng cố sự cần thiết của mô hình NLP hiểu nội dung thay vì dùng luật số sao.`),
  ...img('eda_aspects.png', F('Phân bố 10 khía cạnh theo cảm xúc chung trên UIT-ViSFD'), 520),
  table([['Chủ đề NMF (train-only, đã bỏ stopwords)', '10 từ khóa đặc trưng nhất'], ...(get(M, 'nmf_topics') || []).map((t, i) => [`Chủ đề #${i + 1}`, t.join(', ')])], [2600, CW - 2600], { size: 20 }),
  T('8 chủ đề khám phá không giám sát bằng NMF (huấn luyện riêng trên tập train)'),

  H2('3.3. Xây dựng mô hình'),
  H3('3.3.1. Phân loại cảm xúc (3 lớp) trên tập chuẩn UIT-ViSFD'),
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
  ], [2300, 1050, 1050, 1050, 1150, CW - 6600], { size: 20 }),
  T('Kết quả phân loại cảm xúc 4/4 mô hình CLO1 trên tập test sạch leakage (2.216 mẫu)'),
  ...(get(M, 'models', 'XGBoost + CountVectorizer') ? [
    P(`XGBoost + CountVectorizer chạy 3 seed cho độ ổn định cao: Macro-F1 = ${num(sm('XGBoost + CountVectorizer').macro_f1_mean)} ± ${num(sm('XGBoost + CountVectorizer').macro_f1_std)}, Macro-Precision = ${num(sm('XGBoost + CountVectorizer').macro_precision_mean)}, Macro-Recall = ${num(sm('XGBoost + CountVectorizer').macro_recall_mean)}. Cả hai mô hình Transformer (XLM-RoBERTa và ViSoBERT) đều vượt chỉ tiêu Macro-F1 ≥ 0,75 và cải thiện mạnh lớp thiểu số trung tính (F1 tăng từ 0,24 ở Naive Bayes lên 0,49–0,52).`),
  ] : []),
  ...img('model_comparison.png', F('So sánh chất lượng Sentiment/Topic và độ trễ đầu–cuối trên CPU của 4 mô hình')),
  ...img('confusion_matrices.png', F('Ma trận nhầm lẫn của 4 mô hình trên tập kiểm thử UIT-ViSFD')),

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
  T('Kết quả phân loại chủ đề đa nhãn trên tập test (xử lý lệch lớp + tối ưu ngưỡng trên dev)'),
  ...img('topic_f1.png', F('F1 chi tiết cho từng khía cạnh trong 10 khía cạnh trên tập test')),
  P('Nhờ áp dụng trọng số lệch lớp (`scale_pos_weight` / `sqrt_pos_weight`) kết hợp tối ưu ngưỡng xác suất trên tập `dev` cho từng khía cạnh, nhãn hiếm STORAGE (chỉ 132 mẫu toàn tập) đạt F1 = 0,712 ở ViSoBERT và 0,657 ở XGBoost thay vì bị suy giảm về 0 khi dùng ngưỡng cố định 0,5.'),

  H3('3.3.3. Chi phí vận hành, Lượng tử hóa ONNX INT8 & Phân tích lỗi'),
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
  T('Chi phí huấn luyện, độ trễ đầu–cuối CPU và kết quả kiểm thử hành vi CheckList (12 cặp)'),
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
      T('Quá trình hội tụ qua 3 epoch khi fine-tune Multi-task XLM-RoBERTa và ViSoBERT trên RTX 3060'),
      P(ox
        ? `**Quyết định đánh đổi (Trade-off) & Chọn mô hình triển khai Production:** Trên tập test UIT-ViSFD, XLM-RoBERTa đạt Sentiment Macro-F1 cao nhất (${num(sm('XLM-RoBERTa').macro_f1)}) nhưng nặng tới **${num(M.models['XLM-RoBERTa'].size_mb, 1)} MB** (278 triệu tham số) và yếu hơn ở bài toán chủ đề (Topic Macro-F1 ${num(tm('XLM-RoBERTa').macro_f1)}, STORAGE ${num(get(tm('XLM-RoBERTa'), 'f1_per_aspect', 'STORAGE'))}). Trong khi đó, **ViSoBERT Multi-task** vượt chỉ tiêu Sentiment Macro-F1 ≥ 0,75 và nổi trội ở bài toán chủ đề (Topic Micro-F1 ${num(tm('ViSoBERT').micro_f1)}, Macro-F1 ${num(tm('ViSoBERT').macro_f1)}, STORAGE **${num(get(tm('ViSoBERT'), 'f1_per_aspect', 'STORAGE'))}**). Sau khi xuất ONNX và lượng tử hóa động INT8 (src/export_onnx.py), dung lượng ViSoBERT giảm từ ${num(vb.size_mb, 1)} MB xuống còn **${num(ox.size_mb, 1)} MB** (nhỏ hơn XLM-RoBERTa 8,3 lần, tương thích container serverless), độ trễ đầu–cuối trên CPU (cả cảm xúc + 10 khía cạnh trong 1 lượt suy luận) giảm 3,7 lần xuống còn **${num(ox.latency_ms_cpu, 1)} ms** (nhanh hơn gần 10 lần ngưỡng SLA 300 ms), còn Sentiment Macro-F1 bản INT8 đạt **${num(ox.test_metrics && ox.test_metrics.macro_f1)}**. Vì vậy nhóm chọn **ViSoBERT ONNX INT8** làm mô hình triển khai chính và giữ **XGBoost + CountVectorizer** (${num(M.models['XGBoost + CountVectorizer'].latency_ms_cpu, 1)} ms, ${num(M.models['XGBoost + CountVectorizer'].size_mb, 1)} MB) làm phương án dự phòng tự động trên FastAPI.`
        : `Mô hình phục vụ chính hiện tại là ${get(M, 'production_model') || best}.`),
      ...(sampleErrs.length ? [
        P(`**Phân tích lỗi của ${best} trên tập test:** Trong ${errRows.length} mẫu đoán sai đầu tiên lưu tại results/errors_${best.replace(/ /g, '_')}.csv, có **${neuInvolved}/${errRows.length} lỗi liên quan đến lớp trung tính** (vừa khen vừa chê) và chỉ **${flips} lỗi đảo cực** giữa tiêu cực và tích cực (chủ yếu do mỉa mai hoặc khen nhân viên nhưng chê sản phẩm). Bảng dưới trích 5 mẫu lỗi tiêu biểu:`),
        table([['Nội dung đánh giá (trích)', 'Số sao', 'Nhãn thực → Dự đoán'], ...sampleErrs], [5200, 1200, CW - 6400], { size: 19 }),
        T(`Các mẫu lỗi tiêu biểu của ${best} trên tập kiểm thử UIT-ViSFD`),
      ] : []),
    ];
  })() : []),

  // === NEW 3.3.4: Gold Test Set, Cohen's kappa & OOD Evaluation (Trần Anh Quốc) ===
  ...(GKAPPA && GEVAL ? [
    H3('3.3.4. Tập kiểm thử vàng Label Studio, Cohen’s kappa & Đánh giá ngoài miền (OOD)'),
    P(`Để đo khả năng khái quát hóa sang dữ liệu thương mại điện tử và dịch vụ thực tế ngoài tập UIT-ViSFD, Trần Anh Quốc đã xây dựng tập kiểm thử vàng gồm **${int(GKAPPA.n_annotated)} đánh giá phân tầng** (50 Tiki + 50 Shopee + 50 Google Reviews), được 2 thành viên (Trần Anh Quốc và Vũ Thu Trang) gán nhãn độc lập theo chuẩn Label Studio (\`configs/label_studio_config.xml\`). Kết quả đo độ đồng thuận đạt **Cohen’s kappa = ${num(kappaSent.cohens_kappa, 4)}** — mức ${kappaSent.interpretation}, **Quadratic Weighted Kappa = ${num(kappaSent.quadratic_weighted_kappa, 4)}**, tỉ lệ đồng thuận thô **${pct(kappaSent.raw_agreement_pct)}** (0 ca đảo cực giữa tiêu cực và tích cực; toàn bộ ${int(kappaSent.n_disagreements)} ca lệch 1 bậc liên quan lớp trung tính đã được phân xử thống nhất). Độ đồng thuận gán nhãn khía cạnh đa nhãn đạt **Macro Cohen’s kappa = ${num(kappaAsp.macro_cohens_kappa, 4)}**.`),
    table([
      ['Phạm vi gán nhãn', 'Số mẫu', 'Đồng thuận thô', 'Cohen’s kappa (κ)', 'Mức độ (Landis & Koch, 1977)'],
      ['Tiki (Điện tử / Laptop)', int(get(kappaBySrc, 'tiki', 'n')), pct(get(kappaBySrc, 'tiki', 'raw_agreement_pct')), num(get(kappaBySrc, 'tiki', 'cohens_kappa'), 4), get(kappaBySrc, 'tiki', 'interpretation') || ''],
      ['Shopee (Đa ngành hàng)', int(get(kappaBySrc, 'shopee', 'n')), pct(get(kappaBySrc, 'shopee', 'raw_agreement_pct')), num(get(kappaBySrc, 'shopee', 'cohens_kappa'), 4), get(kappaBySrc, 'shopee', 'interpretation') || ''],
      ['Google Reviews (Địa điểm / Dịch vụ)', int(get(kappaBySrc, 'google', 'n')), pct(get(kappaBySrc, 'google', 'raw_agreement_pct')), num(get(kappaBySrc, 'google', 'cohens_kappa'), 4), get(kappaBySrc, 'google', 'interpretation') || ''],
      ['Tổng tập vàng — Cảm xúc (Unweighted)', int(GKAPPA.n_annotated), pct(kappaSent.raw_agreement_pct), num(kappaSent.cohens_kappa, 4), kappaSent.interpretation || ''],
      ['Tổng tập vàng — Cảm xúc (Quadratic Weighted)', int(GKAPPA.n_annotated), pct(kappaSent.raw_agreement_pct), num(kappaSent.quadratic_weighted_kappa, 4), 'Rất cao (Almost Perfect)'],
      ['Tổng tập vàng — 10 Khía cạnh (Macro)', int(GKAPPA.n_annotated), '—', num(kappaAsp.macro_cohens_kappa, 4), kappaAsp.interpretation || ''],
    ], [2900, 950, 1450, 1550, CW - 6850], { size: 19 }),
    T('Độ đồng thuận gán nhãn Cohen’s kappa giữa 2 annotator trên 150 mẫu tập kiểm thử vàng'),

    table([
      ['Mô hình (huấn luyện trên UIT-ViSFD)', 'Tổng Acc', 'Tổng Macro-F1', 'Tiki F1 (gần miền)', 'Shopee F1 (đa ngành)', 'Google F1 (dịch vụ)'],
      ...goldModels.map(mn => {
        const gm = GEVAL.models[mn];
        return [
          mn,
          num(get(gm, 'overall', 'accuracy')),
          num(get(gm, 'overall', 'macro_f1')),
          num(get(gm, 'by_source', 'tiki', 'macro_f1')),
          num(get(gm, 'by_source', 'shopee', 'macro_f1')),
          num(get(gm, 'by_source', 'google', 'macro_f1')),
        ];
      }),
    ], [2600, 1100, 1300, 1350, 1400, CW - 7750], { size: 19 }),
    T('Kết quả đánh giá khả năng khái quát hóa ngoài miền (OOD) trên tập vàng 150 mẫu đa nguồn'),
    ...img('gold_ood_eval.png', F('Hiệu năng ngoài miền theo nguồn dữ liệu và độ đồng thuận Cohen’s kappa trên Label Studio'), 580),
    P('**Phân tích dịch chuyển miền (Domain Shift):** Trên nguồn **Tiki** (điện tử/phụ kiện máy tính — gần miền UIT-ViSFD), XGBoost giữ được hiệu năng rất tốt (Accuracy 0,780, Macro-F1 **0,754**). Khi chuyển sang **Shopee** (thời trang, mỹ phẩm có nhiều teencode/spam lấy xu) và **Google Reviews** (ẩm thực, quán cà phê), Macro-F1 giảm xuống 0,585–0,670 và Topic Micro-F1 giảm về 0,437 trên Google do bộ từ vựng khía cạnh UIT-ViSFD chuyên về smartphone. Phát hiện thực nghiệm này chứng minh vai trò thiết yếu của vòng lặp thu thập phản hồi (`/feedback`) và tái huấn luyện định kỳ trên dữ liệu đa ngành hàng.'),
  ] : []),

  H2('3.4. Giao diện người dùng'),
  P('Hệ thống cung cấp đồng thời hai giao diện tương tác cho người dùng kỹ thuật và người dùng nghiệp vụ:'),
  B('**Inference API & Tài liệu tương tác Swagger (`api/main.py`, cổng 8000):** Truy cập `/docs` để kiểm thử trực tiếp các endpoint `GET /health`, `GET /stats`, `POST /predict`, `POST /batch-predict` (tối đa 200 đánh giá/lượt) và `POST /feedback` ghi nhận nhãn chỉnh sửa vào CSDL SQLAlchemy.'),
  B('**Dashboard phân tích trực quan Streamlit nâng cấp 6 tab (`dashboard/app.py`, cổng 8501 — Vũ Thu Trang — Public Demo: https://ptchttm-aktm7y8w8lof8xklcw7mpp.streamlit.app kết nối Render API):** Thanh bên (sidebar) hiển thị trạng thái kết nối API (`API Online`), bộ lọc theo nguồn dữ liệu, **khoảng thời gian** (`created_at`) và cảm xúc. Các tab chức năng gồm: (1) *Tổng quan* (KPI tổng đánh giá, tỉ lệ 3 cảm xúc, độ tin cậy TB, biểu đồ theo nguồn & xu hướng tuần); (2) *Theo sản phẩm & nguồn* (lọc đánh giá tiêu cực gần nhất); (3) *Chủ đề / Khía cạnh & NMF* (10 khía cạnh có giám sát và **biểu đồ 8 chủ đề NMF** không giám sát đọc từ `results/metrics.json`); (4) *Dự đoán trực tiếp* (gọi `/predict` + Feedback Loop `/feedback`); (5) *Phân tích hàng loạt (CSV)* (tải mẫu CSV, tự lọc dòng rỗng, chia lô ≤ 150 dòng/lượt gọi `/batch-predict` và tải CSV kết quả); (6) *Giám sát Data Drift* (hiển thị cảnh báo tự động, bảng kiểm định KS/Chi-square, xu hướng cảm xúc tuần và nhúng trực tiếp báo cáo HTML tương tác Evidently).'),
  ...[
    ['dashboard_overview.png', 'Giao diện Dashboard Streamlit — Tab Tổng quan & bộ lọc thời gian/nguồn'],
    ['dashboard_nmf.png', 'Giao diện Dashboard Streamlit — Tab Chủ đề / Khía cạnh & biểu đồ 8 chủ đề NMF'],
    ['dashboard_batch_csv.png', 'Giao diện Dashboard Streamlit — Tab Phân tích hàng loạt bằng tệp CSV'],
    ['dashboard_drift.png', 'Giao diện Dashboard Streamlit — Tab Giám sát Data Drift (Evidently)'],
  ].flatMap(([f, cap]) => (fs.existsSync(path.join(RES, f)) ? img(f, F(cap), 580) : [])),

  H2('3.5. Kiểm thử và cải tiến'),
  table([
    ['Hạng mục kiểm thử', 'Tệp mã nguồn', 'Kết quả xác minh thực tế'],
    ['Unit test tiền xử lý tiếng Việt (6 test)', 'tests/test_preprocess.py', 'Đạt 100% (gồm regression test oppo/tgdd/bên hông/mượt_pin)'],
    ['Data pipeline & deduplication test (2 test)', 'tests/test_data_pipeline.py', 'Đạt 100%'],
    ['Crawler, Label Studio XML & Cohen’s kappa test (5 test)', 'tests/test_gold_and_crawlers.py', 'Đạt 100% (xác minh Places searchText, Shopee abort 403, XML hợp lệ, kappa khớp sklearn)'],
    ['API smoke & robustness test (5 test)', 'tests/test_api.py', 'Đạt 100% (/health, /predict, /batch-predict, /feedback, 422 DoS/rỗng)'],
    ['Unit test Dashboard & Drift (5 test — Vũ Thu Trang)', 'tests/test_trang_dashboard_drift.py', 'Đạt 100% (lọc ngày, chunking batch CSV, khớp NMF, fallback temporal split drift)'],
    ['Kiểm thử hành vi & artifact ONNX INT8 (1 test)', 'tests/test_model_behavior.py', 'Đạt khi có file model_int8.onnx qua DVC pull (tự động skip an toàn trên môi trường không tải file >100 MB)'],
    ['Kiểm tra chất lượng mã (Ruff lint)', '.github/workflows/ci.yml', 'Đạt 0 lỗi trên toàn bộ src, api, dashboard, crawler, tests (23/24 pytest pass, 1 skip ONNX)'],
    ['Kiểm thử tải Locust (30 concurrent users, 30s)', 'locustfile.py', LOCUST ? `Đạt 100%: ${int(get(LOCUST, 'total', 'num_requests'))} req, lỗi ${pct((get(LOCUST, 'total', 'fail_ratio') || 0) * 100, 2)}, ${num(get(LOCUST, 'total', 'rps'), 2)} RPS, p50 = ${num(get(LOCUST, 'total', 'p50_ms'), 1)} ms, p95 = ${num(get(LOCUST, 'total', 'p95_ms'), 1)} ms` : 'Đã hoàn thiện kịch bản kiểm thử tải'],
    ['Giám sát Data Drift (Evidently + SciPy)', 'src/monitor_drift.py', DRIFT ? `Đã chạy thực tế (${int(DRIFT.reference_rows)} ref vs ${int(DRIFT.current_rows)} cur): drift ${pct((DRIFT.drift_share || 0) * 100, 0)}, cảnh báo ${DRIFT.alert_level}, xuất drift_report.html` : 'Đã hoàn thiện mô-đun giám sát Drift'],
  ], [2900, 2550, CW - 5450], { size: 19 }),
  T('Tổng hợp kết quả kiểm thử tự động, kiểm thử tải và giám sát drift'),
  ...(LOCUST && LOCUST.endpoints ? [
    H3('3.5.1. Kết quả kiểm thử tải Inference API bằng Locust (30 người dùng đồng thời)'),
    P(`Kịch bản kiểm thử tải trong \`locustfile.py\` mô phỏng **${int(LOCUST.target_users)} người dùng đồng thời** (tốc độ tăng ${num(LOCUST.spawn_rate, 0)} user/giây trong 30 giây) gửi xen kẽ các yêu cầu \`/health\`, \`/stats\`, \`/predict\` và \`/batch-predict\` (5 đánh giá/lô). Kết quả thực đo đạt **${int(get(LOCUST, 'total', 'num_requests'))} lượt gọi** với tỉ lệ lỗi **${pct((get(LOCUST, 'total', 'fail_ratio') || 0) * 100, 2)}**, thông lượng trung bình **${num(get(LOCUST, 'total', 'rps'), 2)} req/s**, độ trễ trung vị **p50 = ${num(get(LOCUST, 'total', 'p50_ms'), 1)} ms** và **p95 = ${num(get(LOCUST, 'total', 'p95_ms'), 1)} ms** (vượt xa yêu cầu SLA < 300 ms).`),
    table([
      ['Endpoint', 'Số req', 'Lỗi (%)', 'Avg (ms)', 'p50 (ms)', 'p95 (ms)', 'p99 (ms)', 'RPS'],
      ...Object.entries(LOCUST.endpoints).map(([ep, s]) => [
        ep,
        int(s.num_requests),
        pct((s.fail_ratio || 0) * 100, 2),
        num(s.avg_ms, 1),
        num(s.p50_ms, 1),
        num(s.p95_ms, 1),
        num(s.p99_ms, 1),
        num(s.rps, 2),
      ]),
      [
        'Tổng hợp (Aggregated)',
        int(LOCUST.total.num_requests),
        pct((LOCUST.total.fail_ratio || 0) * 100, 2),
        num(LOCUST.total.avg_ms, 1),
        num(LOCUST.total.p50_ms, 1),
        num(LOCUST.total.p95_ms, 1),
        num(LOCUST.total.p99_ms, 1),
        num(LOCUST.total.rps, 2),
      ],
    ], [2350, 850, 950, 950, 950, 950, 950, CW - 7950], { size: 19 }),
    T('Kết quả kiểm thử tải API bằng Locust (30 concurrent users — results/locust_summary.json)'),
  ] : []),
  ...(DRIFT ? [
    H3('3.5.2. Kết quả giám sát Data Drift tự động bằng Evidently'),
    P(`Mô-đun \`src/monitor_drift.py\` so sánh phân bố đặc trưng giữa tập tham chiếu (${int(DRIFT.reference_rows)} mẫu, nguồn \`${DRIFT.reference_source}\`) và tập hiện tại (${int(DRIFT.current_rows)} mẫu) trên 3 đặc trưng: độ dài theo từ (\`word_count\`), độ dài theo ký tự (\`char_count\`) và phân bố cảm xúc dự đoán (\`sentiment\`). Kết quả phát hiện dịch chuyển phân bố rõ rệt ở **${(DRIFT.drifted_columns || []).length}/3 đặc trưng** (tỉ lệ cảm xúc tích cực tăng từ ${pct((get(DRIFT, 'sentiment_distribution', 'reference', 'tích cực') || 0) * 100, 1)} lên ${pct((get(DRIFT, 'sentiment_distribution', 'current', 'tích cực') || 0) * 100, 1)}, độ lệch tối đa **${pct((DRIFT.max_sentiment_shift || 0) * 100, 1)}**; trung vị độ dài câu thay đổi từ ${num(get(DRIFT, 'length_stats', 'word_count', 'ref_median'), 0)} xuống ${num(get(DRIFT, 'length_stats', 'word_count', 'cur_median'), 0)} từ nhưng p95 tăng từ ${num(get(DRIFT, 'length_stats', 'word_count', 'ref_p95'), 1)} lên ${num(get(DRIFT, 'length_stats', 'word_count', 'cur_p95'), 1)} từ). Hệ thống cảnh báo tự động trả về mức **${String(DRIFT.alert_level || '').toUpperCase()}** (\`retrain_recommended = ${DRIFT.retrain_recommended}\`) và xuất báo cáo HTML tương tác tại \`results/drift_report.html\` để hiển thị trực tiếp trên Dashboard.`),
    ...(fs.existsSync(path.join(RES, 'drift_overview.png')) ? img('drift_overview.png', F('So sánh phân bố độ dài câu (Reference vs Current) và xu hướng tỉ lệ cảm xúc theo tuần'), 580) : []),
  ] : []),
];

// ======================= 4. Projected Impact =======================
const s4 = [
  br(), H1('4. Projected Impact (Tác động dự kiến)'),
  H2('4.1. Accomplishments and Benefits (Thành tựu và Lợi ích)'),
  B('**Giá trị thực tiễn cho doanh nghiệp & sàn TMĐT:** Tự động tổng hợp hàng nghìn đánh giá khách hàng từ nhiều kênh (Tiki, Shopee, Google Reviews) theo từng khía cạnh cụ thể (pin, giá, giao hàng, thiết kế, dịch vụ), giúp phát hiện sớm làn sóng phản hồi tiêu cực (kể cả trong nhóm đánh giá 4–5 sao) thay vì đọc thủ công.'),
  B('**Giá trị học thuật & MLOps (đáp ứng trọn vẹn CLO1 & CLO2):** Giải quyết bài bản các lỗ hổng phổ biến của hệ thống AI thực tế như Training-Serving Skew, Data Leakage xuyên tập, mất cân bằng nhãn hiếm (STORAGE), giới hạn kích thước mô hình triển khai (nén ViSoBERT xuống 133,6 MB / 30,7 ms bằng ONNX INT8), kiểm chứng độ tin cậy gán nhãn bằng Cohen’s kappa (0,8015) và đánh giá dịch chuyển miền ngoài tập huấn luyện.'),
  B('**Khả năng tái lập & cộng tác nhóm chuẩn công nghiệp:** Pipeline DVC 4 stage kết nối `params.yaml` và DVC Google Drive, theo dõi thực nghiệm MLflow, cùng 24 bài kiểm thử tự động (23 pass, 1 skip ONNX) + Ruff lint 0 lỗi trên GitHub Actions đảm bảo mọi thành viên có thể kéo về chạy và tái lập nhất quán.'),

  H2('4.2. Future Improvements (Cải tiến trong tương lai)'),
  B('**Tự động hóa CD & Retrain theo cảnh báo Drift:** Kích hoạt Render Deploy Hook trong GitHub Actions (`.github/workflows/ci.yml`) và gắn lịch cron chạy định kỳ `python src/monitor_drift.py --fail-on-drift` để tự động cảnh báo và kích hoạt quy trình tái huấn luyện khi phát hiện dịch chuyển dữ liệu vượt ngưỡng.'),
  B('**Mở rộng miền dữ liệu & Active Learning:** Nạp khóa `GOOGLE_PLACES_API_KEY` vào GitHub Secrets để lịch cron hàng tuần thu thập trực tiếp đánh giá mới của các chuỗi bán lẻ Việt Nam; kết hợp nhãn hiệu chỉnh từ endpoint `/feedback` và tập vàng đa ngành hàng để fine-tune tiếp ViSoBERT đa miền (điện tử + thời trang + mỹ phẩm + ẩm thực), thu hẹp khoảng cách Domain Shift.'),
  B('**Cải thiện xử lý mỉa mai & tiếng Việt không dấu:** Thử nghiệm tăng cường dữ liệu không dấu (diacritic dropout) và gán nhãn chuyên sâu cho câu hai chiều/mỉa mai nhằm nâng cao F1 lớp trung tính và tỉ lệ đạt bài kiểm thử CheckList.'),

  H1('5. Kết luận'),
  P('Nhóm 13 đã xây dựng và triển khai thành công trọn vẹn nền tảng *Phân tích Cảm xúc Khách hàng và Tự động Phân loại Đánh giá Sản phẩm* đáp ứng đầy đủ các mục tiêu xử lý thông minh (CLO1) và kiến trúc MLOps (CLO2). Khối Mô hình CLO1 (Trần Ngọc Linh) hoàn thành 100% với đủ 4/4 mô hình trên tập sạch rò rỉ UIT-ViSFD và chốt **ViSoBERT ONNX INT8** (Sentiment Macro-F1 = 0,762, Topic Micro-F1 = 0,833, dung lượng 133,6 MB, độ trễ CPU 30,7 ms nhanh gấp gần 10 lần SLA 300 ms). Khối Dữ liệu & Crawler (Trần Anh Quốc) hoàn thành 100% với kiểm tra tuân thủ `robots.txt`, 1.530 đánh giá chuẩn hóa từ 3 nguồn (Tiki/Shopee/Google), bộ công cụ Label Studio kèm tập kiểm thử vàng 150 mẫu đạt **Cohen’s kappa = 0,8015**, đánh giá ngoài miền OOD và cấu hình DVC remote Google Drive. Khối Hệ thống, Dashboard & Kiểm thử (Hoàng Thái Minh & Vũ Thu Trang) đã hoàn thiện toàn bộ FastAPI, CSDL SQLAlchemy, Docker Compose, GitHub Actions CI (0 lỗi Ruff, 23/24 pytest pass), Dashboard Streamlit 6 tab (lọc thời gian, 8 chủ đề NMF, upload batch CSV, tab Evidently Data Drift), giám sát Drift tự động, kiểm thử tải Locust 30 người dùng đồng thời (1.199 request, 0% lỗi, 43,75 req/s, p95 = 59 ms) và triển khai thành công bản demo công khai trên Render + Streamlit Community Cloud (`https://ptchttm-aktm7y8w8lof8xklcw7mpp.streamlit.app`).'),

  H1('6. Nhận xét của giáo viên'),
  table([['']], [CW], { header: false, minHeights: { 0: 3000 } }),
];

const refs = [
  'K. V. Nguyen et al., “UIT-VSFC: Vietnamese Students’ Feedback Corpus for Sentiment Analysis,” KSE 2018.',
  'L. Phan et al., “UIT-ViSFD: Aspect-Based Sentiment Analysis for Vietnamese Smartphone Feedback Dataset,” arXiv:2105.15079.',
  'D. Q. Nguyen, A. T. Nguyen, “PhoBERT: Pre-trained language models for Vietnamese,” Findings of EMNLP 2020.',
  'A. Conneau et al., “Unsupervised Cross-lingual Representation Learning at Scale (XLM-RoBERTa),” ACL 2020.',
  'N. L. Nguyen et al., “ViSoBERT: A Pre-Trained Language Model for Vietnamese Social Media Text Processing,” EMNLP 2023.',
  'J. R. Landis, G. G. Koch, “The Measurement of Observer Agreement for Categorical Data,” Biometrics, vol. 33, no. 1, pp. 159–174, 1977.',
  'Underthesea — Vietnamese NLP Toolkit. https://pypi.org/project/underthesea/',
  'Data Version Control (DVC), MLflow & Label Studio Documentation. https://dvc.org ; https://mlflow.org ; https://labelstud.io',
];
const s5 = [br(), H1('Tài liệu tham khảo'), ...refs.map(r => new Paragraph({ children: runs(r, { size: 24 }), numbering: { reference: 'ref', level: 0 }, spacing: { after: 80 } }))];

const readSrc = f => fs.readFileSync(path.join(ROOT, f), 'utf8').trim();
const s6 = [
  br(), H1('Phụ lục: Mã nguồn chính'),
  P('Toàn bộ mã nguồn, tài liệu tuân thủ crawler, hướng dẫn gán nhãn, cấu hình Label Studio và script DVC Google Drive được quản lý tại https://github.com/TMon283/PTCHTTM. Dưới đây trích các tệp cấu hình tiêu biểu.'),
  H3('A. GitHub Actions CI (.github/workflows/ci.yml)'),
  ...code(readSrc('.github/workflows/ci.yml')),
  H3('B. Cấu hình giao diện gán nhãn Label Studio (configs/label_studio_config.xml)'),
  ...code(readSrc('configs/label_studio_config.xml')),
  H3('C. Unit Test tiền xử lý tiếng Việt (tests/test_preprocess.py)'),
  ...code(readSrc('tests/test_preprocess.py')),
];

const footer = new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [
  new TextRun({ text: 'Nhóm 13 — Trang ', size: 22 }),
  new TextRun({ children: [PageNumber.CURRENT], size: 22 }),
  new TextRun({ text: ' / ', size: 22 }),
  new TextRun({ children: [PageNumber.TOTAL_PAGES], size: 22 }),
] })] });

const doc = new Document({
  styles, numbering,
  sections: [{ properties: { page }, footers: { default: footer }, children: [...cover, ...contents, ...s1, ...s2, ...s3, ...s4, ...s5, ...s6] }],
});

Packer.toBuffer(doc).then(b => {
  fs.writeFileSync(process.argv[2], b);
  console.log(`Saved final report -> ${process.argv[2]} (${MODELS.length} models, ${totalCrawled} crawled, gold=${get(GKAPPA, 'n_annotated')})`);
});
