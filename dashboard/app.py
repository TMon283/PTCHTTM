"""Streamlit Dashboard for Customer Review Sentiment & Topic Analysis Platform.

Author/Owner (Dashboard & Monitoring Upgrade): Vũ Thu Trang (B24DTCN172) — Nhóm 13.

Features:
- Tab 1 (Tổng quan): KPIs, sentiment distribution by source, weekly trend.
- Tab 2 (Theo sản phẩm & nguồn): Product drill-down & latest negative reviews.
- Tab 3 (Chủ đề / Khía cạnh & NMF): 10 supervised aspects + 8 NMF topic discovery charts.
- Tab 4 (Dự đoán trực tiếp): Live `/predict` inference + `/feedback` human-in-the-loop form.
- Tab 5 (Phân tích hàng loạt CSV): Upload CSV, chunked `/batch-predict` (<= 200/req), download CSV.
- Tab 6 (Giám sát Data Drift): Automated Evidently drift alerts, length/weekly stats & embedded HTML report.
"""
from __future__ import annotations

import json
import os
import re
import sys
from datetime import date
from typing import Any

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.db import load_predictions_df

API_URL = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")
PRED_CSV = os.environ.get("PRED_CSV", "data/processed/predictions.csv")
METRICS_JSON = os.environ.get("METRICS_JSON", "results/metrics.json")
DRIFT_HTML = os.environ.get("DRIFT_HTML", "results/drift_report.html")
DRIFT_JSON = os.environ.get("DRIFT_JSON", "results/drift_summary.json")
MAX_BATCH_CHUNK = 150
MAX_REVIEW_CHARS = 5000

NMF_TOPIC_LABELS = [
    "Chủ đề #1: Camera & Thiết kế",
    "Chủ đề #2: Lỗi kỹ thuật & Bảo hành",
    "Chủ đề #3: Nhân viên & Phục vụ",
    "Chủ đề #4: Pin & Tốc độ sạc",
    "Chủ đề #5: Chơi game & Hiệu năng",
    "Chủ đề #6: Trải nghiệm ổn định chung",
    "Chủ đề #7: Giá bán & Cấu hình",
    "Chủ đề #8: Cảm biến & Mở khóa",
]


def load_json_safe(path: str) -> dict[str, Any] | None:
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def filter_by_date_range(
    df: pd.DataFrame,
    start_date: date | None,
    end_date: date | None,
) -> pd.DataFrame:
    """Filter DataFrame rows by inclusive [start_date, end_date] on `created_at`."""
    if df.empty or "created_at" not in df.columns or (start_date is None and end_date is None):
        return df
    dt = pd.to_datetime(df["created_at"], errors="coerce", utc=True).dt.tz_localize(None)
    mask = pd.Series(True, index=df.index)
    if start_date is not None:
        mask &= dt.dt.date >= start_date
    if end_date is not None:
        mask &= dt.dt.date <= end_date
    return df[mask]


def prepare_batch_texts(
    df: pd.DataFrame,
    text_col: str,
    max_chars: int = MAX_REVIEW_CHARS,
) -> tuple[list[int], list[str], int]:
    """Sanitize CSV column for `/batch-predict`: drop blank/punctuation-only rows & clamp length."""
    valid_indices: list[int] = []
    valid_texts: list[str] = []
    skipped = 0
    for idx, raw in enumerate(df[text_col].tolist()):
        if pd.isna(raw):
            skipped += 1
            continue
        cleaned = str(raw).strip()[:max_chars]
        # Require at least one alphanumeric / Vietnamese letter or emoji-like non-punctuation char
        if not cleaned or not re.search(r"[\wÀ-ỹ]", cleaned, flags=re.UNICODE):
            skipped += 1
            continue
        valid_indices.append(idx)
        valid_texts.append(cleaned)
    return valid_indices, valid_texts, skipped


def chunk_list(items: list[str], chunk_size: int = MAX_BATCH_CHUNK) -> list[list[str]]:
    step = max(1, min(chunk_size, 200))
    return [items[i : i + step] for i in range(0, len(items), step)]


def compute_nmf_topic_counts(
    df: pd.DataFrame,
    nmf_topics: list[list[str]],
    text_col: str = "text",
) -> pd.DataFrame:
    """Assign each review to matching NMF topics using keyword hits and count by sentiment."""
    if df.empty or not nmf_topics or text_col not in df.columns:
        return pd.DataFrame()

    texts = df[text_col].fillna("").astype(str).str.lower()
    sentiments = df["sentiment"].fillna("unknown").astype(str) if "sentiment" in df.columns else pd.Series(
        ["unknown"] * len(df), index=df.index
    )

    records: list[dict[str, Any]] = []
    for i, keywords in enumerate(nmf_topics):
        label = NMF_TOPIC_LABELS[i] if i < len(NMF_TOPIC_LABELS) else f"Chủ đề #{i + 1}"
        # Match both segmented ("màn_hình") and spaced ("màn hình") forms
        expanded = []
        for kw in keywords:
            kw_norm = str(kw).strip().lower()
            if not kw_norm or len(kw_norm) <= 1:
                continue
            expanded.append(re.escape(kw_norm.replace("_", " ")))
            if "_" in kw_norm:
                expanded.append(re.escape(kw_norm))
        if not expanded:
            continue
        pattern = r"(?:" + "|".join(dict.fromkeys(expanded)) + r")"
        hits = texts.str.contains(pattern, regex=True, na=False)
        hit_sents = sentiments[hits]
        records.append(
            {
                "Chủ đề NMF": label,
                "Từ khóa đặc trưng": ", ".join(keywords),
                "Tổng khớp": int(hits.sum()),
                "tích cực": int((hit_sents == "tích cực").sum()),
                "trung tính": int((hit_sents == "trung tính").sum()),
                "tiêu cực": int((hit_sents == "tiêu cực").sum()),
            }
        )
    return pd.DataFrame(records)


def run_app() -> None:
    import requests
    import streamlit as st
    import streamlit.components.v1 as components

    st.set_page_config(page_title="Phân tích đánh giá khách hàng - Nhóm 13", layout="wide")
    st.title("Hệ thống Phân tích Cảm xúc & Chủ đề Đánh giá Sản phẩm")
    st.caption("Nhóm 13 — Môn Phát triển các hệ thống thông minh | Nguồn dữ liệu: Tiki, Shopee, Google Reviews & UIT-ViSFD")

    @st.cache_data(ttl=30)
    def get_data() -> pd.DataFrame:
        df_loaded = pd.DataFrame()
        try:
            df_loaded = load_predictions_df()
        except Exception:
            df_loaded = pd.DataFrame()

        if df_loaded.empty and os.path.exists(PRED_CSV):
            df_loaded = pd.read_csv(PRED_CSV)
            if "created_at" in df_loaded.columns:
                df_loaded["created_at"] = pd.to_datetime(df_loaded["created_at"], errors="coerce", utc=True)

        if not df_loaded.empty:
            if "content" in df_loaded.columns and "text" not in df_loaded.columns:
                df_loaded["text"] = df_loaded["content"]
            if "product_name" in df_loaded.columns and "product" not in df_loaded.columns:
                df_loaded["product"] = df_loaded["product_name"]
            if "created_at" in df_loaded.columns:
                df_loaded["created_at"] = pd.to_datetime(df_loaded["created_at"], errors="coerce", utc=True).dt.tz_localize(None)
            df_loaded["aspects"] = df_loaded["aspects"].fillna("")
            df_loaded["source"] = df_loaded["source"].fillna("unknown")
            df_loaded["product"] = df_loaded["product"].fillna("Sản phẩm")
        return df_loaded

    # Sidebar health check & filters
    with st.sidebar:
        st.subheader("Trạng thái dịch vụ API")
        try:
            h = requests.get(f"{API_URL}/health", timeout=8)
            if h.ok:
                info = h.json()
                st.success(f"API Online ({info.get('backend')} / {info.get('model_version')})")
            else:
                st.warning(f"API phản hồi mã {h.status_code}")
        except requests.RequestException:
            st.error(f"Chưa kết nối được API tại {API_URL}")
            st.caption("Lưu ý: Nếu dùng Render Free tier, dịch vụ có thể mất 30–50 giây để khởi động lại lần đầu.")

        if st.button("Làm mới dữ liệu", use_container_width=True):
            st.cache_data.clear()

    df = get_data()
    metrics_data = load_json_safe(METRICS_JSON) or {}

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
        [
            "Tổng quan",
            "Theo sản phẩm & nguồn",
            "Chủ đề / Khía cạnh & NMF",
            "Dự đoán trực tiếp",
            "Phân tích hàng loạt (CSV)",
            "Giám sát Data Drift",
        ]
    )

    view = df.copy()
    if not df.empty:
        with st.sidebar:
            st.divider()
            st.subheader("Bộ lọc dữ liệu")
            sources = sorted(df["source"].unique().tolist())
            selected_src = st.multiselect("Nguồn dữ liệu", sources, default=sources)
            if selected_src:
                view = view[view["source"].isin(selected_src)]

            if "created_at" in view.columns and view["created_at"].notna().any():
                min_dt = view["created_at"].dropna().min().date()
                max_dt = view["created_at"].dropna().max().date()
                date_range = st.date_input(
                    "Khoảng thời gian",
                    value=(min_dt, max_dt),
                    min_value=min_dt,
                    max_value=max_dt,
                )
                if isinstance(date_range, tuple) and len(date_range) == 2:
                    view = filter_by_date_range(view, date_range[0], date_range[1])

            sent_opts = ["tích cực", "trung tính", "tiêu cực"]
            selected_sent = st.multiselect("Lọc cảm xúc", sent_opts, default=sent_opts)
            if selected_sent:
                view = view[view["sentiment"].isin(selected_sent)]

            st.caption(f"Đang hiển thị **{len(view):,}** / {len(df):,} đánh giá")

    if df.empty:
        for tab in (tab1, tab2, tab3):
            with tab:
                st.info(
                    "Chưa có dữ liệu dự đoán trong cơ sở dữ liệu hoặc `data/processed/predictions.csv`. "
                    "Hãy chạy `python src/run_experiments.py` để sinh dữ liệu khởi tạo."
                )
    else:
        with tab1:
            c = st.columns(5)
            c[0].metric("Tổng số đánh giá", f"{len(view):,}")
            for idx, sent in enumerate(["tích cực", "trung tính", "tiêu cực"], start=1):
                ratio = (view["sentiment"] == sent).mean() if len(view) else 0.0
                c[idx].metric(sent.capitalize(), f"{ratio:.1%}")
            avg_conf = float(view["confidence"].mean()) if ("confidence" in view.columns and len(view)) else 0.0
            c[4].metric("Độ tin cậy TB", f"{avg_conf:.1%}")

            if view.empty:
                st.warning("Không có đánh giá nào khớp bộ lọc hiện tại.")
            else:
                st.subheader("Phân bố cảm xúc theo nguồn dữ liệu")
                st.bar_chart(pd.crosstab(view["source"], view["sentiment"]))

                if "created_at" in view.columns and view["created_at"].notna().any():
                    st.subheader("Xu hướng cảm xúc theo tuần")
                    trend = (
                        view.dropna(subset=["created_at"])
                        .groupby([pd.Grouper(key="created_at", freq="W"), "sentiment"])
                        .size()
                        .unstack(fill_value=0)
                    )
                    if not trend.empty:
                        st.line_chart(trend)

        with tab2:
            if view.empty:
                st.warning("Không có sản phẩm nào khớp bộ lọc hiện tại.")
            else:
                products = sorted(view["product"].unique().tolist())
                chosen_prod = st.selectbox("Chọn sản phẩm / địa điểm", products)
                sub = view[view["product"] == chosen_prod]
                m1, m2, m3 = st.columns(3)
                m1.metric("Số đánh giá sản phẩm", f"{len(sub):,}")
                m2.metric("Tỉ lệ tích cực", f"{(sub['sentiment'] == 'tích cực').mean():.1%}")
                m3.metric("Tỉ lệ tiêu cực", f"{(sub['sentiment'] == 'tiêu cực').mean():.1%}")

                st.bar_chart(sub["sentiment"].value_counts())

                st.subheader("Đánh giá tiêu cực gần nhất")
                neg = sub[sub["sentiment"] == "tiêu cực"]
                if "created_at" in neg.columns:
                    neg = neg.sort_values("created_at", ascending=False)
                cols_show = [col for col in ["created_at", "source", "text", "aspects", "confidence"] if col in neg.columns]
                st.dataframe(neg[cols_show].head(20), use_container_width=True)

        with tab3:
            st.subheader("1. Phân bố 10 khía cạnh có giám sát theo cảm xúc")
            ex = view.assign(aspect=view["aspects"].str.split("|")).explode("aspect")
            ex = ex[ex["aspect"].str.len() > 0]
            if ex.empty:
                st.info("Chưa có khía cạnh nào được gán trong tập lọc hiện tại.")
            else:
                st.bar_chart(pd.crosstab(ex["aspect"], ex["sentiment"]))

            st.divider()
            st.subheader("2. Khám phá chủ đề không giám sát (NMF — 8 chủ đề từ tập huấn luyện)")
            nmf_topics = metrics_data.get("nmf_topics") or []
            if not nmf_topics:
                st.info("Chưa tìm thấy danh sách `nmf_topics` trong `results/metrics.json`.")
            else:
                nmf_df = compute_nmf_topic_counts(view, nmf_topics, text_col="text")
                if not nmf_df.empty:
                    chart_df = nmf_df.set_index("Chủ đề NMF")[["tích cực", "trung tính", "tiêu cực"]]
                    st.bar_chart(chart_df)
                    st.dataframe(nmf_df, use_container_width=True, hide_index=True)

    with tab4:
        st.subheader("Phân tích đánh giá mới qua Inference API")
        sample_text = "Máy đẹp, pin trâu nhưng giao hàng hơi chậm"
        txt = st.text_area("Nhập nội dung đánh giá tiếng Việt", value=sample_text, height=110)
        col_a, col_b = st.columns([1, 2])
        src_in = col_a.selectbox("Nguồn giả lập", ["tiki", "shopee", "google", "api"])
        prod_in = col_b.text_input("Tên sản phẩm / cửa hàng", value="Đánh giá trực tiếp")

        if st.button("Phân tích", type="primary"):
            if not txt.strip():
                st.warning("Vui lòng nhập nội dung đánh giá trước khi phân tích.")
            else:
                try:
                    resp = requests.post(
                        f"{API_URL}/predict",
                        json={"text": txt, "source": src_in, "product_name": prod_in},
                        timeout=25,
                    )
                    if resp.status_code == 422:
                        st.warning("Đầu vào không hợp lệ (rỗng, chỉ chứa dấu câu hoặc vượt quá 5.000 ký tự).")
                    elif not resp.ok:
                        st.error(f"API trả lỗi HTTP {resp.status_code}: {resp.text}")
                    else:
                        res = resp.json()
                        st.session_state["last_prediction"] = res | {"text": txt}
                        m1, m2, m3 = st.columns(3)
                        m1.metric("Cảm xúc dự đoán", res["sentiment"].capitalize())
                        m2.metric("Độ tin cậy", f"{res['confidence']:.1%}")
                        m3.metric("Độ trễ API", f"{res['latency_ms']:.1f} ms")
                        st.write("**Khía cạnh/Chủ đề phát hiện:** " + (", ".join(res["aspects"]) or "Không xác định"))
                        st.caption(
                            f"Phiên bản mô hình: `{res.get('model_version')}` | ID bản ghi: `{res.get('prediction_id')}`"
                        )
                except requests.RequestException as exc:
                    st.error(f"Không thể gọi API tại `{API_URL}/predict`: {exc}")

        if "last_prediction" in st.session_state:
            last = st.session_state["last_prediction"]
            with st.expander("Góp ý chỉnh nhãn (Feedback Loop cho huấn luyện lại)"):
                corr = st.selectbox("Nhãn cảm xúc đúng theo bạn", ["tích cực", "trung tính", "tiêu cực"])
                note = st.text_input("Ghi chú (tùy chọn)")
                if st.button("Gửi phản hồi nhãn"):
                    try:
                        fb_resp = requests.post(
                            f"{API_URL}/feedback",
                            json={
                                "prediction_id": last.get("prediction_id"),
                                "original_text": last["text"],
                                "predicted_sentiment": last["sentiment"],
                                "corrected_sentiment": corr,
                                "predicted_aspects": last.get("aspects", []),
                                "corrected_aspects": last.get("aspects", []),
                                "note": note,
                            },
                            timeout=15,
                        )
                        if fb_resp.ok:
                            st.success("Đã lưu phản hồi vào cơ sở dữ liệu phục vụ tái huấn luyện.")
                        else:
                            st.error(f"Lỗi lưu phản hồi: HTTP {fb_resp.status_code}")
                    except requests.RequestException as exc:
                        st.error(f"Lỗi kết nối API: {exc}")

    with tab5:
        st.subheader("Phân tích hàng loạt từ tệp CSV (gọi `/batch-predict`)")
        st.caption(
            "Tải lên tệp `.csv` chứa cột đánh giá tiếng Việt. Hệ thống tự động bỏ qua dòng rỗng, "
            "chia lô tối đa 150 dòng/lượt gọi API và xuất tệp CSV kết quả."
        )

        sample_csv = (
            "product_name,text\n"
            "Điện thoại A,\"Máy đẹp, pin trâu nhưng giao hàng hơi chậm\"\n"
            "Tai nghe B,\"Âm thanh rè, dùng 2 ngày đã lỗi kết nối\"\n"
            "Quán Cà Phê C,\"Không gian sạch sẽ, nhân viên nhiệt tình, giá hợp lý\"\n"
        )
        st.download_button(
            "Tải tệp CSV mẫu",
            data=sample_csv.encode("utf-8-sig"),
            file_name="sample_reviews_batch.csv",
            mime="text/csv",
        )

        uploaded = st.file_uploader("Chọn tệp CSV cần phân tích", type=["csv"])
        if uploaded is not None:
            try:
                batch_df = pd.read_csv(uploaded)
            except Exception as exc:
                st.error(f"Không thể đọc tệp CSV: {exc}")
                batch_df = pd.DataFrame()

            if not batch_df.empty:
                st.write(f"Đã tải **{len(batch_df):,}** dòng, {len(batch_df.columns)} cột.")
                default_col = next(
                    (c for c in ["text", "content", "review", "comment"] if c in batch_df.columns),
                    batch_df.columns[0],
                )
                c1, c2 = st.columns(2)
                text_col = c1.selectbox(
                    "Chọn cột chứa nội dung đánh giá",
                    options=list(batch_df.columns),
                    index=list(batch_df.columns).index(default_col),
                )
                batch_src = c2.selectbox("Nguồn dữ liệu batch", ["csv_upload", "tiki", "shopee", "google"])
                st.dataframe(batch_df.head(5), use_container_width=True)

                if st.button("Chạy phân tích hàng loạt", type="primary"):
                    valid_idx, valid_texts, skipped = prepare_batch_texts(batch_df, text_col)
                    if not valid_texts:
                        st.warning("Không có dòng văn bản hợp lệ nào trong cột đã chọn.")
                    else:
                        if skipped > 0:
                            st.info(f"Đã tự động bỏ qua {skipped} dòng rỗng hoặc chỉ chứa dấu câu.")
                        chunks = chunk_list(valid_texts, MAX_BATCH_CHUNK)
                        all_preds: list[dict[str, Any]] = []
                        total_ms = 0.0
                        progress = st.progress(0.0, text="Đang gọi Inference API...")
                        failed_msg = None
                        for i, chunk in enumerate(chunks, start=1):
                            try:
                                r = requests.post(
                                    f"{API_URL}/batch-predict",
                                    json={"texts": chunk, "source": batch_src},
                                    timeout=60,
                                )
                                if not r.ok:
                                    failed_msg = f"Lô {i}/{len(chunks)} thất bại (HTTP {r.status_code}): {r.text}"
                                    break
                                payload = r.json()
                                all_preds.extend(payload.get("results", []))
                                total_ms += float(payload.get("total_latency_ms", 0.0))
                            except requests.RequestException as exc:
                                failed_msg = f"Lỗi kết nối API ở lô {i}/{len(chunks)}: {exc}"
                                break
                            progress.progress(i / len(chunks), text=f"Hoàn thành lô {i}/{len(chunks)}")

                        if failed_msg:
                            st.error(failed_msg)
                        elif len(all_preds) == len(valid_idx):
                            out_df = batch_df.iloc[valid_idx].copy().reset_index(drop=True)
                            out_df["predicted_sentiment"] = [p["sentiment"] for p in all_preds]
                            out_df["confidence"] = [p["confidence"] for p in all_preds]
                            out_df["predicted_aspects"] = ["|".join(p.get("aspects", [])) for p in all_preds]
                            out_df["model_version"] = [p.get("model_version", "") for p in all_preds]
                            st.session_state["batch_result_df"] = out_df
                            st.session_state["batch_total_ms"] = total_ms
                            st.success(
                                f"Phân tích thành công {len(out_df):,} đánh giá trong {total_ms:.1f} ms "
                                f"({total_ms / max(len(out_df), 1):.1f} ms/mẫu)."
                            )

        if "batch_result_df" in st.session_state:
            res_df = st.session_state["batch_result_df"]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Số mẫu đã phân tích", f"{len(res_df):,}")
            m2.metric("Tích cực", f"{(res_df['predicted_sentiment'] == 'tích cực').mean():.1%}")
            m3.metric("Trung tính", f"{(res_df['predicted_sentiment'] == 'trung tính').mean():.1%}")
            m4.metric("Tiêu cực", f"{(res_df['predicted_sentiment'] == 'tiêu cực').mean():.1%}")

            st.bar_chart(res_df["predicted_sentiment"].value_counts())
            st.dataframe(res_df, use_container_width=True)
            st.download_button(
                "Tải kết quả dự đoán (.csv)",
                data=res_df.to_csv(index=False).encode("utf-8-sig"),
                file_name="batch_predictions_result.csv",
                mime="text/csv",
                type="primary",
            )

    with tab6:
        st.subheader("Giám sát dịch chuyển dữ liệu (Evidently Data Drift)")
        drift_summary = load_json_safe(DRIFT_JSON)
        if drift_summary is None:
            st.info(
                "Chưa có tệp tóm tắt drift (`results/drift_summary.json`). "
                "Hãy chạy lệnh `python src/monitor_drift.py` để sinh báo cáo Evidently."
            )
        else:
            level = drift_summary.get("alert_level", "ok")
            msg = drift_summary.get("alert_message", "")
            if level == "critical":
                st.error(msg)
            elif level == "warning":
                st.warning(msg)
            else:
                st.success(msg)

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Mẫu Reference", f"{drift_summary.get('reference_rows', 0):,}")
            k2.metric("Mẫu Current", f"{drift_summary.get('current_rows', 0):,}")
            k3.metric("Tỉ lệ đặc trưng Drift", f"{drift_summary.get('drift_share', 0.0):.0%}")
            k4.metric("Khuyến nghị Retrain", "CÓ" if drift_summary.get("retrain_recommended") else "CHƯA CẦN")
            st.caption(
                f"Nguồn Reference: `{drift_summary.get('reference_source')}` | "
                f"Cập nhật: `{drift_summary.get('generated_at', 'N/A')}`"
            )

            # Column drift table + length stats
            col_drift = drift_summary.get("column_drift") or {}
            if col_drift:
                st.markdown("#### Kiểm định thống kê từng đặc trưng")
                rows = [
                    {
                        "Đặc trưng": col,
                        "Kiểm định": info.get("test"),
                        "Thống kê": info.get("statistic"),
                        "p-value": info.get("p_value"),
                        "Phát hiện Drift": "Có" if info.get("drifted") else "Không",
                    }
                    for col, info in col_drift.items()
                ]
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

            len_stats = drift_summary.get("length_stats") or {}
            if len_stats:
                st.markdown("#### So sánh độ dài đánh giá (Reference vs Current)")
                len_rows = [
                    {
                        "Chỉ số": k,
                        "Ref Mean": v.get("ref_mean"),
                        "Cur Mean": v.get("cur_mean"),
                        "Ref Median": v.get("ref_median"),
                        "Cur Median": v.get("cur_median"),
                        "Ref p95": v.get("ref_p95"),
                        "Cur p95": v.get("cur_p95"),
                        "Biến động Mean (%)": v.get("mean_shift_pct"),
                    }
                    for k, v in len_stats.items()
                ]
                st.dataframe(pd.DataFrame(len_rows), use_container_width=True, hide_index=True)

            weekly = drift_summary.get("weekly_sentiment_trend") or []
            if weekly:
                st.markdown("#### Tỉ lệ cảm xúc dự đoán theo tuần (%)")
                wdf = pd.DataFrame(weekly).set_index("week")
                ratio_cols = [c for c in ["ratio_tích cực", "ratio_trung tính", "ratio_tiêu cực"] if c in wdf.columns]
                if ratio_cols:
                    st.line_chart(wdf[ratio_cols] * 100.0)

        st.divider()
        st.markdown("#### Báo cáo HTML tương tác Evidently")
        if os.path.exists(DRIFT_HTML):
            with open(DRIFT_HTML, encoding="utf-8") as f:
                html_content = f.read()
            st.download_button(
                "Tải báo cáo Evidently HTML",
                data=html_content.encode("utf-8"),
                file_name="drift_report.html",
                mime="text/html",
            )
            components.html(html_content, height=850, scrolling=True)
        else:
            st.info(
                "Chưa có tệp `results/drift_report.html`. "
                "Chạy `python src/monitor_drift.py` để tạo báo cáo HTML chi tiết."
            )


if __name__ == "__main__":
    run_app()
