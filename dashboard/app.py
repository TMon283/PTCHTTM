"""Streamlit Dashboard for Customer Review Sentiment & Topic Analysis Platform.

Core baseline dashboard (50% milestone — fully runnable end-to-end with API & SQLite/CSV).
TODO (Vũ Thu Trang - Thành viên phụ trách Dashboard & Giám sát):
  - Bổ sung chức năng upload file CSV gọi /batch-predict và tải kết quả về
  - Bổ sung biểu đồ khám phá chủ đề NMF và lọc nâng cao theo khoảng thời gian
  - Nhúng tab hiển thị báo cáo Evidently Data Drift HTML sau khi hoàn thiện src/monitor_drift.py
  - Triển khai bản public lên Streamlit Community Cloud và chụp ảnh đưa vào báo cáo cuối kỳ
"""
from __future__ import annotations

import os
import sys

import pandas as pd
import requests
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.db import load_predictions_df

API_URL = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")
PRED_CSV = os.environ.get("PRED_CSV", "data/processed/predictions.csv")

st.set_page_config(page_title="Phân tích đánh giá khách hàng - Nhóm 13", layout="wide")
st.title("Hệ thống Phân tích Cảm xúc & Chủ đề Đánh giá Sản phẩm")
st.caption("Nhóm 13 — Môn Phát triển các hệ thống thông minh | Nguồn dữ liệu: Tiki, Shopee, Google Reviews & UIT-ViSFD")


@st.cache_data(ttl=30)
def get_data() -> pd.DataFrame:
    df = pd.DataFrame()
    try:
        df = load_predictions_df()
    except Exception:
        df = pd.DataFrame()

    if df.empty and os.path.exists(PRED_CSV):
        df = pd.read_csv(PRED_CSV)
        if "created_at" in df.columns:
            df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce")

    if not df.empty:
        if "content" in df.columns and "text" not in df.columns:
            df["text"] = df["content"]
        if "product_name" in df.columns and "product" not in df.columns:
            df["product"] = df["product_name"]
        df["aspects"] = df["aspects"].fillna("")
        df["source"] = df["source"].fillna("unknown")
        df["product"] = df["product"].fillna("Sản phẩm")
    return df


# Sidebar health check & source filter
with st.sidebar:
    st.subheader("Trạng thái dịch vụ API")
    try:
        h = requests.get(f"{API_URL}/health", timeout=3)
        if h.ok:
            info = h.json()
            st.success(f"API Online ({info.get('backend')} / {info.get('model_version')})")
        else:
            st.warning(f"API phản hồi mã {h.status_code}")
    except requests.RequestException:
        st.error(f"Không kết nối được API tại {API_URL}")

    if st.button("Làm mới dữ liệu"):
        st.cache_data.clear()

df = get_data()

tab1, tab2, tab3, tab4 = st.tabs(
    ["Tổng quan", "Theo sản phẩm & nguồn", "Chủ đề / Khía cạnh", "Dự đoán trực tiếp"]
)

if df.empty:
    for tab in (tab1, tab2, tab3):
        with tab:
            st.info(
                "Chưa có dữ liệu dự đoán trong cơ sở dữ liệu hoặc `data/processed/predictions.csv`. "
                "Hãy chạy `python src/run_experiments.py` để sinh dữ liệu khởi tạo."
            )
else:
    sources = sorted(df["source"].unique().tolist())
    selected_src = st.sidebar.multiselect("Lọc theo nguồn dữ liệu", sources, default=sources)
    view = df[df["source"].isin(selected_src)] if selected_src else df

    with tab1:
        c = st.columns(4)
        c[0].metric("Tổng số đánh giá", f"{len(view):,}")
        for idx, sent in enumerate(["tích cực", "trung tính", "tiêu cực"], start=1):
            ratio = (view["sentiment"] == sent).mean() if len(view) else 0.0
            c[idx].metric(sent.capitalize(), f"{ratio:.1%}")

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
        products = sorted(view["product"].unique().tolist())
        chosen_prod = st.selectbox("Chọn sản phẩm / địa điểm", products)
        sub = view[view["product"] == chosen_prod]
        st.bar_chart(sub["sentiment"].value_counts())
        st.subheader("Đánh giá tiêu cực gần nhất")
        neg = sub[sub["sentiment"] == "tiêu cực"].sort_values("created_at", ascending=False)
        cols_show = [col for col in ["created_at", "source", "text", "aspects", "confidence"] if col in neg.columns]
        st.dataframe(neg[cols_show].head(20), use_container_width=True)

    with tab3:
        ex = view.assign(aspect=view["aspects"].str.split("|")).explode("aspect")
        ex = ex[ex["aspect"].str.len() > 0]
        if ex.empty:
            st.info("Chưa có khía cạnh nào được gán trong tập lọc hiện tại.")
        else:
            st.subheader("Số đánh giá theo từng khía cạnh và cảm xúc")
            st.bar_chart(pd.crosstab(ex["aspect"], ex["sentiment"]))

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
                    timeout=10,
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
                    st.caption(f"Phiên bản mô hình: `{res.get('model_version')}` | ID bản ghi: `{res.get('prediction_id')}`")
            except requests.RequestException as exc:
                st.error(f"Không thể gọi API tại `{API_URL}/predict`: {exc}")

    # Feedback loop form (saves corrected labels to DB for future retraining)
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
                        timeout=10,
                    )
                    if fb_resp.ok:
                        st.success("Đã lưu phản hồi vào cơ sở dữ liệu phục vụ tái huấn luyện.")
                    else:
                        st.error(f"Lỗi lưu phản hồi: HTTP {fb_resp.status_code}")
                except requests.RequestException as exc:
                    st.error(f"Lỗi kết nối API: {exc}")
