"""Streamlit Dashboard trực quan hóa Dự báo PM2.5 Hà Nội trước 24 giờ (Ensemble LightGBM + PatchTST)."""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pm25_hanoi.config import EXPERIMENTS_DIR
from pm25_hanoi.serving.predictor import HanoiPM25ServingEngine

st.set_page_config(
    page_title="Dự báo PM2.5 Hà Nội 24h",
    page_icon="🌫️",
    layout="wide",
)


@st.cache_resource(show_spinner="Đang nạp dữ liệu Track A & mô hình dự báo...")
def load_engine() -> HanoiPM25ServingEngine:
    return HanoiPM25ServingEngine()


engine = load_engine()

st.title("🌫️ Hệ thống Dự báo Bụi mịn PM2.5 Hà Nội trước 24 Giờ")
st.caption("Mô hình Ensemble LightGBM + PatchTST (Past-Only Covariates, Strict Temporal Split, 8.736 gốc Test)")

# Cảnh báo nhẹ nếu người dùng chưa copy file checkpoint từ Google Drive về checkpoints/
if not (engine.ckpt_dir / "patchtst_seed42.pt").exists() or not (engine.ckpt_dir / "lightgbm_seed42.joblib").exists():
    st.warning(
        f"Chưa thấy đủ checkpoint tại `{engine.ckpt_dir}`. "
        "Hãy tải `patchtst_seed42.pt`, `lightgbm_seed42.joblib` và `ensemble_weights.json` từ Google Drive "
        "(`MyDrive/pm25_hanoi_colab/artifacts/checkpoints/`) đặt vào thư mục `checkpoints/` rồi bấm Rerun để bật chế độ Ensemble/PatchTST/LightGBM."
    )

with st.sidebar:
    st.header("Cấu hình Dự báo")
    model_name = st.selectbox("Chọn mô hình", options=engine.available_models, index=0)

    highlights = engine.get_highlight_origins()
    preset_labels = ["Tùy chọn ngày/giờ trên tập Test"] + [h["label"] for h in highlights]
    preset_choice = st.selectbox("Tình huống tiêu biểu", options=preset_labels, index=1)

    if preset_choice == preset_labels[0]:
        te = engine.bundle.test_origins
        min_d, max_d = te.min().date(), te.max().date()
        picked_date = st.date_input("Ngày phát dự báo", value=max_d, min_value=min_d, max_value=max_d)
        picked_hour = st.slider("Giờ phát dự báo (0–23h)", min_value=0, max_value=23, value=18)
        origin_str = f"{picked_date} {picked_hour:02d}:00:00"
    else:
        origin_str = next(h["origin_time"] for h in highlights if h["label"] == preset_choice)

    show_actual = st.checkbox("Hiển thị đường thực đo (đối chiếu hậu kiểm)", value=True)
    st.divider()
    st.markdown(f"**Trọng số Ensemble:** `{engine.ensemble_weights}`")

res = engine.predict_at_origin(origin_time=origin_str, model_name=model_name)
summary = res["summary"]
peak_aqi = summary["peak_aqi"]

c1, c2, c3, c4 = st.columns(4)
c1.metric("PM2.5 hiện tại (t)", f"{summary['current_pm25']:.1f} µg/m³")
c2.metric("Đỉnh dự báo 24h tới", f"{summary['peak_pm25']:.1f} µg/m³", delta=f"t+{summary['peak_horizon_h']}h")
c3.metric("Mức cảnh báo cao nhất", peak_aqi["level"])
c4.metric("MAE 24h (hậu kiểm)", f"{summary['mae_24h']:.2f} µg/m³" if summary["mae_24h"] is not None else "N/A")

if summary["alert_unhealthy"]:
    st.error(f"⚠️ CẢNH BÁO Ô NHIỄM NGƯỠNG XẤU (≥ 55.4 µg/m³) vào lúc {summary['peak_timestamp']}: {peak_aqi['advice']}")
else:
    st.info(f"ℹ️ Khuyến nghị sức khỏe ({peak_aqi['level']}): {peak_aqi['advice']}")

# Vẽ đồ thị 48h lịch sử + 24h dự báo + dải [P10-P90]
df_hist = pd.DataFrame(res["history_48h"])
df_hist["timestamp"] = pd.to_datetime(df_hist["timestamp"])
df_fc = pd.DataFrame(res["forecast_24h"])
df_fc["timestamp"] = pd.to_datetime(df_fc["timestamp"])

fig, ax = plt.subplots(figsize=(12, 4.4))
ax.plot(df_hist["timestamp"], df_hist["pm2_5"], color="#334155", linewidth=1.8, label="Lịch sử 48h gần nhất")
ax.plot(df_fc["timestamp"], df_fc["pred"], color="#1D4ED8", linewidth=2.2, marker="o", markersize=3.5, label=f"Dự báo 24h ({res['model_used']})")

if df_fc["q10"].notna().all() and df_fc["q90"].notna().all():
    ax.fill_between(df_fc["timestamp"], df_fc["q10"], df_fc["q90"], color="#3B82F6", alpha=0.18, label="Khoảng tin cậy [P10–P90]")

if show_actual and df_fc["actual"].notna().all():
    ax.plot(df_fc["timestamp"], df_fc["actual"], color="#0F766E", linestyle="--", linewidth=1.6, label="Thực đo 24h (hậu kiểm)")

ax.axvline(pd.Timestamp(res["origin_time"]), color="#64748B", linestyle=":", linewidth=1.2, label="Mốc phát dự báo (t)")
ax.axhline(55.4, color="#DC2626", linestyle="--", linewidth=1.1, alpha=0.8, label="Ngưỡng Xấu US-EPA (55.4 µg/m³)")
ax.set_ylabel("PM2.5 (µg/m³)")
ax.set_xlabel("Thời gian")
ax.set_title(f"Dự báo PM2.5 Hà Nội 24h từ mốc {res['origin_time']} — Mô hình: {res['model_used']}")
ax.grid(True, linestyle="--", alpha=0.4)
ax.legend(loc="upper left", ncol=3, fontsize=8.5)
fig.tight_layout()
st.pyplot(fig)

with st.expander("Xem bảng chi tiết dự báo từng giờ (t+1h → t+24h)"):
    st.dataframe(df_fc[["horizon_h", "timestamp", "pred", "q10", "q90", "actual", "aqi_level"]], use_container_width=True)

# Hiển thị Leaderboard thực nghiệm nếu có
st.subheader("Bảng Xếp hạng Thực nghiệm (Past-Only Benchmark)")
for lb_path in [
    EXPERIMENTS_DIR / "colab_artifacts" / "leaderboard_live_stride1.csv",
    EXPERIMENTS_DIR / "results" / "past_only_h24" / "leaderboard.csv",
]:
    if lb_path.exists():
        st.caption(f"Nguồn: `{lb_path.relative_to(PROJECT_ROOT)}`")
        st.dataframe(pd.read_csv(lb_path), use_container_width=True)
        break
