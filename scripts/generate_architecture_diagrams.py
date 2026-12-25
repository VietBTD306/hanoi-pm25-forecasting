"""Sinh 3 sơ đồ minh họa kiến trúc & cơ chế Attention chuẩn học thuật cho Chương 3 báo cáo HUST:
  1. fig_arch_01_transformer_attention.pdf/.png: Transformer cơ bản & Scaled Dot-Product / Multi-Head Attention
  2. fig_arch_02_patchtst_attention.pdf/.png: PatchTST (RevIN + Patching + Patch-Level Attention + Past-Only Fusion)
  3. fig_arch_03_chronos_attention.pdf/.png: Chronos (Mean Scaling + Quantization + T5 Encoder-Decoder Attention + Sampling)
"""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

FIG_DIR = Path(__file__).resolve().parents[1] / "report" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

HUST_RED = "#B71C1C"
HUST_SLATE = "#1E293B"
HUST_BLUE = "#1D4ED8"
HUST_TEAL = "#0F766E"
HUST_AMBER = "#B45309"
HUST_PURPLE = "#6D28D9"
BG_RED = "#FEF2F2"
BG_BLUE = "#EFF6FF"
BG_TEAL = "#F0FDFA"
BG_AMBER = "#FFFBEB"
BG_GRAY = "#F8FAFC"
BORDER_GRAY = "#94A3B8"


def _box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    fc: str = BG_GRAY,
    ec: str = HUST_SLATE,
    tc: str = HUST_SLATE,
    fs: float = 8.5,
    bold: bool = False,
    lw: float = 1.2,
    rad: float = 0.08,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.04,rounding_size={rad}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=3,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fs,
        fontweight="bold" if bold else "normal",
        color=tc,
        zorder=4,
    )


def _arrow(
    ax: plt.Axes,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: str = HUST_SLATE,
    lw: float = 1.2,
    ls: str = "-",
    rad: float = 0.0,
) -> None:
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>,head_length=5,head_width=3.2",
        color=color,
        linewidth=lw,
        linestyle=ls,
        connectionstyle=f"arc3,rad={rad}",
        zorder=2,
    )
    ax.add_patch(arr)


def _save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def draw_transformer_attention() -> None:
    fig, ax = plt.subplots(figsize=(11.2, 4.6))
    ax.set_xlim(0, 11.2)
    ax.set_ylim(0, 4.6)
    ax.axis("off")

    # Left panel: Transformer Encoder Block
    ax.add_patch(
        FancyBboxPatch((0.15, 0.2), 4.6, 4.15, boxstyle="round,pad=0.06,rounding_size=0.12",
                       facecolor="#FFFFFF", edgecolor=BORDER_GRAY, linestyle="--", linewidth=1.0, zorder=1)
    )
    ax.text(2.45, 4.12, "(a) Khối Transformer Encoder cơ bản", ha="center", va="center",
            fontsize=9.8, fontweight="bold", color=HUST_SLATE)

    _box(ax, 0.75, 0.42, 3.4, 0.52, "Chuỗi đầu vào + Positional Encoding\n(Mỗi bước thời gian t là 1 token, độ dài L)",
         fc=BG_GRAY, ec=HUST_SLATE, fs=7.8)
    _box(ax, 0.75, 1.25, 3.4, 0.62, "Multi-Head Self-Attention\n(Tương tác toàn cục mọi cặp bước t_i, t_j)",
         fc=BG_BLUE, ec=HUST_BLUE, tc=HUST_BLUE, fs=8.2, bold=True)
    _box(ax, 0.75, 2.15, 3.4, 0.42, "Add & LayerNorm (Kết nối tắt)",
         fc=BG_AMBER, ec=HUST_AMBER, tc=HUST_AMBER, fs=8.0)
    _box(ax, 0.75, 2.82, 3.4, 0.48, "Feed-Forward Network (MLP + GELU)",
         fc=BG_TEAL, ec=HUST_TEAL, tc=HUST_TEAL, fs=8.0, bold=True)
    _box(ax, 0.75, 3.52, 3.4, 0.38, "Add & LayerNorm  →  Biểu diễn ngữ cảnh Z",
         fc=BG_AMBER, ec=HUST_AMBER, tc=HUST_AMBER, fs=7.8)

    _arrow(ax, 2.45, 0.94, 2.45, 1.25)
    _arrow(ax, 2.45, 1.87, 2.45, 2.15)
    _arrow(ax, 2.45, 2.57, 2.45, 2.82)
    _arrow(ax, 2.45, 3.30, 2.45, 3.52)
    # Residual skip arrows
    _arrow(ax, 0.75, 1.05, 0.75, 2.36, color=HUST_AMBER, lw=1.0, ls="--", rad=-0.42)
    _arrow(ax, 0.75, 2.66, 0.75, 3.70, color=HUST_AMBER, lw=1.0, ls="--", rad=-0.42)

    # Right panel: Scaled Dot-Product Attention detail
    ax.add_patch(
        FancyBboxPatch((5.15, 0.2), 5.9, 4.15, boxstyle="round,pad=0.06,rounding_size=0.12",
                       facecolor="#FFFFFF", edgecolor=HUST_BLUE, linestyle="--", linewidth=1.1, zorder=1)
    )
    ax.text(8.1, 4.12, "(b) Cơ chế Scaled Dot-Product Attention (một Head)", ha="center", va="center",
            fontsize=9.8, fontweight="bold", color=HUST_BLUE)

    # Q, K, V
    _box(ax, 5.5, 0.48, 1.35, 0.56, "Query (Q)\nZ · W_Q", fc=BG_RED, ec=HUST_RED, tc=HUST_RED, fs=8.0, bold=True)
    _box(ax, 7.35, 0.48, 1.35, 0.56, "Key (K)\nZ · W_K", fc=BG_BLUE, ec=HUST_BLUE, tc=HUST_BLUE, fs=8.0, bold=True)
    _box(ax, 9.25, 0.48, 1.45, 0.56, "Value (V)\nZ · W_V", fc=BG_TEAL, ec=HUST_TEAL, tc=HUST_TEAL, fs=8.0, bold=True)

    _box(ax, 5.75, 1.42, 2.7, 0.52, "Tích vô hướng & Chia chuẩn\nScore = Q · Kᵀ / √d_k   (L × L)",
         fc=BG_GRAY, ec=HUST_SLATE, fs=8.0)
    _box(ax, 5.75, 2.25, 2.7, 0.48, "Softmax theo hàng\nTrọng số chú ý α_ij ∈ [0, 1]",
         fc=BG_RED, ec=HUST_RED, tc=HUST_RED, fs=8.0, bold=True)
    _box(ax, 5.45, 3.05, 5.30, 0.68, "Tổng có trọng số:  Attention(Q,K,V) = Softmax(QKᵀ/√d_k) · V\n→ Ghép M heads (Multi-Head) → Chiếu W_O",
         fc=BG_BLUE, ec=HUST_BLUE, tc=HUST_SLATE, fs=7.5, bold=True)

    _arrow(ax, 6.18, 1.04, 6.65, 1.42, color=HUST_RED)
    _arrow(ax, 8.02, 1.04, 7.55, 1.42, color=HUST_BLUE)
    _arrow(ax, 7.10, 1.94, 7.10, 2.25)
    _arrow(ax, 7.10, 2.73, 7.65, 3.10, color=HUST_RED)
    _arrow(ax, 9.97, 1.04, 9.45, 3.10, color=HUST_TEAL)

    # Connector from left MHA to right zoom-in
    _arrow(ax, 4.15, 1.56, 5.15, 2.10, color=HUST_BLUE, lw=1.3, ls=":")

    _save(fig, "fig_arch_01_transformer_attention")


def draw_patchtst_attention() -> None:
    fig, ax = plt.subplots(figsize=(11.4, 4.8))
    ax.set_xlim(0, 11.4)
    ax.set_ylim(0, 4.8)
    ax.axis("off")

    ax.text(5.7, 4.55, "Kiến trúc PatchTST & Cơ chế Patch-Level Attention (Áp dụng cho PM2.5: L = 168h → H = 24h)",
            ha="center", va="center", fontsize=10.0, fontweight="bold", color=HUST_SLATE)

    # Top main branch: PM2.5 Patching
    ax.add_patch(
        FancyBboxPatch((0.15, 1.75), 11.1, 2.55, boxstyle="round,pad=0.05,rounding_size=0.12",
                       facecolor="#FFFFFF", edgecolor=HUST_BLUE, linestyle="--", linewidth=1.0, zorder=1)
    )
    ax.text(0.35, 4.10, "Nhánh chính: Chuỗi mục tiêu PM2.5 (168 giờ quá khứ)", ha="left", va="center",
            fontsize=8.3, fontweight="bold", color=HUST_BLUE)

    # Mini time series sketch box
    _box(ax, 0.32, 2.25, 1.65, 1.35, "Chuỗi PM2.5\nY_{t-167:t}\n(L = 168h)\n\n+ RevIN Norm",
         fc=BG_GRAY, ec=HUST_SLATE, fs=7.8, bold=True)

    # Patching step
    _box(ax, 2.22, 2.15, 2.20, 1.55, "Cắt đoạn trượt (Patching)\nP = 16h, Stride S = 8h\n\n[Patch 1] [Patch 2] ... [Patch 20]\n→ N_p = 20 cụm sóng cục bộ",
         fc=BG_AMBER, ec=HUST_AMBER, tc=HUST_AMBER, fs=6.9, bold=True)

    # Patch Embedding + Patch Attention
    _box(ax, 4.66, 2.05, 2.92, 1.75, "Patch Embedding + PosEnc\n↓\nTransformer Encoder (2 tầng, 4 heads)\nPatch-Level Self-Attention\nMa trận chỉ 20 × 20 (giảm >70×)\nHọc tương tác giữa các cụm sóng 16h",
         fc=BG_BLUE, ec=HUST_BLUE, tc=HUST_BLUE, fs=6.9, bold=True)

    # Linear Head + Fusion + RevIN^-1
    _box(ax, 7.82, 2.25, 1.58, 1.35, "Flatten +\nLinear Head\n(20×64 → 24)",
         fc=BG_TEAL, ec=HUST_TEAL, tc=HUST_TEAL, fs=7.5, bold=True)

    _box(ax, 9.68, 2.25, 1.42, 1.35, "RevIN⁻¹\n(Giải chuẩn)\n↓\nDự báo 24h\nŶ_{t+1:t+24}",
         fc=BG_RED, ec=HUST_RED, tc=HUST_RED, fs=7.5, bold=True)

    _arrow(ax, 1.97, 2.92, 2.22, 2.92)
    _arrow(ax, 4.42, 2.92, 4.66, 2.92)
    _arrow(ax, 7.58, 2.92, 7.82, 2.92)
    _arrow(ax, 9.40, 2.92, 9.68, 2.92)

    # Bottom branch: Past-only covariates fusion
    ax.add_patch(
        FancyBboxPatch((0.15, 0.22), 11.1, 1.25, boxstyle="round,pad=0.05,rounding_size=0.12",
                       facecolor=BG_TEAL, edgecolor=HUST_TEAL, linestyle="--", linewidth=1.0, zorder=1)
    )
    ax.text(0.35, 1.28, "Nhánh bổ trợ: Biến ngoại sinh quá khứ (Past-Only Covariates: BLH, gió u/v, NO2, CO, độ ẩm, Fourier)",
            ha="left", va="center", fontsize=8.0, fontweight="bold", color=HUST_TEAL)

    _box(ax, 0.32, 0.38, 3.9, 0.68, "Trích tóm tắt nhân quả X_{1:t}: giá trị tại mốc t\nvà trung bình 24h gần nhất (30 kênh ngoại sinh)",
         fc="#FFFFFF", ec=HUST_TEAL, tc=HUST_SLATE, fs=7.6)
    _box(ax, 4.70, 0.38, 2.80, 0.68, "Covariate MLP Encoder\nLinear → GELU → Dropout → 24h",
         fc="#FFFFFF", ec=HUST_TEAL, tc=HUST_TEAL, fs=7.6, bold=True)
    _box(ax, 7.85, 0.38, 1.55, 0.68, "Cộng trọng số\n(+ 0,25 · Δy_cov)",
         fc="#FFFFFF", ec=HUST_RED, tc=HUST_RED, fs=7.6, bold=True)

    _arrow(ax, 4.22, 0.72, 4.70, 0.72, color=HUST_TEAL)
    _arrow(ax, 7.50, 0.72, 7.85, 0.72, color=HUST_TEAL)
    _arrow(ax, 8.62, 1.06, 8.62, 2.25, color=HUST_RED, lw=1.4)

    _save(fig, "fig_arch_02_patchtst_attention")


def draw_chronos_attention() -> None:
    fig, ax = plt.subplots(figsize=(11.4, 4.9))
    ax.set_xlim(0, 11.4)
    ax.set_ylim(0, 4.9)
    ax.axis("off")

    ax.text(5.7, 4.65, "Cơ chế Biểu diễn Token & Encoder–Decoder Attention của Chronos (Zero-Shot Foundation Model)",
            ha="center", va="center", fontsize=9.9, fontweight="bold", color=HUST_SLATE)

    # Stage 1: Tokenization
    ax.add_patch(
        FancyBboxPatch((0.15, 0.30), 3.35, 4.05, boxstyle="round,pad=0.05,rounding_size=0.12",
                       facecolor=BG_AMBER, edgecolor=HUST_AMBER, linestyle="--", linewidth=1.0, zorder=1)
    )
    ax.text(1.82, 4.12, "1. Token hóa Chuỗi Số thực", ha="center", va="center",
            fontsize=8.8, fontweight="bold", color=HUST_AMBER)

    _box(ax, 0.35, 3.12, 2.95, 0.72, "Chuỗi đơn biến PM2.5\ny_{t-167:t} ∈ ℝ¹⁶⁸ (không dùng X)",
         fc="#FFFFFF", ec=HUST_SLATE, fs=7.8)
    _box(ax, 0.35, 2.02, 2.95, 0.78, "Mean Scaling (nhân quả)\ns = mean(|y_i|),  ỹ_i = y_i / s",
         fc="#FFFFFF", ec=HUST_AMBER, tc=HUST_AMBER, fs=7.8, bold=True)
    _box(ax, 0.35, 0.55, 2.95, 1.15, "Lượng tử hóa (Quantization)\nChia [-15, 15] thành B = 4.096 bin\nỹ_i → Token ID ∈ {1..4096}\n(Biến chuỗi số thành \"câu văn\")",
         fc="#FFFFFF", ec=HUST_RED, tc=HUST_RED, fs=7.6, bold=True)

    _arrow(ax, 1.82, 3.12, 1.82, 2.80)
    _arrow(ax, 1.82, 2.02, 1.82, 1.70)

    # Stage 2: T5 Encoder-Decoder Attention
    ax.add_patch(
        FancyBboxPatch((3.80, 0.30), 4.25, 4.05, boxstyle="round,pad=0.05,rounding_size=0.12",
                       facecolor=BG_BLUE, edgecolor=HUST_BLUE, linestyle="--", linewidth=1.0, zorder=1)
    )
    ax.text(5.92, 4.12, "2. Kiến trúc Ngôn ngữ T5 (Pre-trained)", ha="center", va="center",
            fontsize=8.8, fontweight="bold", color=HUST_BLUE)

    _box(ax, 4.02, 2.80, 3.80, 1.02, "T5 Encoder\nBidirectional Self-Attention\nMã hóa toàn bộ 168 token quá khứ\nthành bộ nhớ ngữ cảnh H_enc",
         fc="#FFFFFF", ec=HUST_BLUE, tc=HUST_BLUE, fs=7.6, bold=True)

    _box(ax, 4.02, 1.38, 3.80, 1.10, "T5 Decoder (Tự hồi quy từng bước h)\n1) Causal Masked Self-Attention (chỉ nhìn ≤ h-1)\n2) Cross-Attention (truy vấn H_enc từ Encoder)",
         fc="#FFFFFF", ec=HUST_PURPLE, tc=HUST_PURPLE, fs=7.5, bold=True)

    _box(ax, 4.02, 0.48, 3.80, 0.65, "Linear + Softmax (4.096 lớp từ vựng)\nHọc bằng Cross-Entropy Loss → p_θ(z_{t+h})",
         fc=BG_RED, ec=HUST_RED, tc=HUST_RED, fs=7.5, bold=True)

    _arrow(ax, 3.30, 1.12, 4.02, 3.25, color=HUST_SLATE, rad=-0.15)
    _arrow(ax, 5.92, 2.80, 5.92, 2.48, color=HUST_BLUE)
    _arrow(ax, 5.92, 1.38, 5.92, 1.13, color=HUST_PURPLE)

    # Stage 3: Probabilistic Sampling & Unscaling
    ax.add_patch(
        FancyBboxPatch((8.35, 0.30), 2.90, 4.05, boxstyle="round,pad=0.05,rounding_size=0.12",
                       facecolor=BG_TEAL, edgecolor=HUST_TEAL, linestyle="--", linewidth=1.0, zorder=1)
    )
    ax.text(9.80, 4.12, "3. Lấy mẫu Xác suất", ha="center", va="center",
            fontsize=8.8, fontweight="bold", color=HUST_TEAL)

    _box(ax, 8.55, 2.85, 2.50, 0.95, "Lấy mẫu tự hồi quy\nS = 20 quỹ đạo token\ntừ phân phối p_θ(z_{t+h})",
         fc="#FFFFFF", ec=HUST_TEAL, tc=HUST_TEAL, fs=7.6, bold=True)
    _box(ax, 8.55, 1.65, 2.50, 0.88, "Giải lượng tử hóa d(k)\n& Nhân ngược thang s:\nŶ^(r) = s · c_k",
         fc="#FFFFFF", ec=HUST_SLATE, fs=7.6)
    _box(ax, 8.55, 0.50, 2.50, 0.85, "Dự báo điểm: Median (P50)\nKhoảng tin cậy: [P10, P90]\n(Zero-Shot, không cần fit)",
         fc=BG_RED, ec=HUST_RED, tc=HUST_RED, fs=7.5, bold=True)

    _arrow(ax, 7.82, 0.80, 8.55, 3.30, color=HUST_RED, rad=0.06)
    _arrow(ax, 9.80, 2.85, 9.80, 2.53, color=HUST_TEAL)
    _arrow(ax, 9.80, 1.65, 9.80, 1.35, color=HUST_TEAL)

    _save(fig, "fig_arch_03_chronos_attention")


if __name__ == "__main__":
    draw_transformer_attention()
    draw_patchtst_attention()
    draw_chronos_attention()
    print(f"Đã xuất 3 sơ đồ kiến trúc vào: {FIG_DIR}")
