"""Nhóm 3 — Time Series Transformers (PyTorch): iTransformer (ICLR 2024) & PatchTST (ICLR 2023)."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from pm25_hanoi.features.pipeline import LeakFreeFeatureStore, SplitBundle
from pm25_hanoi.models.base import BaseForecaster, ForecastOutput


def _set_torch_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class _RevIN(nn.Module):
    """Reversible Instance Normalization (Kim et al., ICLR 2022) chống distribution shift giữa các mùa."""

    def __init__(self, num_features: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(1, 1, num_features))
        self.beta = nn.Parameter(torch.zeros(1, 1, num_features))

    def normalize(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # x: (B, L, C)
        mean = x.mean(dim=1, keepdim=True)
        var = x.var(dim=1, keepdim=True, unbiased=False)
        stdev = torch.sqrt(var + self.eps)
        x_norm = (x - mean) / stdev
        return x_norm * self.gamma + self.beta, mean, stdev

    def denormalize_target(
        self, y_norm: torch.Tensor, mean: torch.Tensor, stdev: torch.Tensor, target_idx: int = 0
    ) -> torch.Tensor:
        # y_norm: (B, H)
        g = self.gamma[:, 0, target_idx : target_idx + 1]
        b = self.beta[:, 0, target_idx : target_idx + 1]
        m = mean[:, 0, target_idx : target_idx + 1]
        s = stdev[:, 0, target_idx : target_idx + 1]
        return ((y_norm - b) / (g + 1e-8)) * s + m


class _ITransformerNet(nn.Module):
    """
    iTransformer (Liu et al., ICLR 2024):
    - Đảo trục biểu diễn: mỗi biến (variate) trong tập past-only covariates là một token biểu diễn chuỗi L=168h.
    - Multi-Head Self-Attention học tương tác chéo giữa biến mục tiêu PM2.5 và toàn bộ biến khí tượng/khí phụ trợ quá khứ.
    - Token mục tiêu (kênh 0) được chiếu thẳng sang chân trời dự báo H=24h.
    """

    def __init__(
        self,
        lookback: int,
        num_vars: int,
        horizon: int,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.revin = _RevIN(num_vars)
        self.variate_embed = nn.Sequential(
            nn.Linear(lookback, d_model),
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.head = nn.Linear(d_model, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, C), với kênh 0 là pm2_5
        x_norm, mean, stdev = self.revin.normalize(x)
        # Đảo trục (B, L, C) -> (B, C, L) để mỗi biến thành một token
        tokens = self.variate_embed(x_norm.transpose(1, 2))  # (B, C, D)
        encoded = self.encoder(tokens)  # (B, C, D)
        y_norm = self.head(encoded[:, 0, :])  # (B, H) từ token pm2_5
        return self.revin.denormalize_target(y_norm, mean, stdev, target_idx=0)


class _PatchTSTNet(nn.Module):
    """
    PatchTST (Nie et al., ICLR 2023):
    - Chia chuỗi PM2.5 quá khứ độ dài L=168h thành các đoạn cục bộ (patches) độ dài P=16, bước trượt S=8 (N_p=20).
    - Chuẩn hóa RevIN + Positional Encoding + Multi-Head Self-Attention trên trục patch thời gian.
    - Kết hợp nhánh tóm tắt past-only covariates (từ các biến khí tượng & khí phụ trợ quá khứ) qua Linear Gated Fusion.
    """

    def __init__(
        self,
        lookback: int,
        num_vars: int,
        horizon: int,
        patch_len: int = 16,
        stride: int = 8,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.1,
        cov_weight: float = 0.25,
    ) -> None:
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.cov_weight = float(cov_weight)
        self.num_patches = (lookback - patch_len) // stride + 1
        self.revin = _RevIN(1)

        self.patch_embed = nn.Linear(patch_len, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches, d_model) * 0.02)
        self.dropout = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.temporal_head = nn.Linear(self.num_patches * d_model, horizon)

        # Nhánh mã hóa nhẹ thông tin past-only covariates (24h gần nhất + tổng hợp 168h)
        self.cov_dim = max(0, num_vars - 1)
        if self.cov_dim > 0:
            self.cov_head = nn.Sequential(
                nn.Linear(self.cov_dim * 2, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, horizon),
            )
        else:
            self.cov_head = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, C)
        y_seq = x[:, :, 0:1]  # (B, L, 1)
        y_norm, mean, stdev = self.revin.normalize(y_seq)
        # Unfold thành patches: (B, N_p, P)
        patches = y_norm.squeeze(-1).unfold(dimension=1, size=self.patch_len, step=self.stride)
        tokens = self.dropout(self.patch_embed(patches) + self.pos_embed)
        enc = self.encoder(tokens)  # (B, N_p, D)
        y_hat_norm = self.temporal_head(enc.reshape(enc.size(0), -1))

        if self.cov_head is not None and self.cov_weight > 0.0 and x.size(2) > 1:
            covs = x[:, :, 1:]  # (B, L, C-1)
            cov_last = covs[:, -1, :]
            cov_mean24 = covs[:, -24:, :].mean(dim=1)
            cov_feat = torch.cat([cov_last, cov_mean24], dim=-1)
            y_hat_norm = y_hat_norm + self.cov_weight * self.cov_head(cov_feat)

        return self.revin.denormalize_target(y_hat_norm, mean, stdev, target_idx=0)


class _BaseTorchTransformerForecaster(BaseForecaster):
    """Lớp nền huấn luyện chuẩn hóa cho các kiến trúc Transformer chuỗi thời gian trên SplitBundle."""

    family = "transformer"
    supports_quantiles = False
    supports_known_future = False

    def __init__(
        self,
        horizon: int = 24,
        lookback: int = 168,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.1,
        epochs: int = 18,
        batch_size: int = 128,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        patience: int = 4,
        train_stride: int = 1,
        seed: int = 42,
        **kwargs: Any,
    ) -> None:
        super().__init__(horizon=horizon, seed=seed, **kwargs)
        self.lookback = int(lookback)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_layers = int(n_layers)
        self.dropout = float(dropout)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.patience = int(patience)
        self.train_stride = int(train_stride)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._net: nn.Module | None = None
        self._train_time_s: float = 0.0
        self._history: list[dict[str, float]] = []
        self._target_mean: float = 0.0
        self._target_std: float = 1.0

    def _build_net(self, num_vars: int) -> nn.Module:
        raise NotImplementedError

    def _prepare_xy(
        self, bundle: SplitBundle, origins: pd.DatetimeIndex
    ) -> tuple[np.ndarray, np.ndarray]:
        x_3d = LeakFreeFeatureStore.extract_3d_windows(
            bundle.seq_frame_scaled, origins, lookback=self.lookback
        )
        # Đặt kênh 0 là pm2_5 chuẩn hóa theo target_scaler_mean/std để RevIN khôi phục đúng thang vật lý
        y_raw = bundle.y_targets.loc[origins].to_numpy(dtype=np.float32)
        y_scaled = (y_raw - self._target_mean) / self._target_std
        # Kênh 0 trong seq_frame_scaled là pm2_5 đã scale bằng RobustScaler;
        # thay kênh 0 bằng pm2_5 chuẩn hóa z-score (chỉ fit trên Train) để RevIN khớp tuyệt đối với y_scaled
        pm25_all = bundle.imputed_df["pm2_5"].to_numpy(dtype=np.float32)
        pm25_z = (pm25_all - self._target_mean) / self._target_std
        pos = bundle.seq_frame_scaled.index.get_indexer(origins)
        offsets = np.arange(-(self.lookback - 1), 1, dtype=np.int64)
        x_3d[:, :, 0] = pm25_z[pos[:, None] + offsets[None, :]]
        return x_3d, y_scaled

    def fit(
        self,
        bundle: SplitBundle,
        train_origins: pd.DatetimeIndex,
        val_origins: pd.DatetimeIndex | None = None,
    ) -> _BaseTorchTransformerForecaster:
        _set_torch_seed(self.seed)
        t0 = time.perf_counter()
        self._target_mean = float(bundle.target_scaler_mean)
        self._target_std = float(bundle.target_scaler_std) or 1.0

        tr_used = train_origins[:: self.train_stride]
        x_tr, y_tr = self._prepare_xy(bundle, tr_used)
        num_vars = x_tr.shape[2]

        self._net = self._build_net(num_vars=num_vars).to(self.device)
        optimizer = torch.optim.AdamW(self._net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.epochs)
        criterion = nn.SmoothL1Loss(beta=0.5)

        tr_loader = DataLoader(
            TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr)),
            batch_size=self.batch_size,
            shuffle=True,
        )

        val_loader = None
        if val_origins is not None and len(val_origins) > 0:
            x_va, y_va = self._prepare_xy(bundle, val_origins[::2])
            val_loader = DataLoader(
                TensorDataset(torch.from_numpy(x_va), torch.from_numpy(y_va)),
                batch_size=self.batch_size * 2,
                shuffle=False,
            )

        best_val = math.inf
        best_state: dict[str, torch.Tensor] | None = None
        wait = 0
        self._history = []

        for epoch in range(1, self.epochs + 1):
            self._net.train()
            tr_losses = []
            for xb, yb in tr_loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                optimizer.zero_grad()
                pred = self._net(xb)
                loss = criterion(pred, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self._net.parameters(), max_norm=1.0)
                optimizer.step()
                tr_losses.append(float(loss.item()))
            scheduler.step()
            mean_tr = float(np.mean(tr_losses))

            mean_va = mean_tr
            if val_loader is not None:
                self._net.eval()
                va_losses = []
                with torch.no_grad():
                    for xb, yb in val_loader:
                        xb, yb = xb.to(self.device), yb.to(self.device)
                        va_losses.append(float(criterion(self._net(xb), yb).item()))
                mean_va = float(np.mean(va_losses))

            self._history.append({"epoch": epoch, "train_loss": mean_tr, "val_loss": mean_va})
            if mean_va < best_val - 1e-4:
                best_val = mean_va
                best_state = {k: v.detach().cpu().clone() for k, v in self._net.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= self.patience:
                    break

        if best_state is not None:
            self._net.load_state_dict(best_state)
        self._train_time_s = time.perf_counter() - t0
        return self

    def predict(self, bundle: SplitBundle, origins: pd.DatetimeIndex) -> ForecastOutput:
        if self._net is None:
            raise RuntimeError("Phải gọi fit() trước predict().")

        t0 = time.perf_counter()
        x_te, _ = self._prepare_xy(bundle, origins)
        self._net.eval()
        preds_list: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(x_te), self.batch_size * 2):
                xb = torch.from_numpy(x_te[start : start + self.batch_size * 2]).to(self.device)
                out_z = self._net(xb).cpu().numpy()
                preds_list.append(out_z * self._target_std + self._target_mean)

        preds = np.clip(np.vstack(preds_list).astype(np.float64), 0.0, None)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(origins))
        return ForecastOutput(
            origins=origins,
            y_pred=preds,
            train_time_s=self._train_time_s,
            infer_latency_ms=elapsed_ms,
            metadata={"epochs_run": len(self._history), "device": str(self.device)},
        )


class ITransformerForecaster(_BaseTorchTransformerForecaster):
    """Wrapper iTransformer (ICLR 2024) cho bài toán dự báo PM2.5 đa biến Past-Only Covariates."""

    name = "itransformer"

    def _build_net(self, num_vars: int) -> nn.Module:
        return _ITransformerNet(
            lookback=self.lookback,
            num_vars=num_vars,
            horizon=self.horizon,
            d_model=self.d_model,
            n_heads=self.n_heads,
            n_layers=self.n_layers,
            dropout=self.dropout,
        )


class PatchTSTForecaster(_BaseTorchTransformerForecaster):
    """Wrapper PatchTST (ICLR 2023) cho bài toán dự báo PM2.5 Past-Only Covariates."""

    name = "patchtst"

    def __init__(self, patch_len: int = 16, stride: int = 8, cov_weight: float = 0.25, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.patch_len = int(patch_len)
        self.stride = int(stride)
        self.cov_weight = float(cov_weight)

    def _build_net(self, num_vars: int) -> nn.Module:
        return _PatchTSTNet(
            lookback=self.lookback,
            num_vars=num_vars,
            horizon=self.horizon,
            patch_len=self.patch_len,
            stride=self.stride,
            d_model=self.d_model,
            n_heads=self.n_heads,
            n_layers=self.n_layers,
            dropout=self.dropout,
            cov_weight=self.cov_weight,
        )
