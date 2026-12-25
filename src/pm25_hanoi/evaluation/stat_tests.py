"""Kiểm định ý nghĩa thống kê Diebold-Mariano (HLN + Newey-West HAC) & Holm-Bonferroni."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class DMTestResult:
    dm_stat: float
    p_value: float
    mean_loss_diff: float
    better_model: str


def diebold_mariano_test(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    horizon: int = 1,
    loss: str = "mae",
    model_a_name: str = "Model_A",
    model_b_name: str = "Model_B",
) -> DMTestResult:
    """
    Kiểm định Diebold-Mariano (1995) với hiệu chỉnh mẫu nhỏ Harvey-Leybourne-Newbold (1997)
    và ước lượng phương sai Newey-West (Bartlett kernel, lag = horizon - 1) cho sai số đa bước.

    d_t = L(e_A, t) - L(e_B, t):
      - dm_stat < 0 => Model A có loss thấp hơn (tốt hơn) Model B.
      - dm_stat > 0 => Model B có loss thấp hơn (tốt hơn) Model A.
    """
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    pa = np.asarray(pred_a, dtype=np.float64).ravel()
    pb = np.asarray(pred_b, dtype=np.float64).ravel()
    mask = np.isfinite(yt) & np.isfinite(pa) & np.isfinite(pb)
    ea = yt[mask] - pa[mask]
    eb = yt[mask] - pb[mask]
    n = len(ea)
    if n < max(10, horizon + 2):
        return DMTestResult(np.nan, np.nan, np.nan, "insufficient_samples")

    if loss == "mse":
        d = ea ** 2 - eb ** 2
    elif loss == "mae":
        d = np.abs(ea) - np.abs(eb)
    else:
        raise ValueError("loss chỉ hỗ trợ 'mae' hoặc 'mse'.")

    d_mean = float(np.mean(d))
    d_centered = d - d_mean

    # Newey-West HAC variance với Bartlett kernel, max_lag = horizon - 1
    max_lag = max(0, int(horizon) - 1)
    gamma_0 = float(np.dot(d_centered, d_centered) / n)
    var_hac = gamma_0
    for lag in range(1, max_lag + 1):
        weight = 1.0 - lag / (max_lag + 1)
        gamma_k = float(np.dot(d_centered[lag:], d_centered[:-lag]) / n)
        var_hac += 2.0 * weight * gamma_k

    var_mean = var_hac / n
    if var_mean <= 1e-18:
        return DMTestResult(0.0, 1.0, d_mean, "tie")

    dm_raw = d_mean / np.sqrt(var_mean)
    # Harvey-Leybourne-Newbold (1997) finite-sample adjustment
    h = max(1, int(horizon))
    hln_factor = np.sqrt((n + 1.0 - 2.0 * h + (h * (h - 1.0)) / n) / n)
    dm_hln = float(dm_raw * hln_factor)
    p_val = float(2.0 * stats.t.sf(np.abs(dm_hln), df=n - 1))

    better = model_a_name if d_mean < 0 else (model_b_name if d_mean > 0 else "tie")
    return DMTestResult(dm_stat=dm_hln, p_value=p_val, mean_loss_diff=d_mean, better_model=better)


def holm_bonferroni_correction(p_values: list[float]) -> list[float]:
    """Hiệu chỉnh p-value cho so sánh cặp đa mô hình (FWER control)."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: (np.isnan(x[1]), x[1]))
    adjusted = [np.nan] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        if np.isnan(p):
            adjusted[orig_idx] = np.nan
            continue
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adjusted[orig_idx] = running_max
    return adjusted


def adf_kpss_stationarity_test(
    series: np.ndarray,
    name: str = "series",
    alpha: float = 0.05,
    kpss_regression: str = "c",
) -> dict[str, object]:
    """
    Chạy đồng thời kiểm định ADF (H0: có nghiệm đơn vị / không dừng)
    và KPSS (H0: chuỗi dừng) để phân loại chính xác 4 trạng thái dừng.
    """
    import warnings
    from statsmodels.tsa.stattools import adfuller, kpss

    s = np.asarray(series, dtype=np.float64)
    s = s[np.isfinite(s)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        adf_stat, adf_p, adf_lags, adf_nobs, adf_crit, _ = adfuller(s, autolag="AIC")
        kpss_stat, kpss_p, kpss_lags, kpss_crit = kpss(s, regression=kpss_regression, nlags="auto")

    adf_reject = bool(adf_p < alpha)
    kpss_reject = bool(kpss_p < alpha)
    if adf_reject and not kpss_reject:
        verdict = "Stationary"
    elif not adf_reject and kpss_reject:
        verdict = "Non-stationary (Unit Root)"
    elif adf_reject and kpss_reject:
        verdict = "Difference/Trend-Stationary (Conflicting)"
    else:
        verdict = "Inconclusive (Low Power)"

    return {
        "series": name,
        "n_obs": int(len(s)),
        "adf_stat": float(adf_stat),
        "adf_pvalue": float(adf_p),
        "adf_lags": int(adf_lags),
        "adf_crit_5pct": float(adf_crit["5%"]),
        "kpss_stat": float(kpss_stat),
        "kpss_pvalue": float(kpss_p),
        "kpss_lags": int(kpss_lags),
        "kpss_crit_5pct": float(kpss_crit["5%"]),
        "verdict": verdict,
    }


def ljung_box_diagnostics(
    series: np.ndarray,
    lags: tuple[int, ...] = (6, 12, 24, 48),
) -> list[dict[str, float | int]]:
    """Kiểm định Ljung-Box Q(m) cho tương quan chuỗi ở nhiều bậc trễ."""
    from statsmodels.stats.diagnostic import acorr_ljungbox

    s = np.asarray(series, dtype=np.float64)
    s = s[np.isfinite(s)]
    valid_lags = [lag for lag in lags if lag < len(s) - 2]
    if not valid_lags:
        return []
    df_lb = acorr_ljungbox(s, lags=valid_lags, return_df=True)
    out: list[dict[str, float | int]] = []
    for lag in valid_lags:
        out.append(
            {
                "lag": int(lag),
                "lb_stat": float(df_lb.loc[lag, "lb_stat"]),
                "lb_pvalue": float(df_lb.loc[lag, "lb_pvalue"]),
            }
        )
    return out


def granger_causality_summary(
    y: np.ndarray,
    x: np.ndarray,
    x_name: str,
    lags: tuple[int, ...] = (1, 6, 12, 24),
    diff_order: int = 1,
) -> list[dict[str, object]]:
    """
    Kiểm định Granger Causality (H0: quá khứ X không giúp dự báo Y).
    Mặc định lấy sai phân bậc 1 để đảm bảo điều kiện dừng trước khi hồi quy.
    """
    import warnings
    from statsmodels.tsa.stattools import grangercausalitytests

    ya = np.asarray(y, dtype=np.float64)
    xa = np.asarray(x, dtype=np.float64)
    mask = np.isfinite(ya) & np.isfinite(xa)
    ya, xa = ya[mask], xa[mask]
    if diff_order > 0:
        ya = np.diff(ya, n=diff_order)
        xa = np.diff(xa, n=diff_order)

    data = np.column_stack([ya, xa])
    max_lag = max(lags)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = grangercausalitytests(data, maxlag=max_lag)

    rows: list[dict[str, object]] = []
    for lag in lags:
        f_stat, p_val, df_denom, df_num = res[lag][0]["ssr_ftest"]
        rows.append(
            {
                "covariate": x_name,
                "lag": int(lag),
                "f_stat": float(f_stat),
                "p_value": float(p_val),
                "df_num": int(df_num),
                "df_denom": int(df_denom),
                "significant_5pct": bool(p_val < 0.05),
            }
        )
    return rows


def residual_diagnostics(
    residuals: np.ndarray,
    model_name: str = "model",
    lags: tuple[int, ...] = (6, 12, 24, 48),
    shapiro_max_n: int = 5000,
    seed: int = 42,
) -> dict[str, object]:
    """Chẩn đoán phần dư hậu mô hình: thống kê mô tả, Ljung-Box, Jarque-Bera và Shapiro-Wilk."""
    e = np.asarray(residuals, dtype=np.float64).ravel()
    e = e[np.isfinite(e)]
    n = len(e)
    jb_stat, jb_p = stats.jarque_bera(e)

    if n <= shapiro_max_n:
        sw_sample = e
    else:
        rng = np.random.default_rng(seed)
        sw_sample = rng.choice(e, size=shapiro_max_n, replace=False)
    sw_stat, sw_p = stats.shapiro(sw_sample)

    lb_rows = ljung_box_diagnostics(e, lags=lags)
    lb_dict = {f"lb_stat_lag{r['lag']}": r["lb_stat"] for r in lb_rows}
    lb_p_dict = {f"lb_p_lag{r['lag']}": r["lb_pvalue"] for r in lb_rows}

    return {
        "model": model_name,
        "n_residuals": int(n),
        "mean": float(np.mean(e)),
        "std": float(np.std(e, ddof=1)),
        "skewness": float(stats.skew(e)),
        "excess_kurtosis": float(stats.kurtosis(e)),
        "jb_stat": float(jb_stat),
        "jb_pvalue": float(jb_p),
        "shapiro_stat": float(sw_stat),
        "shapiro_pvalue": float(sw_p),
        "shapiro_n": int(len(sw_sample)),
        **lb_dict,
        **lb_p_dict,
    }
