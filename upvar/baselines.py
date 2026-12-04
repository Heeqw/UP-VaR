"""经典 VaR 基线（P4）。执行方案 4.3、6 节（P4 任务卡）。

每个函数返回与 panel 同 index 的 VaR Series（正数表示亏损），第 t 行只能用 t−1 日及以前的数据。
方法名 → 函数：HS250 → var_hs(window=250)，RM → var_riskmetrics，GARCHt → var_garch_t。
基线与 σ̂ 的选择无关；E6（GARCH 波动率）时 run_experiments 照样调用并把 vol 列标成 garch。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def _validate_alpha(alpha: float) -> float:
    a = float(alpha)
    if not (0.0 < a < 1.0):
        raise ValueError(f"alpha 必须在 (0, 1) 内，收到 {alpha!r}")
    return a


def var_hs(panel, alpha, window=250) -> pd.Series:
    """历史模拟法：严格使用 t−1 日及以前最近 window 个有效收益的经验 α 分位数取负。

    时间约定：第 t 行仅依赖 r[:t]，保证严格无前视（no look-ahead）。
    """
    a = _validate_alpha(alpha)
    w = int(window)
    if w < 1:
        raise ValueError(f"window 必须 >= 1，收到 {window!r}")

    r_past = panel["r"].astype(float).shift(1)
    q = r_past.rolling(window=w, min_periods=w).quantile(a)
    return (-q).rename("var").astype(float)


def var_riskmetrics(panel, alpha) -> pd.Series:
    """RiskMetrics：z_{1−α}·σ̂_EWMA − μ̂_0（λ=0.94）。"""
    a = _validate_alpha(alpha)
    z = float(stats.norm.ppf(1.0 - a))
    sig = panel["sig_ewma"].astype(float)
    mu = panel["mu_zero"].astype(float)
    return (z * sig - mu).rename("var").astype(float)


def var_garch_t(panel, alpha) -> pd.Series:
    """GARCH(1,1)-t：σ̂_garch · t_ν^{-1}(1−α) · √((ν−2)/ν) − μ̂_0。

    自查：在 SYN-garch 上给定真实参数（sig_garch=sig_true, nu_garch=nu, mu_zero=0）时
    与 var_true 逐位相等。
    """
    a = _validate_alpha(alpha)
    sig = panel["sig_garch"].to_numpy(dtype=float)
    nu = panel["nu_garch"].to_numpy(dtype=float)
    mu = panel["mu_zero"].to_numpy(dtype=float)

    out = np.full(len(panel), np.nan, dtype=float)
    valid = np.isfinite(sig) & np.isfinite(nu) & (nu > 2.0) & np.isfinite(mu)
    if np.any(valid):
        nu_v = nu[valid]
        q_t = stats.t.ppf(1.0 - a, df=nu_v)
        scale = np.sqrt((nu_v - 2.0) / nu_v)
        out[valid] = sig[valid] * q_t * scale - mu[valid]
    return pd.Series(out, index=panel.index, name="var", dtype=float)
