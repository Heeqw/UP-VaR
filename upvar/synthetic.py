"""带真实答案的合成数据（P2，第 2 天交付）。执行方案 4.2、5.2 节。

输出格式 = ``panel_syn``（见 upvar/io.py）：真实数据 panel 的 9 列，外加
``sig_true`` 和 ``var_true_0.05 / var_true_0.025 / var_true_0.01``。

真实 VaR：VaR_t = σ_t · t_ν^{-1}(1−α) · √((ν−2)/ν)。

产出的文件放在 ``data/panel/SYN-garch.csv``、``data/panel/SYN-crisis.csv``。
文件不存在时，run_experiments 会调用本函数现场生成：
SYN-garch → crisis=False，SYN-crisis → crisis=True，seed 取 config 的 seed（crisis 版 +1），T 取 config 的 syn.T。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from upvar._stub import stub
from upvar.forecasters import mean_forecast, vol_forecast
from upvar.io import DEFAULT_ALPHAS, var_true_col


@stub("P2")
def garch_t_panel(T=2500, omega=1e-6, a=0.08, b=0.90, nu=5, seed=0, crisis=False) -> pd.DataFrame:
    """生成 T 天的 GARCH(1,1)-t 合成 panel。crisis=True 时中间一段波动率放大。

    TODO(P2): 换成真正的 GARCH(1,1)-t 模拟（omega, a, b, nu, crisis 都要生效）。
    占位实现：i.i.d. 正态收益、波动率恒为 1%，忽略 omega/a/b/nu/crisis。
    预测列（mu_*、sig_*、nu_garch）调用 P3 的 forecasters，P3 交付后自动变成真实预测。
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2018-01-01", periods=T)
    sig_true = np.full(T, 0.01)
    r = rng.standard_normal(T) * sig_true
    r[0] = np.nan                                   # 第一行没有前一天价格
    price = 100.0 * np.exp(np.nancumsum(r))
    r_s = pd.Series(r)
    vol_e = vol_forecast(r_s, "ewma")
    vol_g = vol_forecast(r_s, "garch")
    df = pd.DataFrame({
        "date": dates, "price": price, "r": r, "R": np.expm1(r),
        "mu_zero": mean_forecast(r_s, "zero").to_numpy(),
        "mu_ar1": mean_forecast(r_s, "ar1").to_numpy(),
        "sig_ewma": vol_e["sig"].to_numpy(),
        "sig_garch": vol_g["sig"].to_numpy(),
        "nu_garch": vol_g["nu"].to_numpy(),
        "sig_true": sig_true,
    })
    for alpha in DEFAULT_ALPHAS:
        df[var_true_col(alpha)] = sig_true * stats.norm.ppf(1 - alpha)
    return df
