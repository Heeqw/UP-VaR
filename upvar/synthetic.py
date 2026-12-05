"""带真实答案的合成数据（P2，第 2 天交付）。执行方案 4.2、5.2 节。

输出格式 = ``panel_syn``（见 upvar/io.py）：真实数据 panel 的 9 列，外加
``sig_true`` 和 ``var_true_0.05 / var_true_0.025 / var_true_0.01``。

真实 VaR：VaR_t = σ_t · t_ν^{-1}(1−α) · √((ν−2)/ν)。

推导：收益写成 r_t = σ_t·z_t，z_t 是**单位方差**的 t_ν（即标准 t 乘以 √((ν−2)/ν)），
所以 σ_t 就是条件标准差。评分用的分数是 S_t = −r_t/σ_t（μ̂=0），它等于 −z_t。
t 分布对称，故 S_t 的 (1−α) 分位数 = t_ν^{-1}(1−α)·√((ν−2)/ν)，于是
P(r_t < −VaR_t) = P(z_t < −VaR_t/σ_t) = P(z_t < −t_ν^{-1}(1−α)√((ν−2)/ν)) = α，
即突破率恰为 α，这正是“带标准答案”的含义。

产出的文件放在 ``data/panel/SYN-garch.csv``、``data/panel/SYN-crisis.csv``。
文件不存在时，run_experiments 会调用本函数现场生成：
SYN-garch → crisis=False，SYN-crisis → crisis=True，seed 取 config 的 seed（crisis 版 +1），T 取 config 的 syn.T。

**危机版（crisis=True）的构造。** 取样本正中间 10% 的天数（T=2500 时是第 1125–1374 天），
把这个窗口内的 GARCH 常数项从 ω 放大到 ``crisis_omega_mult``·ω，其余参数不变。
由于 GARCH 的长期方差是 ω/(1−a−b)，窗口内的条件方差会向 25 倍收敛，σ_t 约放大 5 倍；
窗口结束后按 b=0.90 自然衰减（半衰期约 6.6 天）。放大 ω 而不是直接放大 r，
保证 r_t = σ_t·z_t 的关系在窗口内外都成立，``sig_true`` 与 ``var_true_*`` 始终是真值。

时间轴用工作日（``pd.bdate_range``，从 2018-01-01 起连续 T 天），与开发集“2018–2019 预热、
2020 起评估”的约定对齐；预测列（mu_*、sig_*、nu_garch）调用 P3 的 forecasters，
P3 交付后自动变成真实预测，因此在线方法在合成数据上经历和真实数据相同的预热过程。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from upvar.forecasters import mean_forecast, vol_forecast
from upvar.io import DEFAULT_ALPHAS, var_true_col

__all__ = ["garch_t_panel", "CRISIS_WINDOW", "CRISIS_OMEGA_MULT", "SYNTHETIC_START"]

SYNTHETIC_START = "2018-01-01"
"""真实数据起点，保证合成 panel 与开发集的时间约定一致。"""

_FALLBACK_START = "1678-01-01"
"""超长序列（T 超过 pandas 的 bdate_range 容量，约 6.3 万工作日）时退回到日历日，
并用 pandas 可表示的最早年份附近作为起点。仅用于 10 万天级别的突破率自查。"""

CRISIS_WINDOW = (0.45, 0.55)
"""危机窗口的位置：样本的 [45%, 55%)，T=2500 时是第 1125–1374 天。"""

CRISIS_OMEGA_MULT = 25.0
"""危机窗口内 ω 的倍数；σ 约放大 √25 = 5 倍。"""

_VAR_FLOOR = 1e-18


def _simulate_garch_t(T, omega, a, b, nu, seed, crisis):
    """返回 (r, sig_true)。r[0] 为 NaN。"""
    if T < 2:
        raise ValueError(f"T 必须 >= 2，收到 {T}")
    if omega <= 0.0:
        raise ValueError(f"omega 必须为正，收到 {omega}")
    if a < 0.0 or b < 0.0:
        raise ValueError(f"a、b 必须非负，收到 a={a}, b={b}")
    if a + b >= 1.0:
        raise ValueError(f"GARCH 需要 a + b < 1 才平稳，收到 a+b={a + b}")
    if nu <= 2.0:
        raise ValueError(f"t 分布自由度必须 > 2，收到 {nu}")

    rng = np.random.default_rng(seed)
    z = rng.standard_t(df=nu, size=T) * np.sqrt((nu - 2.0) / nu)

    omega_t = np.full(T, float(omega))
    if crisis:
        lo = int(round(CRISIS_WINDOW[0] * T))
        hi = max(lo + 1, int(round(CRISIS_WINDOW[1] * T)))
        omega_t[lo:hi] = float(omega) * CRISIS_OMEGA_MULT

    sig2 = np.empty(T, dtype=float)
    sig2[0] = omega / (1.0 - a - b)
    r = np.full(T, np.nan, dtype=float)
    for t in range(1, T):
        prev_r2 = 0.0 if t == 1 else r[t - 1] * r[t - 1]
        sig2[t] = max(omega_t[t] + a * prev_r2 + b * sig2[t - 1], _VAR_FLOOR)
        r[t] = np.sqrt(sig2[t]) * z[t]

    return r, np.sqrt(sig2)


def _make_dates(T: int) -> pd.DatetimeIndex:
    """T 个工作日的日期轴；超出 pandas 工作日范围时退回日历日 + 更早的起点。"""
    try:
        return pd.bdate_range(SYNTHETIC_START, periods=T)
    except (OverflowError, pd.errors.OutOfBoundsDatetime):
        return pd.date_range(_FALLBACK_START, periods=T, freq="D")


def garch_t_panel(T=2500, omega=1e-6, a=0.08, b=0.90, nu=5, seed=0, crisis=False) -> pd.DataFrame:
    """生成 T 天的 GARCH(1,1)-t 合成 panel。crisis=True 时中间一段波动率放大。

    参数
    ----
    T      : 天数（含第一行没有前一日价格的空行）
    omega, a, b : GARCH(1,1) 参数，要求 a+b<1；长期方差 omega/(1-a-b)
    nu     : t 分布自由度（>2），z 已标准化为单位方差
    seed   : 随机种子
    crisis : True 时把中间 10% 窗口的 omega 放大 CRISIS_OMEGA_MULT 倍

    返回
    ----
    列顺序为 panel_syn：date, price, r, R, mu_zero, mu_ar1, sig_ewma, sig_garch, nu_garch,
    sig_true, var_true_0.05, var_true_0.025, var_true_0.01。
    第一行 r、R 为 NaN；price 从 100 起按 exp(累积对数收益) 递推。

    日期轴默认是 2018-01-01 起的 T 个工作日。T 超过 pandas 的 bdate_range 容量
    （约 6.3 万个工作日）时自动退回日历日（见 ``_make_dates``），此时日期只作占位，
    不影响任何数值——长序列仅用于突破率自查。
    """
    r, sig_true = _simulate_garch_t(T, omega, a, b, float(nu), seed, bool(crisis))

    dates = _make_dates(T)
    price = 100.0 * np.exp(np.nancumsum(r))
    r_s = pd.Series(r)
    vol_e = vol_forecast(r_s, "ewma")
    vol_g = vol_forecast(r_s, "garch")

    df = pd.DataFrame({
        "date": dates,
        "price": price,
        "r": r,
        "R": np.expm1(r),
        "mu_zero": mean_forecast(r_s, "zero").to_numpy(),
        "mu_ar1": mean_forecast(r_s, "ar1").to_numpy(),
        "sig_ewma": vol_e["sig"].to_numpy(),
        "sig_garch": vol_g["sig"].to_numpy(),
        "nu_garch": vol_g["nu"].to_numpy(),
        "sig_true": sig_true,
    })

    scale = np.sqrt((float(nu) - 2.0) / float(nu))
    for alpha in DEFAULT_ALPHAS:
        df[var_true_col(alpha)] = sig_true * stats.t.ppf(1.0 - alpha, df=float(nu)) * scale
    return df
