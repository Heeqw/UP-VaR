"""均值与波动率预测（P3）。执行方案 2.1、6 节（P3 任务卡）。

时间约定（4.1 节）：第 t 个位置的预测只能用 r[:t]，即严格早于第 t 日的收益。
输入 r 是对数收益 Series（第一个元素通常是 NaN），输出与 r 同 index。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from upvar._stub import stub

VOL_COLS = ["sig", "nu"]


@stub("P3")
def mean_forecast(r, kind, window=500) -> pd.Series:
    """均值预测 μ̂_t。kind ∈ {'zero', 'ar1'}；ar1 用过去 window 个收益滚动估计。

    TODO(P3): 实现 ar1。占位实现：两种都返回全 0。
    """
    if kind not in ("zero", "ar1"):
        raise ValueError(f"未知均值模型 {kind!r}")
    return pd.Series(0.0, index=r.index, name=f"mu_{kind}")


@stub("P3")
def vol_forecast(r, kind, lam=0.94, refit_every=20) -> pd.DataFrame:
    """波动率预测。kind ∈ {'ewma', 'garch'}。

    返回 DataFrame，列 VOL_COLS = ['sig', 'nu']：sig 是 σ̂_t；nu 是 GARCH-t 的自由度，EWMA 时为 NaN。
    EWMA：λ=lam，初值用前 30 个收益的方差。GARCH(1,1)-t：arch 库，每 refit_every 天重估。

    TODO(P3): 实现。占位实现：sig = 过去收益的扩展窗口标准差（至少 30 个），garch 的 nu 固定为 8。
    """
    if kind not in ("ewma", "garch"):
        raise ValueError(f"未知波动率模型 {kind!r}")
    sig = r.expanding(min_periods=30).std().shift(1)
    nu = pd.Series(np.nan if kind == "ewma" else 8.0, index=r.index)
    return pd.DataFrame({"sig": sig, "nu": nu}, index=r.index)[VOL_COLS]
