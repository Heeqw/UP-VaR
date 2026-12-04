"""经典 VaR 基线（P4）。执行方案 4.3、6 节（P4 任务卡）。

每个函数返回与 panel 同 index 的 VaR Series（正数表示亏损），第 t 行只能用 t−1 日及以前的数据。
方法名 → 函数：HS250 → var_hs(window=250)，RM → var_riskmetrics，GARCHt → var_garch_t。
基线与 σ̂ 的选择无关；E6（GARCH 波动率）时 run_experiments 照样调用并把 vol 列标成 garch。
"""
from __future__ import annotations

import pandas as pd
from scipy import stats

from upvar._stub import stub


def _placeholder(panel, alpha) -> pd.Series:
    return stats.norm.ppf(1 - alpha) * panel["sig_ewma"] - panel["mu_zero"]


@stub("P4")
def var_hs(panel, alpha, window=250) -> pd.Series:
    """历史模拟法：过去 window 个收益的经验 α 分位数取负。

    TODO(P4): 实现。占位实现：z_{1−α}·sig_ewma。
    """
    return _placeholder(panel, alpha).rename("var")


@stub("P4")
def var_riskmetrics(panel, alpha) -> pd.Series:
    """RiskMetrics：z_{1−α}·σ̂_EWMA（λ=0.94）。

    TODO(P4): 实现。占位实现：z_{1−α}·sig_ewma。
    """
    return _placeholder(panel, alpha).rename("var")


@stub("P4")
def var_garch_t(panel, alpha) -> pd.Series:
    """GARCH(1,1)-t：用 panel 的 sig_garch 与 nu_garch。

    自查：在 SYN-garch 上给定真实参数时与 var_true 逐位相等。
    TODO(P4): 实现。占位实现：z_{1−α}·sig_ewma。
    """
    return _placeholder(panel, alpha).rename("var")
