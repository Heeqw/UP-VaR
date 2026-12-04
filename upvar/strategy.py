"""仓位控制（P5，可选，E7）。执行方案 2.5 节。

仓位 w_t = min(w_max, κ/VaR_t)，风险预算 κ = z_{1−α}·σ_target。
这样设定后，按 RM 的 VaR 控制仓位在数学上就等于按波动率调仓。
w[t] 只能用第 t 行的预测量（4.1 节）。结果格式见 io.SCHEMAS['strategy']（暂定）。
"""
from __future__ import annotations

import pandas as pd

from upvar._stub import stub


@stub("P5")
def kappa_from_sigma_target(alpha, sigma_target) -> float:
    """κ = z_{1−α}·σ_target。TODO(P5)。"""
    raise NotImplementedError


@stub("P5")
def weights_from_var(var, kappa, w_max=1.0) -> pd.Series:
    """w_t = min(w_max, κ/VaR_t)；VaR 为 inf 时仓位为 0，NaN 时为 NaN。TODO(P5)。"""
    raise NotImplementedError


@stub("P5")
def backtest(panel, var, alpha, cfg, cost_bps=0.0) -> pd.DataFrame:
    """返回列 [date, w, R, cost, net]：net_t = w_t·R_t − cost_bps·1e-4·|w_t − w_{t−1}|。TODO(P5)。"""
    raise NotImplementedError


@stub("P5")
def perf(net, periods_per_year=252) -> dict:
    """年化收益、年化波动、Sharpe、最大回撤、换手。TODO(P5)。"""
    raise NotImplementedError
