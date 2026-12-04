"""半衰期机制分析（P2，E5）。执行方案 2.3、6 节。

输出 results/mech/halflife.csv，列：
``ticker, alpha, method, event_date, jump, halflife_theory, halflife_empirical``。
其中 ticker/alpha/method 由 run_experiments 填，本模块只负责后四列。
"""
from __future__ import annotations

import pandas as pd

from upvar._stub import stub

EMPIRICAL_COLS = ["event_date", "jump", "halflife_empirical"]


@stub("P2")
def halflife_theory(alpha_eff, beta) -> float:
    """理论半衰期 ln2 / (alpha_eff · beta)。

    TODO(P2): 实现，并在 docstring 里写清楚 beta 取的是哪个量（run_experiments 目前传入
    UP 的初始押注比例 0.5·(1/α_eff − 1/(1−α_eff))，见 scripts/run_experiments.py 的 E5）。
    占位实现：返回 NaN。
    """
    return float("nan")


@stub("P2")
def halflife_empirical(var_series, breach_series) -> pd.DataFrame:
    """每次突破后，VaR 超额部分回落一半所需的天数。

    输入：同一 (ticker, alpha, method) 的 var 与 breach，index 为日期（DatetimeIndex）。
    输出：每次突破一行，列为 EMPIRICAL_COLS = [event_date, jump, halflife_empirical]；
    样本结束前没回落一半的记为 inf。

    TODO(P2): 实现。占位实现：返回空表。
    """
    return pd.DataFrame({"event_date": pd.Series(dtype="datetime64[ns]"),
                         "jump": pd.Series(dtype=float),
                         "halflife_empirical": pd.Series(dtype=float)})[EMPIRICAL_COLS]
