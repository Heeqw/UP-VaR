"""回测检验、DM 检验、无穷 VaR 比例（P4）。执行方案 4.5、6 节（P4 任务卡）。

``evaluate`` 返回的 dict 对应 results/tests/var_tests.csv 的一行（去掉 ticker/set/alpha/method/vol/period，
这几列由 run_experiments 填）。键必须正好是 EVAL_KEYS，顺序无所谓。

约定：b 是 0/1 突破序列；无穷大的 VaR 计入“没有突破”，但 tick loss 与 VaR 统计量只在有限值上算。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from upvar._stub import stub

EVAL_KEYS = [
    "n", "n_breach", "breach_rate", "kupiec_p", "christ_ind_p", "christ_cc_p", "pass_both",
    "avg_var", "med_var", "p95_var", "inf_share", "tick_loss", "max_consec",
    "tl_green", "tl_yellow", "tl_red",
]

_NAN2 = (float("nan"), float("nan"))


@stub("P4")
def kupiec_pof(b, alpha) -> tuple:
    """Kupiec POF 检验，返回 (LR, p)。TODO(P4)。占位实现：(nan, nan)。"""
    return _NAN2


@stub("P4")
def christoffersen_ind(b) -> tuple:
    """Christoffersen 独立性检验，返回 (LR, p)。TODO(P4)。占位实现：(nan, nan)。"""
    return _NAN2


@stub("P4")
def christoffersen_cc(b, alpha) -> tuple:
    """Christoffersen 条件覆盖检验，返回 (LR, p)。TODO(P4)。占位实现：(nan, nan)。"""
    return _NAN2


@stub("P4")
def traffic_light(b, block=250) -> dict:
    """Basel 红绿灯：返回 {'green': int, 'yellow': int, 'red': int}（各区的 block 数）。

    TODO(P4): 实现并确认计数口径。占位实现：全 0。
    """
    return {"green": 0, "yellow": 0, "red": 0}


@stub("P4")
def tick_loss_series(r, var, alpha) -> pd.Series:
    """逐日 tick loss (α − 1{r < −VaR})·(r + VaR)；VaR 为无穷大的日子记 NaN（单独标记，不参与均值）。

    TODO(P4): 实现。占位实现：全 NaN。
    """
    return pd.Series(np.nan, index=getattr(r, "index", None), dtype=float)


@stub("P4")
def dm_test(loss_a, loss_b, hac_lags=5) -> tuple:
    """Diebold-Mariano 检验（Newey-West 方差），返回 (统计量, p)。TODO(P4)。占位实现：(nan, nan)。"""
    return _NAN2


@stub("P4")
def evaluate(r, var, var_is_inf, alpha) -> dict:
    """对一段 (r, var) 计算 var_tests.csv 的全部指标，键为 EVAL_KEYS。

    TODO(P4): 实现各项检验与 pass_both 口径。占位实现：只算描述统计，检验 p 值为 NaN，pass_both=False。
    """
    r = np.asarray(r, float)
    v = np.asarray(var, float)
    with np.errstate(invalid="ignore"):
        b = (r < -v).astype(int)
    n, x = len(r), int(b.sum())
    fin = v[np.isfinite(v)]
    run = best = 0
    for bi in b:
        run = run + 1 if bi else 0
        best = max(best, run)
    q = (lambda p: float(np.quantile(fin, p))) if len(fin) else (lambda p: float("nan"))
    return {
        "n": n, "n_breach": x, "breach_rate": x / n if n else float("nan"),
        "kupiec_p": float("nan"), "christ_ind_p": float("nan"), "christ_cc_p": float("nan"),
        "pass_both": False,
        "avg_var": float(fin.mean()) if len(fin) else float("nan"), "med_var": q(0.5), "p95_var": q(0.95),
        "inf_share": float(np.mean(np.asarray(var_is_inf, bool))) if n else 0.0,
        "tick_loss": float("nan"), "max_consec": best,
        "tl_green": 0, "tl_yellow": 0, "tl_red": 0,
    }
