"""仓位控制（P5，可选，E7）。执行方案 2.5 节。

仓位 w_t = min(w_max, κ/VaR_t)，风险预算 κ = z_{1−α}·σ_target。
这样设定后，按 RM 的 VaR 控制仓位在数学上就等于按波动率调仓：VaR_t = z_{1−α}·σ̂_t ⇒ w_t = σ_target/σ̂_t。
w[t] 只能用第 t 行的预测量（4.1 节）。结果格式见 io.SCHEMAS['strategy']。

约定：
* σ_target = ``warmup_median``：预热期（test_start 之前）里 ``sig_ewma`` 的中位数，只用预热期数据，
  所有方法共用同一个 κ，因此不同方法的差别只来自 VaR 本身；
* VaR = +inf → 仓位 0（不肯报 VaR 就不持仓）；VaR 为 NaN → 仓位 NaN（还没有预测，当天不交易，不计收益）；
  VaR ≤ 0（预测分位数是盈利）→ 风险预算不起作用，仓位取 w_max；
* ``strategy.delta`` 是不交易带：目标仓位与昨日仓位相差不超过 delta 时保持昨日仓位（delta=0 即每天调仓）；
* 换仓成本 cost_t = cost_bps·1e-4·|w_t − w_{t−1}|，第一天从空仓（w=0）建仓。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

_EPS = 1e-12


def sigma_target_from_panel(panel: pd.DataFrame, cfg: dict) -> float:
    """σ_target。目前只支持 config 的 ``warmup_median``（预热期 sig_ewma 的中位数）或直接给数字。"""
    spec = cfg["strategy"].get("sigma_target", "warmup_median")
    if isinstance(spec, (int, float)):
        return float(spec)
    if spec != "warmup_median":
        raise ValueError(f"不认识的 strategy.sigma_target: {spec!r}")
    warm = panel.loc[pd.to_datetime(panel["date"]) < pd.Timestamp(cfg["test_start"]), "sig_ewma"]
    warm = warm.to_numpy(float)
    warm = warm[np.isfinite(warm)]
    if warm.size == 0:
        raise ValueError("预热期没有 sig_ewma，无法确定 σ_target")
    return float(np.median(warm))


def kappa_from_sigma_target(alpha, sigma_target) -> float:
    """κ = z_{1−α}·σ_target。"""
    if not 0.0 < float(alpha) < 1.0:
        raise ValueError(f"alpha 必须在 (0,1) 内，得到 {alpha}")
    if not float(sigma_target) > 0.0:
        raise ValueError(f"sigma_target 必须为正，得到 {sigma_target}")
    return float(norm.ppf(1.0 - float(alpha)) * float(sigma_target))


def weights_from_var(var, kappa, w_max=1.0) -> pd.Series:
    """w_t = min(w_max, κ/VaR_t)；VaR 为 +inf 时仓位为 0，NaN 时为 NaN，VaR ≤ 0 时为 w_max。"""
    s = pd.Series(var, dtype=float) if not isinstance(var, pd.Series) else var.astype(float)
    v = s.to_numpy(float)
    w = np.full(v.shape, np.nan)
    finite_pos = np.isfinite(v) & (v > _EPS)
    w[finite_pos] = np.minimum(w_max, kappa / v[finite_pos])
    w[np.isfinite(v) & (v <= _EPS)] = w_max
    w[np.isposinf(v)] = 0.0
    w[np.isneginf(v)] = w_max          # −inf VaR：预测分位数是无穷大的盈利，风险预算不起作用
    return pd.Series(w, index=s.index, name="w")


def _apply_band(target: np.ndarray, delta: float) -> np.ndarray:
    """不交易带：|target − w_prev| ≤ delta 时保持 w_prev。NaN 的日子不交易，也不改变 w_prev。"""
    if delta <= 0:
        return target
    out = target.copy()
    prev = 0.0
    for i, x in enumerate(target):
        if np.isnan(x):
            continue
        if abs(x - prev) <= delta:
            out[i] = prev
        prev = out[i]
    return out


def backtest(panel, var, alpha, cfg, cost_bps=0.0) -> pd.DataFrame:
    """返回列 [date, w, R, cost, net]：net_t = w_t·R_t − cost_bps·1e-4·|w_t − w_{t−1}|。

    只保留 R 非空的行（第一行没有收益）。w 为 NaN 的日子 cost、net 也为 NaN，且不改变“昨日仓位”。
    """
    st = cfg["strategy"]
    var = pd.Series(np.asarray(var, dtype=float), index=panel.index)
    kappa = kappa_from_sigma_target(alpha, sigma_target_from_panel(panel, cfg))
    target = weights_from_var(var, kappa, w_max=float(st.get("w_max", 1.0))).to_numpy(float)
    w = _apply_band(target, float(st.get("delta", 0.0) or 0.0))

    # 昨日仓位：上一个有仓位的交易日的 w；从空仓开始
    w_prev = pd.Series(w).ffill().shift(1).fillna(0.0).to_numpy(float)
    turnover = np.abs(w - w_prev)
    R = panel["R"].to_numpy(float)
    cost = float(cost_bps) * 1e-4 * turnover
    net = w * R - cost

    out = pd.DataFrame({"date": pd.to_datetime(panel["date"]).to_numpy(), "w": w, "R": R,
                        "cost": cost, "net": net})
    return out[np.isfinite(R)].reset_index(drop=True)


def _max_drawdown(net: np.ndarray) -> float:
    wealth = np.cumprod(1.0 + net)
    peak = np.maximum.accumulate(np.concatenate([[1.0], wealth]))[1:]
    return float(np.max(1.0 - wealth / peak)) if wealth.size else float("nan")


def perf(net, periods_per_year=252) -> dict:
    """年化收益、年化波动、Sharpe、最大回撤、换手。

    ``net`` 可以是净收益序列，也可以是 ``backtest`` 返回的 DataFrame（这时还会算换手：
    年化的 Σ|w_t − w_{t−1}|，并报告平均仓位）。NaN 的日子不计入。
    """
    w = None
    if isinstance(net, pd.DataFrame):
        df = net[np.isfinite(net["net"].to_numpy(float))]
        w = df["w"].to_numpy(float)
        x = df["net"].to_numpy(float)
    else:
        x = np.asarray(net, dtype=float)
        x = x[np.isfinite(x)]
    n = x.size
    if n == 0:
        return {"n": 0, "ann_return": np.nan, "ann_vol": np.nan, "sharpe": np.nan,
                "max_drawdown": np.nan, "turnover": np.nan, "avg_w": np.nan}
    ann_ret = float(np.mean(x) * periods_per_year)
    ann_vol = float(np.std(x, ddof=1) * np.sqrt(periods_per_year)) if n > 1 else float("nan")
    out = {"n": int(n), "ann_return": ann_ret, "ann_vol": ann_vol,
           "sharpe": ann_ret / ann_vol if ann_vol and np.isfinite(ann_vol) and ann_vol > 0 else float("nan"),
           "max_drawdown": _max_drawdown(x), "turnover": np.nan, "avg_w": np.nan}
    if w is not None:
        dw = np.abs(np.diff(w))
        out["turnover"] = float(np.mean(dw) * periods_per_year) if dw.size else 0.0
        out["avg_w"] = float(np.mean(w))
    return out
