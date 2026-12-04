"""回测检验、DM 检验、无穷 VaR 比例（P4）。执行方案 4.5、6 节（P4 任务卡）。

``evaluate`` 返回的 dict 对应 results/tests/var_tests.csv 的一行（去掉 ticker/set/alpha/method/vol/period，
这几列由 run_experiments 填）。键必须正好是 EVAL_KEYS，顺序无所谓。

约定：
- b 是 0/1 突破序列；
- 无穷大的 VaR（+inf）计入“没有突破”，但 tick loss 与 VaR 统计量只在有限值上算，同时报告 inf_share；
- pass_both 口径：Kupiec POF 与 Christoffersen 独立性检验均在 5% 显著性水平下不拒绝
  （kupiec_p >= 0.05 且 christ_ind_p >= 0.05），与附录 A 小试验保持一致。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

EVAL_KEYS = [
    "n", "n_breach", "breach_rate", "kupiec_p", "christ_ind_p", "christ_cc_p", "pass_both",
    "avg_var", "med_var", "p95_var", "inf_share", "tick_loss", "max_consec",
    "tl_green", "tl_yellow", "tl_red",
]

_NAN2 = (float("nan"), float("nan"))
_DEFAULT_LEVEL = 0.05


def _xlogp(k: int, m: int) -> float:
    """安全计算 k * ln(k / m)，遵循约定 0 * ln(0) = 0。"""
    if k <= 0 or m <= 0:
        return 0.0
    return float(k * np.log(k / m))


def _as_binary(b) -> np.ndarray:
    arr = np.asarray(b, dtype=float)
    if arr.size == 0:
        return np.empty(0, dtype=int)
    if np.isnan(arr).any():
        arr = arr[~np.isnan(arr)]
    return (arr > 0).astype(int)


def kupiec_pof(b, alpha) -> tuple:
    """Kupiec (1995) 无条件覆盖（POF）似然比检验，返回 (LR, p)。

    LR = 2 * [x*ln(pi_hat/alpha) + (n-x)*ln((1-pi_hat)/(1-alpha))] ~ chi2(1)，
    边界遵循 0*ln(0) = 0。
    """
    a = float(alpha)
    if not (0.0 < a < 1.0):
        raise ValueError(f"alpha 必须在 (0, 1) 内，收到 {alpha!r}")
    arr = _as_binary(b)
    n = int(arr.size)
    if n == 0:
        return _NAN2
    x = int(arr.sum())
    ll0 = x * np.log(a) + (n - x) * np.log(1.0 - a)
    ll1 = _xlogp(x, n) + _xlogp(n - x, n)
    lr = float(max(0.0, 2.0 * (ll1 - ll0)))
    p = float(stats.chi2.sf(lr, df=1))
    return lr, p


def christoffersen_ind(b) -> tuple:
    """Christoffersen (1998) 突破独立性似然比检验，返回 (LR, p)。

    基于一阶马尔可夫转移计数 (n00, n01, n10, n11)，边界遵循 0*ln(0) = 0。
    """
    arr = _as_binary(b)
    if arr.size < 2:
        return _NAN2
    prev = arr[:-1]
    curr = arr[1:]
    n00 = int(np.sum((prev == 0) & (curr == 0)))
    n01 = int(np.sum((prev == 0) & (curr == 1)))
    n10 = int(np.sum((prev == 1) & (curr == 0)))
    n11 = int(np.sum((prev == 1) & (curr == 1)))

    n0 = n00 + n01
    n1 = n10 + n11
    n_tot = n0 + n1
    if n_tot == 0:
        return _NAN2

    ll0 = _xlogp(n00 + n10, n_tot) + _xlogp(n01 + n11, n_tot)
    ll1 = _xlogp(n00, n0) + _xlogp(n01, n0) + _xlogp(n10, n1) + _xlogp(n11, n1)
    lr = float(max(0.0, 2.0 * (ll1 - ll0)))
    p = float(stats.chi2.sf(lr, df=1))
    return lr, p


def christoffersen_cc(b, alpha) -> tuple:
    """Christoffersen (1998) 条件覆盖检验：LR_cc = LR_pof + LR_ind ~ chi2(2)，返回 (LR, p)。"""
    lr_pof, _ = kupiec_pof(b, alpha)
    lr_ind, _ = christoffersen_ind(b)
    if not (np.isfinite(lr_pof) and np.isfinite(lr_ind)):
        return _NAN2
    lr_cc = float(max(0.0, lr_pof + lr_ind))
    p = float(stats.chi2.sf(lr_cc, df=2))
    return lr_cc, p


def traffic_light(b, block=250) -> dict:
    """Basel (1996) 红绿灯分区统计：按不重叠的 block 天（默认 250 天）分块计数。

    每块突破次数：0–4 绿灯、5–9 黄灯、>=10 红灯。不足一个完整 block 时各区返回 0。
    """
    blk = int(block)
    if blk < 1:
        raise ValueError(f"block 必须 >= 1，收到 {block!r}")
    arr = _as_binary(b)
    n_blocks = arr.size // blk
    green = yellow = red = 0
    for k in range(n_blocks):
        cnt = int(arr[k * blk : (k + 1) * blk].sum())
        if cnt <= 4:
            green += 1
        elif cnt <= 9:
            yellow += 1
        else:
            red += 1
    return {"green": green, "yellow": yellow, "red": red}


def tick_loss_series(r, var, alpha) -> pd.Series:
    """逐日 tick loss（pinball / asymmetric linear loss）：(α − 1{r < −VaR}) · (r + VaR)。

    无论是否突破均为非负；VaR 为 ±inf 或 NaN（或 r 为 NaN）的日子记 NaN，不参与均值。
    """
    a = float(alpha)
    if not (0.0 < a < 1.0):
        raise ValueError(f"alpha 必须在 (0, 1) 内，收到 {alpha!r}")

    idx = r.index if isinstance(r, pd.Series) else (var.index if isinstance(var, pd.Series) else None)
    r_arr = np.asarray(r, dtype=float)
    v_arr = np.asarray(var, dtype=float)
    if r_arr.shape != v_arr.shape:
        raise ValueError(f"r 与 var 长度不一致：{r_arr.shape} vs {v_arr.shape}")

    out = np.full(r_arr.shape, np.nan, dtype=float)
    fin = np.isfinite(r_arr) & np.isfinite(v_arr)
    if np.any(fin):
        breach = (r_arr[fin] < -v_arr[fin]).astype(float)
        out[fin] = (a - breach) * (r_arr[fin] + v_arr[fin])
    return pd.Series(out, index=idx, name="tick_loss", dtype=float)


def dm_test(loss_a, loss_b, hac_lags=5) -> tuple:
    """Diebold-Mariano (1995) 预测精度检验（Bartlett 核 Newey-West 长期方差），返回 (DM, p)。

    损失差 d_t = loss_a - loss_b：DM < 0 表示方法 A 损失更低（更优）。
    相同损失序列（方差为 0 且均值为 0）返回 (0.0, 1.0)。
    """
    la = np.asarray(loss_a, dtype=float)
    lb = np.asarray(loss_b, dtype=float)
    if la.shape != lb.shape:
        raise ValueError(f"loss_a 与 loss_b 长度不一致：{la.shape} vs {lb.shape}")

    mask = np.isfinite(la) & np.isfinite(lb)
    d = la[mask] - lb[mask]
    n = int(d.size)
    if n < 2:
        return _NAN2

    d_bar = float(np.mean(d))
    e = d - d_bar
    gamma0 = float(np.dot(e, e) / n)
    if gamma0 <= 1e-30:
        if abs(d_bar) <= 1e-18:
            return 0.0, 1.0
        # 严格非零常数差（方差为 0）：避免输出 inf 破坏 dm.csv schema
        return float(np.sign(d_bar) * 1e6), 0.0

    lags = max(0, min(int(hac_lags), n - 1))
    lrv = gamma0
    for k in range(1, lags + 1):
        weight = 1.0 - k / (lags + 1.0)
        gamma_k = float(np.dot(e[k:], e[:-k]) / n)
        lrv += 2.0 * weight * gamma_k
    if lrv <= 1e-30:
        lrv = gamma0

    se = float(np.sqrt(lrv / n))
    stat = float(d_bar / se)
    p = float(2.0 * stats.norm.sf(abs(stat)))
    return stat, p


def evaluate(r, var, var_is_inf, alpha) -> dict:
    """对一段 (r, var, var_is_inf) 计算 var_tests.csv 的全部指标，键正好为 EVAL_KEYS。"""
    r_arr = np.asarray(r, dtype=float)
    v_arr = np.asarray(var, dtype=float)
    inf_arr = np.asarray(var_is_inf, dtype=bool)
    if not (r_arr.shape == v_arr.shape == inf_arr.shape):
        raise ValueError("r, var, var_is_inf 长度必须一致")

    with np.errstate(invalid="ignore"):
        b = (r_arr < -v_arr).astype(int)

    n = int(r_arr.size)
    x = int(b.sum())
    breach_rate = float(x / n) if n > 0 else float("nan")

    if n > 0:
        _, kupiec_p = kupiec_pof(b, alpha)
        _, christ_ind_p = christoffersen_ind(b)
        _, christ_cc_p = christoffersen_cc(b, alpha)
    else:
        kupiec_p = christ_ind_p = christ_cc_p = float("nan")

    pass_both = bool(
        np.isfinite(kupiec_p)
        and np.isfinite(christ_ind_p)
        and (kupiec_p >= _DEFAULT_LEVEL)
        and (christ_ind_p >= _DEFAULT_LEVEL)
    )

    fin_mask = np.isfinite(v_arr) & (~inf_arr)
    fin = v_arr[fin_mask]
    if fin.size > 0:
        avg_var = float(np.mean(fin))
        med_var = float(np.quantile(fin, 0.5))
        p95_var = float(np.quantile(fin, 0.95))
    else:
        avg_var = med_var = p95_var = float("nan")

    inf_share = float(np.mean(inf_arr)) if n > 0 else 0.0

    # 将标记为 inf 的位置显式置为 inf，保证 tick_loss_series 只在有限值上计算
    v_for_tl = np.where(inf_arr, np.inf, v_arr)
    tl_s = tick_loss_series(r_arr, v_for_tl, alpha)
    tl_fin = tl_s.to_numpy(dtype=float)
    tl_fin = tl_fin[np.isfinite(tl_fin)]
    tick_loss = float(np.mean(tl_fin)) if tl_fin.size > 0 else float("nan")

    run = best = 0
    for bi in b:
        run = run + 1 if bi else 0
        if run > best:
            best = run

    tl_zones = traffic_light(b, block=250)

    return {
        "n": n,
        "n_breach": x,
        "breach_rate": breach_rate,
        "kupiec_p": kupiec_p,
        "christ_ind_p": christ_ind_p,
        "christ_cc_p": christ_cc_p,
        "pass_both": pass_both,
        "avg_var": avg_var,
        "med_var": med_var,
        "p95_var": p95_var,
        "inf_share": inf_share,
        "tick_loss": tick_loss,
        "max_consec": int(best),
        "tl_green": int(tl_zones["green"]),
        "tl_yellow": int(tl_zones["yellow"]),
        "tl_red": int(tl_zones["red"]),
    }
