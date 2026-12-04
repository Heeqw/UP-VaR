"""均值与波动率预测（P3）。执行方案 2.1、6 节（P3 任务卡）。

时间约定（4.1 节）：第 t 个位置的预测只能用 r[:t]，即严格早于第 t 日的收益。
输入 r 是对数收益 Series（第一个元素通常是 NaN），输出与 r 同 index。
"""
from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

VOL_COLS = ["sig", "nu"]
_EWMA_INIT_OBS = 30
_AR1_MIN_OBS = 30
_GARCH_MIN_OBS = 250
_GARCH_SCALE = 100.0
_NU_FLOOR = 2.0001
_VAR_FLOOR = 1e-16


def _ewma_vol(r_vals: np.ndarray, lam: float) -> np.ndarray:
    """严格因果 RiskMetrics EWMA 波动率预测。

    初值用前 30 个有效收益的样本方差（ddof=1），放在第 30 个有效收益的下一天；
    此后逐日递推：v[t] = lam * v[t-1] + (1 - lam) * r[t-1]^2。
    """
    n = len(r_vals)
    sig = np.full(n, np.nan, dtype=float)
    valid_pos = np.flatnonzero(np.isfinite(r_vals))
    if len(valid_pos) < _EWMA_INIT_OBS:
        return sig

    init_end = int(valid_pos[_EWMA_INIT_OBS - 1])
    start_t = init_end + 1
    if start_t >= n:
        return sig

    init_sample = r_vals[valid_pos[:_EWMA_INIT_OBS]]
    var_t = float(np.var(init_sample, ddof=1))
    if not np.isfinite(var_t) or var_t <= 0.0:
        var_t = float(np.mean(init_sample ** 2))
    var_t = max(var_t, _VAR_FLOOR)

    sig[start_t] = np.sqrt(var_t)
    for t in range(start_t + 1, n):
        r_prev = r_vals[t - 1]
        if np.isfinite(r_prev):
            var_t = lam * var_t + (1.0 - lam) * (r_prev * r_prev)
        var_t = max(var_t, _VAR_FLOOR)
        sig[t] = np.sqrt(var_t)
    return sig


def _fit_garch11_t(y_scaled: np.ndarray):
    """在缩放后的收益序列（×100）上拟合零均值 GARCH(1,1)-t。

    返回 (omega, alpha, beta, nu, next_var_scaled)；拟合失败或参数不合法时返回 None。
    """
    from arch import arch_model

    try:
        model = arch_model(
            y_scaled,
            mean="Zero",
            vol="GARCH",
            p=1,
            o=0,
            q=1,
            dist="t",
            rescale=False,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = model.fit(disp="off", show_warning=False)
        params = res.params
        omega = float(params["omega"])
        alpha = float(params["alpha[1]"])
        beta = float(params["beta[1]"])
        nu = float(params["nu"])

        if not all(np.isfinite([omega, alpha, beta, nu])):
            return None
        if omega <= 0.0 or alpha < 0.0 or beta < 0.0 or nu <= _NU_FLOOR:
            return None
        # 拒绝退化边界解（α≈0 且 β≈1 时完全忽略收益且方差线性漂移）
        if alpha < 1e-5 and beta >= 0.999:
            return None

        fcast = res.forecast(horizon=1, reindex=False)
        next_var = float(fcast.variance.iloc[-1, 0])
        if not np.isfinite(next_var) or next_var <= 0.0:
            return None
        return omega, alpha, beta, nu, next_var
    except Exception as exc:  # pragma: no cover - 仅在优化器极端失败时触发
        logger.warning("GARCH(1,1)-t 拟合异常：%s", exc)
        return None


def _garch_vol(r_vals: np.ndarray, refit_every: int) -> tuple[np.ndarray, np.ndarray]:
    """严格因果 GARCH(1,1)-t 波动率与自由度预测。

    每 refit_every 个有效观测用扩展窗口重估一次参数；中间交易日用冻结参数按
    v_t = omega + alpha * y_{t-1}^2 + beta * v_{t-1} 递推。拟合失败时沿用上次参数并记日志。
    """
    n = len(r_vals)
    sig = np.full(n, np.nan, dtype=float)
    nu_arr = np.full(n, np.nan, dtype=float)

    valid_pos = np.flatnonzero(np.isfinite(r_vals))
    if len(valid_pos) < _GARCH_MIN_OBS:
        return sig, nu_arr

    y_all = r_vals * _GARCH_SCALE
    first_t = int(valid_pos[_GARCH_MIN_OBS - 1]) + 1
    if first_t >= n:
        return sig, nu_arr

    last_params = None          # (omega, alpha, beta, nu)
    last_fit_count = -1
    var_scaled = np.nan

    # 预先维护截至 t-1 的有效收益计数，保证任意时刻只看严格早于 t 的数据
    valid_count_before = np.zeros(n, dtype=int)
    running = 0
    for t in range(n):
        valid_count_before[t] = running
        if np.isfinite(r_vals[t]):
            running += 1

    for t in range(first_t, n):
        m = int(valid_count_before[t])
        if m < _GARCH_MIN_OBS:
            continue

        need_refit = (last_params is None) or (m - last_fit_count >= refit_every)
        if need_refit:
            hist = y_all[:t]
            hist = hist[np.isfinite(hist)]
            fitted = _fit_garch11_t(hist)
            if fitted is not None:
                omega, alpha, beta, nu, var_scaled = fitted
                last_params = (omega, alpha, beta, nu)
                last_fit_count = m
            else:
                logger.warning("GARCH(1,1)-t 在位置 t=%d（样本量 %d）拟合失败，沿用上次参数", t, m)
                if last_params is not None:
                    omega, alpha, beta, nu = last_params
                    y_prev = y_all[t - 1]
                    if np.isfinite(y_prev):
                        var_scaled = omega + alpha * (y_prev * y_prev) + beta * var_scaled
                    last_fit_count = m
                else:
                    # 首次拟合即失败的兜底：使用历史样本方差与 nu=8.0
                    var_scaled = max(float(np.var(hist, ddof=1)), _VAR_FLOOR * (_GARCH_SCALE ** 2))
                    last_params = (0.06 * var_scaled, 0.06, 0.88, 8.0)
                    last_fit_count = m
        else:
            omega, alpha, beta, nu = last_params
            y_prev = y_all[t - 1]
            if np.isfinite(y_prev):
                var_scaled = omega + alpha * (y_prev * y_prev) + beta * var_scaled

        var_scaled = max(float(var_scaled), _VAR_FLOOR * (_GARCH_SCALE ** 2))
        sig[t] = np.sqrt(var_scaled) / _GARCH_SCALE
        nu_arr[t] = max(float(last_params[3]), _NU_FLOOR)

    return sig, nu_arr


def mean_forecast(r, kind, window=500) -> pd.Series:
    """均值预测 μ̂_t。kind ∈ {'zero', 'ar1'}；ar1 用过去 window 个收益滚动估计。

    时间约定：第 t 行的预测仅使用 r[:t]（严格早于第 t 日）。
    """
    if kind not in ("zero", "ar1"):
        raise ValueError(f"未知均值模型 {kind!r}")
    if not isinstance(r, pd.Series):
        r = pd.Series(r, dtype=float)

    if kind == "zero":
        return pd.Series(0.0, index=r.index, name="mu_zero", dtype=float)

    if window < 3:
        raise ValueError(f"AR(1) 窗口必须 >= 3，收到 {window}")

    vals = r.to_numpy(dtype=float)
    n = len(vals)
    out = np.full(n, np.nan, dtype=float)
    min_obs = min(_AR1_MIN_OBS, window)

    for t in range(1, n):
        r_prev = vals[t - 1]
        if not np.isfinite(r_prev):
            continue
        hist = vals[:t]
        hist = hist[np.isfinite(hist)]
        if len(hist) < min_obs + 1:
            continue
        # 最多取最近 window 个收益用于 OLS 估计 r_s = c + phi * r_{s-1}
        sub = hist[-(window + 1):] if len(hist) > window + 1 else hist
        x = sub[:-1]
        y = sub[1:]
        x_mean = float(np.mean(x))
        y_mean = float(np.mean(y))
        dx = x - x_mean
        denom = float(np.dot(dx, dx))
        if denom <= 1e-24:
            phi = 0.0
            c = y_mean
        else:
            phi = float(np.dot(dx, y - y_mean) / denom)
            c = y_mean - phi * x_mean
        out[t] = c + phi * r_prev

    return pd.Series(out, index=r.index, name="mu_ar1", dtype=float)


def vol_forecast(r, kind, lam=0.94, refit_every=20) -> pd.DataFrame:
    """波动率预测。kind ∈ {'ewma', 'garch'}。

    返回 DataFrame，列 VOL_COLS = ['sig', 'nu']：sig 是 σ̂_t；nu 是 GARCH-t 的自由度，EWMA 时为 NaN。
    EWMA：λ=lam，初值用前 30 个收益的方差。GARCH(1,1)-t：arch 库，每 refit_every 天重估。
    """
    if kind not in ("ewma", "garch"):
        raise ValueError(f"未知波动率模型 {kind!r}")
    if not isinstance(r, pd.Series):
        r = pd.Series(r, dtype=float)

    vals = r.to_numpy(dtype=float)
    if kind == "ewma":
        if not (0.0 < lam < 1.0):
            raise ValueError(f"EWMA 衰减因子 lam 必须在 (0, 1) 内，收到 {lam}")
        sig = _ewma_vol(vals, float(lam))
        nu = np.full(len(vals), np.nan, dtype=float)
    else:
        if refit_every < 1:
            raise ValueError(f"GARCH 重估间隔 refit_every 必须 >= 1，收到 {refit_every}")
        sig, nu = _garch_vol(vals, int(refit_every))

    return pd.DataFrame({"sig": sig, "nu": nu}, index=r.index)[VOL_COLS]
