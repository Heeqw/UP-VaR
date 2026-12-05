"""在线校准：UP-VaR 与全部在线对比方法的统一接口（P1）。执行方案 2.1、2.3、2.4、6 节（P1 任务卡）。

要点（摘自任务卡）：
* 自己写循环，不用原仓库的 run_conformal_inference（它前 100 步不更新）；
* α 就是单边 VaR 水平，不要除以 2；
* 不要调用原仓库非对称分数那段坏代码（third_party/up_for_ocp/tests/base_test.py 第 188–190 行）；
* DtACI 直接用原仓库的类，保持默认参数。

时间约定（4.1 节）：每天先 predict 并换算成 VaR，再用当天分数 update。
分数为 NaN 的行（预热初期 σ̂ 还没有值）不 predict 也不 update，VaR 记为 NaN。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_THIRD_PARTY = Path(__file__).resolve().parents[1] / "third_party" / "up_for_ocp"
if str(_THIRD_PARTY) not in sys.path:
    sys.path.insert(0, str(_THIRD_PARTY))

from core.methods import (  # noqa: E402  原仓库（MIT）
    AdaptiveConformalInference, DynamicallyTunedAdaptiveConformalInference,
    KrichevskyTrofimov, ScaleFreeOnlineGradientDescent, UniversalPortfolio,
)

from upvar.corrections import alpha_eff  # noqa: E402  P2 提供
from upvar.naming import parse_method  # noqa: E402


class UPWithAlpha(UniversalPortfolio):
    """直接接收修正后的 α：在 __init__ 里把 self.alpha 设为 a_eff，并重新计算 self.beta。

    自查：UPWithAlpha(a_eff=0.05 - 0.015) 与原 UniversalPortfolio(alpha=0.05) 的输出逐位相同。
    """

    def __init__(self, a_eff, initial_wealth=1.0, mixture="dirichlet"):
        # 不调用 UniversalPortfolio.__init__（它会硬减 0.015），逐字段复制父类逻辑。
        self.alpha = float(a_eff)
        self.s = 0.0
        self.t = 1
        self.wealth = float(initial_wealth)
        self.x = 0.5
        # 与父类同式：beta = 0.5 * (1/α - 1/(1-α))。a_eff<=0 时仍可算（对应 J 在 1% 为负的情形）。
        self.beta = 0.5 * (1.0 / self.alpha - 1.0 / (1.0 - self.alpha))
        self.covered_count = 0
        self.mixture = mixture


class LogDomain:
    """包装任意押注类方法：update(exp(min(S, clip)))；predict 时返回 ln(inner.s)，inner.s<=0 时返回 NaN。"""

    def __init__(self, inner, clip=50.0):
        self.inner = inner
        self.clip = float(clip)

    def update(self, S_new):
        if S_new is None:
            return
        s = float(S_new)
        if not np.isfinite(s):
            # NaN 不更新；+inf 按 clip 截断后仍是 exp(clip)，-inf 则为 0。
            if np.isnan(s):
                return
            s = self.clip if np.isposinf(s) else float("-inf")
        v = float(np.exp(min(s, self.clip)))
        self.inner.update(v)

    def predict(self):
        s = float(self.inner.predict())
        if np.isnan(s) or s <= 0.0:
            return float("nan")
        if np.isposinf(s):
            return float("inf")
        return float(np.log(s))


def _dtaci_params(cfg):
    d = ((cfg or {}).get("online", {}) or {}).get("dtaci", {}) or {}
    return (
        list(d.get("lrs", [0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.064, 0.128])),
        float(d.get("sigma", 0.001)),
        float(d.get("eta", float(np.e))),
    )


def _log_clip(cfg) -> float:
    try:
        return float((cfg or {}).get("log_domain", {}).get("score_clip", 50.0))
    except Exception:
        return 50.0


def make_predictor(name: str, alpha: float, T: int, cfg):
    """解析 4.3 节的方法名（用 upvar.naming.parse_method），返回带 update/predict 的预测器。

    T 是该标的在线运行的总天数（传给 alpha_eff）。
    """
    spec = parse_method(name)
    if spec.family != "online":
        raise ValueError(f"{name} 不是在线方法")
    nT = int(T) if int(T) > 0 else 1

    if spec.base == "UP":
        a_eff = alpha_eff(float(alpha), spec.correction, nT, cfg)
        base = UPWithAlpha(a_eff)
        if spec.domain == "log":
            return LogDomain(base, clip=_log_clip(cfg))
        return base
    if spec.base == "KT":
        if spec.correction == "none":
            base = KrichevskyTrofimov(alpha=float(alpha))
        else:
            a_eff = alpha_eff(float(alpha), spec.correction, nT, cfg)
            base = KrichevskyTrofimov(alpha=float(a_eff))
        if spec.domain == "log":
            return LogDomain(base, clip=_log_clip(cfg))
        return base
    if spec.base == "SFOGD":
        return ScaleFreeOnlineGradientDescent(alpha=float(alpha), lr=float(spec.lr))
    if spec.base == "ACI":
        return AdaptiveConformalInference(alpha=float(alpha), lr=float(spec.lr))
    if spec.base == "DtACI":
        lrs, sigma, eta = _dtaci_params(cfg)
        # raw 与 cap 用同一个预测器；cap 的截断在 online_var 里做（需要历史分数）。
        return DynamicallyTunedAdaptiveConformalInference(
            alpha=float(alpha), lrs=lrs, sigma=sigma, eta=eta
        )
    raise ValueError(f"未知在线方法 {name!r}")


def compute_scores(panel, score="std", mean="zero", vol="ewma") -> pd.Series:
    """分数 S_t。std：(μ̂_t − r_t)/σ̂_t；ret：μ̂_t − r_t。μ̂ 取 panel['mu_'+mean]，σ̂ 取 panel['sig_'+vol]。"""
    mu = panel[f"mu_{mean}"]
    if score == "std":
        return (mu - panel["r"]) / panel[f"sig_{vol}"]
    if score == "ret":
        return mu - panel["r"]
    raise ValueError(f"未知分数 {score!r}")


def online_var(panel, alpha, name, cfg, vol="ewma") -> pd.DataFrame:
    """返回与 panel 同 index 的两列：var 和 var_is_inf。

    每天先 predict 并换算成 VaR（std：s·σ̂ − μ̂；ret：s − μ̂），再用当天分数 update。
    DtACI-cap：+inf 换成历史分数最大值，−inf 换成最小值。
    """
    spec = parse_method(name)
    if spec.family != "online":
        raise ValueError(f"{name} 不是在线方法")
    mu = panel["mu_zero"].to_numpy(float)
    sig = panel[f"sig_{vol}"].to_numpy(float)
    S = compute_scores(panel, score=spec.score, mean="zero", vol=vol).to_numpy(float)
    rows = np.flatnonzero(~np.isnan(S))
    pred = make_predictor(name, float(alpha), len(rows) if len(rows) > 0 else 1, cfg)
    var = np.full(len(panel), np.nan)
    is_cap = spec.base == "DtACI" and spec.variant == "cap"
    has_past = False
    past_max = float("-inf")
    past_min = float("inf")
    for i in rows:
        s = float(pred.predict())
        if is_cap:
            if np.isposinf(s):
                if has_past:
                    s = past_max
            elif np.isneginf(s):
                if has_past:
                    s = past_min
        if np.isnan(s):
            var[i] = np.nan
        elif spec.score == "std":
            var[i] = s * sig[i] - mu[i]
        else:
            var[i] = s - mu[i]
        si = float(S[i])
        if not has_past:
            past_max = si
            past_min = si
            has_past = True
        else:
            if si > past_max:
                past_max = si
            if si < past_min:
                past_min = si
        pred.update(si)
    return pd.DataFrame({"var": var, "var_is_inf": np.isinf(var)}, index=panel.index)
