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

import bisect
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

from upvar._stub import stub  # noqa: E402
from upvar.corrections import alpha_eff  # noqa: E402,F401  P2 提供
from upvar.naming import parse_method  # noqa: E402


@stub("P1")
class UPWithAlpha(UniversalPortfolio):
    """直接接收修正后的 α：在 __init__ 里把 self.alpha 设为 a_eff，并重新计算 self.beta。

    自查：UPWithAlpha(a_eff=0.05 - 0.015) 与原 UniversalPortfolio(alpha=0.05) 的输出逐位相同。
    TODO(P1): 实现。
    """

    def __init__(self, a_eff, initial_wealth=1.0, mixture="dirichlet"):
        raise NotImplementedError("UPWithAlpha 尚未实现（P1）")


@stub("P1")
class LogDomain:
    """包装任意押注类方法：update(exp(min(S, clip)))；predict 时返回 ln(inner.s)，inner.s<=0 时返回 NaN。

    TODO(P1): 实现。
    """

    def __init__(self, inner, clip=50.0):
        raise NotImplementedError("LogDomain 尚未实现（P1）")

    def update(self, S_new):
        raise NotImplementedError

    def predict(self):
        raise NotImplementedError


class _PlaceholderQuantile:
    """占位用的预测器：阈值 = 过去分数的经验 (1−α) 分位数。不是任何正式方法。"""

    def __init__(self, alpha):
        self.alpha = alpha
        self.past: list = []
        self.s = 0.0

    def update(self, S_new):
        bisect.insort(self.past, float(S_new))
        k = min(len(self.past) - 1, int(np.ceil((1 - self.alpha) * len(self.past))) - 1)
        self.s = self.past[max(k, 0)]

    def predict(self):
        return self.s


@stub("P1")
def make_predictor(name: str, alpha: float, T: int, cfg):
    """解析 4.3 节的方法名（用 upvar.naming.parse_method），返回带 update/predict 的预测器。

    T 是该标的在线运行的总天数（传给 alpha_eff）。
    TODO(P1): 实现全部在线方法。占位实现：所有名字都返回同一个经验分位数预测器。
    """
    spec = parse_method(name)
    if spec.family != "online":
        raise ValueError(f"{name} 不是在线方法")
    return _PlaceholderQuantile(alpha)


@stub("P1")
def compute_scores(panel, score="std", mean="zero", vol="ewma") -> pd.Series:
    """分数 S_t。std：(μ̂_t − r_t)/σ̂_t；ret：μ̂_t − r_t。μ̂ 取 panel['mu_'+mean]，σ̂ 取 panel['sig_'+vol]。

    TODO(P1): 核对后删掉占位标记。
    """
    mu = panel[f"mu_{mean}"]
    if score == "std":
        return (mu - panel["r"]) / panel[f"sig_{vol}"]
    if score == "ret":
        return mu - panel["r"]
    raise ValueError(f"未知分数 {score!r}")


@stub("P1")
def online_var(panel, alpha, name, cfg, vol="ewma") -> pd.DataFrame:
    """返回与 panel 同 index 的两列：var 和 var_is_inf。

    每天先 predict 并换算成 VaR（std：s·σ̂ − μ̂；ret：s − μ̂），再用当天分数 update。
    DtACI-cap：+inf 换成历史分数最大值，−inf 换成最小值。
    TODO(P1): 占位实现的循环结构可以保留，补上 log 域、DtACI-cap 等细节。
    """
    spec = parse_method(name)
    mu = panel["mu_zero"].to_numpy(float)
    sig = panel[f"sig_{vol}"].to_numpy(float)
    S = compute_scores(panel, score=spec.score, mean="zero", vol=vol).to_numpy(float)
    rows = np.flatnonzero(~np.isnan(S))
    pred = make_predictor(name, alpha, len(rows), cfg)
    var = np.full(len(panel), np.nan)
    for i in rows:
        s = pred.predict()
        var[i] = s * sig[i] - mu[i] if spec.score == "std" else s - mu[i]
        pred.update(S[i])
    return pd.DataFrame({"var": var, "var_is_inf": np.isinf(var)}, index=panel.index)
