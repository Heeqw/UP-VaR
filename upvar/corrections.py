"""α 修正（P2，第 1 天交付）。执行方案 2.2 节。

| kind   | 实际使用的 α                    | 常数            |
|--------|--------------------------------|-----------------|
| 'none' | α                              | —               |
| 'J'    | α − k_J/√T                     | cfg correction.k_J = 0.75 |
| 'S'    | α − k_S·√(α(1−α)/T)             | cfg correction.k_S = 3.44 |

T 是该标的在线运行的总天数（= 有分数的天数，见 README 的 M0 约定第 3 条）。

两个常数的来历（执行方案 2.2 节）：都是在原论文的实验设定下，让修正量与原论文
官方代码完全一致反推出来的，**不在任何真实数据上调**。

* J：原论文附录 J 的形式，只保留对 T 的依赖。cfg 里的 k_J 对应官方代码写死的 −0.015
  在 T=2500 时的取值：0.015·√2500 = 0.75。
* S：由原论文定理 4.4 推出。定理给出的覆盖误差界是
  MisCov_T ≤ ε_T + √(2α(1−α)ε_T)，主项正比于 √(α(1−α))；附录 J 只保留了对 T 的依赖，
  所以在尾部会失效。S 把 √(α(1−α)) 补回来：α=5%、T=2500 时修正量与 J 相同（0.015）。

**下限规则。** 修正后 α 必须为正，否则 UP 的初始押注比例 β = 0.5·(1/α − 1/(1−α))
失去意义（α→0 时 β→∞）。三种修正的处理不同：

* ``none``：不修正，α 原样返回。
* ``J``：**保持保真，不加 floor**。原论文的 J 修正在 α=1%、T=2500 时给出
  α_eff = −0.005，这本身就是 C1① 要报告的失效证据（附录 A.1 也标注了“修正后 α 为负”）。
  改成正值会让 J 看起来比原论文更好，从而低估原方法的缺陷。
* ``S``：修正后若低于 ``α·floor`` 则抬到 ``α·floor``。默认 floor = 0.25，
  对应“αT ≳ 12”的适用条件之外仍保留至少 1/4 的目标水平。floor 由模拟确定
  （见 ``scripts/simulate_correction.py``），可以在 config 里覆盖；floor 取 None
  时不做下限，此时 α_eff 可能 ≤ 0，由调用方处理。
"""
from __future__ import annotations

import math

__all__ = ["alpha_eff", "DEFAULT_FLOOR"]


DEFAULT_FLOOR = 0.25
"""S 修正的下限：置信水平不低于 α·DEFAULT_FLOOR。config 的 correction.floor 优先。"""

_KINDS = ("none", "J", "S")


def _cfg_get(cfg, key, default):
    """支持 dict 和带属性访问的配置对象。"""
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get("correction", {}).get(key, default)
    return getattr(getattr(cfg, "correction", None), key, default)


def alpha_eff(alpha, kind, T, cfg) -> float:
    """返回修正后的 α。kind ∈ {'none', 'J', 'S'}。

    参数
    ----
    alpha : 目标误覆盖率（= 单边 VaR 水平），0 < alpha < 1
    kind  : 'none' / 'J' / 'S'，对应执行方案 2.2 节
    T     : 该标的在线运行的总天数（有分数的天数），T >= 1
    cfg   : 全局配置；读取 ``correction.k_J``、``correction.k_S``、``correction.floor``

    返回
    ----
    修正后的 α。``none`` 恒等于 alpha；``J`` 可能为负（原论文行为，见模块 docstring）；
    ``S`` 在修正后低于 ``alpha·floor`` 时返回 ``alpha·floor``（floor 不为 None 时）。
    修正量随时间衰减：T→∞ 时三种修正都收敛到 alpha。

    注意
    ----
    本函数不做“修正后 α ≤ 0 就退化为 none”的兜底：那会悄悄改变方法。调用方
    （P1 的 ``make_predictor``）应当把非正的 α_eff 当成该方法的失效证据上报，
    而不是靠修正函数隐藏它。
    """
    alpha = float(alpha)
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha 必须在 (0, 1) 内，收到 {alpha}")
    if kind not in _KINDS:
        raise ValueError(f"未知修正 {kind!r}，可选 {_KINDS}")
    T = int(T)
    if T < 1:
        raise ValueError(f"T 必须 >= 1，收到 {T}")

    if kind == "none":
        return alpha

    if kind == "J":
        k = float(_cfg_get(cfg, "k_J", 0.75))
        return alpha - k / math.sqrt(T)

    k = float(_cfg_get(cfg, "k_S", 3.44))
    a = alpha - k * math.sqrt(alpha * (1.0 - alpha) / T)
    floor = _cfg_get(cfg, "floor", DEFAULT_FLOOR)
    if floor is not None:
        a = max(a, alpha * float(floor))
    return a
