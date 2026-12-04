"""α 修正（P2，第 1 天交付）。执行方案 2.2 节。

| kind   | 实际使用的 α                    | 常数            |
|--------|--------------------------------|-----------------|
| 'none' | α                              | —               |
| 'J'    | α − k_J/√T                     | cfg correction.k_J = 0.75 |
| 'S'    | α − k_S·√(α(1−α)/T)             | cfg correction.k_S = 3.44 |

T 是该标的在线运行的总天数。下限规则（cfg correction.floor）由 P2 的模拟确定。
"""
from __future__ import annotations

from upvar._stub import stub


@stub("P2")
def alpha_eff(alpha, kind, T, cfg) -> float:
    """返回修正后的 α。kind ∈ {'none', 'J', 'S'}。

    TODO(P2): 实现三种修正和 floor 规则；修正后 α ≤ 0 时的处理写进 docstring。
    占位实现：不做任何修正，直接返回 alpha。
    """
    if kind not in ("none", "J", "S"):
        raise ValueError(f"未知修正 {kind!r}")
    return float(alpha)
