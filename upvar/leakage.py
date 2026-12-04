"""防偷看测试工具（P2）。执行方案 4.7 节。

所有产出时间序列的函数都要过这个测试，不通过不能合并。用法（在各自的 tests/test_*.py 里）::

    from upvar.leakage import check_no_lookahead
    assert check_no_lookahead(lambda p: online_var(p, 0.01, "UP-S-log-std", cfg), panel, t_cut=1500)
"""
from __future__ import annotations

from upvar._stub import stub


@stub("P2")
def check_no_lookahead(pipeline_fn, panel, t_cut, n_trials=3) -> bool:
    """pipeline_fn(panel) → Series/DataFrame。

    1. 正常跑一遍得到 A；
    2. 把第 t_cut 行及以后的 price / r / R 换成随机值（三者保持一致）；
    3. 从头重跑得到 B；
    4. 断言 A 和 B 在第 t_cut 行及以前逐位相等。重复 n_trials 次。

    TODO(P2): 实现。占位实现直接报错，避免“没测就当通过”。
    """
    raise NotImplementedError("check_no_lookahead 尚未实现（P2）")
