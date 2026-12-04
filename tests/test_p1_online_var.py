"""P1 的测试模板：upvar/online_var.py、scripts/reproduce_e0.py。

下面每个测试对应执行方案第 6 节 P1 自查清单的一项，目前标记为跳过。
实现后删掉 @todo，补上断言即可。合成数据用 conftest.py 里的 syn_panel / cfg fixture。
"""
from __future__ import annotations

import pytest

todo = pytest.mark.skip(reason="TODO(P1) 尚未实现")


@todo
def test_up_with_alpha_matches_original():
    """UPWithAlpha(a_eff=0.05-0.015) 与原 UniversalPortfolio(alpha=0.05) 输出逐位相同"""


@todo
def test_log_domain_breaches_equal_exp_scores():
    """LogDomain 的突破序列与直接用 exp 分数跑 UP 的结果逐位相同"""


@todo
def test_e0_reproduces_paper_coverage():
    """E0：AAPL/AMZN/GOOGL 上 UP 0.932/0.931/0.932、DtACI 0.958/0.962/0.952，误差 ±0.005"""


@todo
def test_upvar_passes_on_syn_garch():
    """SYN-garch 上 UP-S-log-std 三个 α 都通过两项检验；UP-none-lin-std 在 α=1% 时不通过"""


@todo
def test_upvar_no_nan_in_test_period():
    """测试期内 UP-VaR 输出 NaN 的天数为 0"""


@todo
def test_dtaci_raw_and_cap():
    """DtACI-raw 可输出 inf；DtACI-cap 把 ±inf 换成历史分数最大/最小值"""


@todo
def test_all_methods_no_lookahead():
    """全部在线方法通过 leakage.check_no_lookahead"""
