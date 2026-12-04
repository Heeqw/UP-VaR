"""P2 的测试模板：corrections.py、synthetic.py、leakage.py、mechanism.py。

下面每个测试对应执行方案第 6 节 P2 自查清单的一项，目前标记为跳过。
实现后删掉 @todo，补上断言即可。合成数据用 conftest.py 里的 syn_panel / cfg fixture。
"""
from __future__ import annotations

import pytest

todo = pytest.mark.skip(reason="TODO(P2) 尚未实现")


@todo
def test_alpha_eff_formulas():
    """alpha_eff：none/J/S 三种公式；α=5%、T=2500 时 J 与 S 的修正量都是 0.015"""


@todo
def test_simulation_reproduces_appendix_a1():
    """模拟结果复现附录 A.1，误差 ±0.001"""


@todo
def test_var_true_breach_rate():
    """var_true 在 10 万天长序列上的突破率，三个 α 下相对误差都在 5% 以内"""


@todo
def test_syn_panel_format():
    """garch_t_panel 输出通过 io.validate(..., 'panel_syn')，crisis=True 时中段波动率放大"""


@todo
def test_leakage_catches_cheater():
    """check_no_lookahead 能抓到故意偷看未来的函数，并放过正常函数"""


@todo
def test_log_vs_lin_coverage_close():
    """同一修正下 log 域与 lin 域的覆盖率差异很小"""


@todo
def test_halflife_theory_value():
    """halflife_theory = ln2/(α_eff·β)"""
