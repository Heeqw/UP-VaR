"""P3 的测试模板：data.py、forecasters.py。

下面每个测试对应执行方案第 6 节 P3 自查清单的一项，目前标记为跳过。
实现后删掉 @todo，补上断言即可。合成数据用 conftest.py 里的 syn_panel / cfg fixture。
"""
from __future__ import annotations

import pytest

todo = pytest.mark.skip(reason="TODO(P3) 尚未实现")


@todo
def test_panel_dates_and_rows():
    """日期升序不重复；测试期内没有 NaN；每年行数：美股约 252、BTC/ETH 约 365、沪深 300 约 242"""


@todo
def test_spy_sanity():
    """SPY 日收益标准差约 1%；sig_ewma 在 2020 年 3 月明显飙升"""


@todo
def test_standardized_residual_std():
    """标准化残差在测试期的标准差落在 0.9–1.15"""


@todo
def test_garch_recovers_syn_params():
    """在合成数据上估计 GARCH，参数接近 a=0.08、b=0.90、ν=5"""


@todo
def test_ewma_hand_example():
    """EWMA 手算小例子；所有预测函数通过防偷看测试"""


@todo
def test_ewma_matches_pilot():
    """开发集 EWMA 与 upvar_prelim/pilot_vs_dtaci.py 一致"""
