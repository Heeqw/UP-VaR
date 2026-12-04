"""P4 的测试模板：baselines.py、var_tests.py。

下面每个测试对应执行方案第 6 节 P4 自查清单的一项，目前标记为跳过。
实现后删掉 @todo，补上断言即可。合成数据用 conftest.py 里的 syn_panel / cfg fixture。
"""
from __future__ import annotations

import pytest

todo = pytest.mark.skip(reason="TODO(P4) 尚未实现")


@todo
def test_garcht_equals_var_true():
    """SYN-garch 上 GARCHt 在给定真实参数时与 var_true 逐位相等"""


@todo
def test_kupiec_size():
    """用 var_true 产生的突破序列跑 1000 次：Kupiec 在 5% 水平的拒绝率落在 3%–7%"""


@todo
def test_christoffersen_power():
    """扎堆突破的马尔可夫链（突破后再突破概率 0.3）：Christoffersen 拒绝率高于 80%"""


@todo
def test_dm_test_sanity():
    """DM：相同损失 p≈1；一组损失整体加 10% 时显著"""


@todo
def test_evaluate_keys_and_inf():
    """evaluate 返回 EVAL_KEYS；inf 的 VaR 计入没有突破，tick loss 只在有限值上算"""


@todo
def test_baselines_no_lookahead():
    """三个基线都通过防偷看测试"""
