"""防偷看测试工具（P2）。执行方案 4.7 节。

所有产出时间序列的函数都要过这个测试，不通过不能合并。用法（在各自的 tests/test_*.py 里）::

    from upvar.leakage import check_no_lookahead
    assert check_no_lookahead(lambda p: online_var(p, 0.01, "UP-S-log-std", cfg), panel, t_cut=1500)

原理：把第 ``t_cut`` 行及以后的所有输入换成随机值，从头重跑；只要输出在第 ``t_cut`` 行
及以前有任何一位变化，就说明第 ``t_cut`` 行之前的输出用到了未来信息。逐位比较（``check_exact``），
不做容差，因为因果函数在同一输入下应当产生逐位相同的浮点结果。

**扰动哪些列。** 除 ``date`` 外的全部数值列都会换掉，并且保证 panel 内部的一致性：

* ``r`` 重新抽样；
* ``R`` 取 ``exp(r)−1``，``price`` 从 ``t_cut−1`` 的价格按 ``exp(累积 r)`` 递推；
* ``mu_*``、``sig_*``、``nu_*``、``sig_true``、``var_true_*`` 等其余浮点列同时扰动
  （乘以一个随机因子再加一个随机平移），因为它们同样可能成为泄漏的通道——例如某个函数
  偷用了 panel 里已经算好的 ``sig_ewma``。只扰动 r 会漏掉这类作弊。
* 第 ``t_cut`` 行之前的行一个字节都不动。

``t_cut`` 的含义与列表下标一致：扰动的是 ``panel.iloc[t_cut:]``，因此断言的范围是
``iloc[:t_cut]``（即第 0..t_cut−1 行）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["check_no_lookahead", "perturb_after"]

_SKIP = {"date", "ticker", "method", "vol"}
"""不扰动的列：标识列与字符串列。"""


def _numeric_cols(panel: pd.DataFrame) -> list[str]:
    return [c for c in panel.columns
            if c not in _SKIP and pd.api.types.is_numeric_dtype(panel[c])]


def perturb_after(panel: pd.DataFrame, t_cut: int, seed: int) -> pd.DataFrame:
    """返回 panel 的副本：第 t_cut 行及以后的值全部换成随机值，之前不动。

    price/r/R 三者保持一致（r 重抽样 → R=expm1(r) → price 递推）；其余数值列出独立随机扰动。
    """
    if not (0 <= t_cut < len(panel)):
        raise ValueError(f"t_cut 必须在 [0, {len(panel)}) 内，收到 {t_cut}")

    rng = np.random.default_rng(seed)
    out = panel.copy(deep=True)
    n_tail = len(out) - t_cut
    if n_tail <= 0:
        return out

    # ---- 收益、简单收益、价格三者保持一致
    if "r" in out.columns:
        r_new = rng.normal(0.0, 0.06, size=n_tail)
        out.iloc[t_cut:, out.columns.get_loc("r")] = r_new
        if "R" in out.columns:
            out.iloc[t_cut:, out.columns.get_loc("R")] = np.expm1(r_new)
        if "price" in out.columns:
            anchor = out["price"].to_numpy(float)
            prev = float(anchor[t_cut - 1]) if t_cut > 0 else 100.0
            if not np.isfinite(prev) or prev <= 0:
                prev = 100.0
            out.iloc[t_cut:, out.columns.get_loc("price")] = prev * np.exp(np.cumsum(r_new))

    # ---- 其余数值列：随机缩放 + 平移（正值列只缩放，保持正性，避免触发 schema 误报）
    for col in _numeric_cols(out):
        if col in ("r", "R", "price"):
            continue
        pos = out.columns.get_loc(col)
        base = pd.to_numeric(out[col], errors="coerce").to_numpy(float)
        tail = base[t_cut:]
        finite = tail[np.isfinite(tail)]
        scale = float(np.nanstd(finite)) if finite.size and np.nanstd(finite) > 0 else 1.0
        factor = rng.uniform(0.4, 2.5, size=n_tail)
        shifted = tail * factor
        if not (np.nanmin(finite) if finite.size else 0.0) > 0:
            shifted = shifted + rng.normal(0.0, scale, size=n_tail)
        out.iloc[t_cut:, pos] = shifted

    return out


def _as_frame(obj) -> pd.DataFrame:
    if isinstance(obj, pd.DataFrame):
        return obj
    if isinstance(obj, pd.Series):
        return obj.to_frame(name=obj.name if obj.name is not None else "value")
    arr = np.asarray(obj)
    if arr.ndim == 1:
        return pd.DataFrame({"value": arr})
    return pd.DataFrame(arr)


def check_no_lookahead(pipeline_fn, panel, t_cut, n_trials=3) -> bool:
    """pipeline_fn(panel) → Series/DataFrame。

    1. 正常跑一遍得到 A；
    2. 把第 t_cut 行及以后的 price / r / R 换成随机值（三者保持一致），其余数值列同样扰动；
    3. 从头重跑得到 B；
    4. 断言 A 和 B 在第 t_cut 行及以前逐位相等。重复 n_trials 次。

    返回 True 表示通过；不通过时返回 False，并把第一处差异写进返回的失败信息属性
    ``check_no_lookahead.last_failure``（便于 pytest 里打印原因）。pipeline_fn 抛异常时
    直接向上抛出——那说明函数本身有问题，不应被当成“通过”。
    """
    if not callable(pipeline_fn):
        raise TypeError("pipeline_fn 必须可调用")
    if not isinstance(panel, pd.DataFrame):
        raise TypeError("panel 必须是 DataFrame")
    if not (0 <= t_cut <= len(panel)):
        raise ValueError(f"t_cut 必须在 [0, {len(panel)}] 内，收到 {t_cut}")
    n_trials = int(n_trials)
    if n_trials < 1:
        raise ValueError(f"n_trials 必须 >= 1，收到 {n_trials}")

    base = _as_frame(pipeline_fn(panel))
    if len(base) != len(panel):
        raise ValueError(f"pipeline_fn 返回 {len(base)} 行，与 panel 的 {len(panel)} 行不一致")

    for trial in range(n_trials):
        mod = perturb_after(panel, t_cut, seed=0x5EED + trial)
        got = _as_frame(pipeline_fn(mod))
        head_a, head_b = base.iloc[:t_cut], got.iloc[:t_cut]
        try:
            pd.testing.assert_frame_equal(head_a, head_b, check_exact=True)
        except AssertionError as exc:
            check_no_lookahead.last_failure = (
                f"第 {trial + 1} 次试验：t_cut={t_cut} 之前的输出随未来数据改变\n{exc}"
            )
            return False

    check_no_lookahead.last_failure = ""
    return True


check_no_lookahead.last_failure = ""
