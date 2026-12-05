"""P1 的测试模板：upvar/online_var.py、scripts/reproduce_e0.py。

合成数据用 conftest.py 里的 syn_panel / cfg fixture；真实数据用仓库已提交的
data/panel/SPY.csv（开发集，不碰留出集）。
跨 owner 被阻塞的项（P4 evaluate、P2 leakage）用显式 skip 注明，不静默缩小口径。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
_TP = str(ROOT / "third_party" / "up_for_ocp")
if _TP not in sys.path:
    sys.path.insert(0, _TP)


def _spy_panel():
    p = ROOT / "data" / "panel" / "SPY.csv"
    if p.exists():
        return pd.read_csv(p)
    return None


def test_up_with_alpha_matches_original():
    """UPWithAlpha(a_eff=0.05-0.015) 与原 UniversalPortfolio(alpha=0.05) 输出逐位相同"""
    from core.methods import UniversalPortfolio

    from upvar.online_var import UPWithAlpha

    rng = np.random.default_rng(0)
    scores = rng.standard_normal(2000)
    orig = UniversalPortfolio(alpha=0.05)
    mine = UPWithAlpha(0.05 - 0.015)
    for v in scores:
        assert orig.predict() == mine.predict()
        orig.update(v)
        mine.update(v)


def test_log_domain_breaches_equal_exp_scores():
    """LogDomain 的突破序列与直接用 exp 分数跑 UP 的结果逐位相同"""
    from core.methods import UniversalPortfolio

    from upvar.online_var import LogDomain

    rng = np.random.default_rng(1)
    S = rng.standard_normal(500) * 2
    inner = UniversalPortfolio(alpha=0.05)
    lg = LogDomain(UniversalPortfolio(alpha=0.05))
    for v in S:
        s_log = lg.predict()
        exp_covered = float(np.exp(min(v, 50))) <= float(inner.predict())
        log_covered = (v <= s_log) if np.isfinite(s_log) else False
        assert exp_covered == log_covered
        inner.update(float(np.exp(min(float(v), 50))))
        lg.update(float(v))


def test_e0_reproduces_paper_coverage():
    """E0：AAPL/AMZN/GOOGL 上 UP 0.932/0.931/0.932、DtACI 0.958/0.962/0.952，误差 ±0.005"""
    import reproduce_e0 as e0

    df = e0.run_e0()
    for _, row in df.iterrows():
        assert abs(row["coverage"] - e0.PAPER[row["ticker"]][row["method"]]) <= 0.005, row.to_dict()


def test_upvar_on_syn_garch(syn_panel, cfg):
    """SYN-garch 上 UP-S-log-std 三个 α 都通过两项检验；UP-none-lin-std 在 α=1% 时不通过"""
    from upvar import var_tests
    from upvar.online_var import online_var

    from upvar import corrections
    if getattr(var_tests.evaluate, "__is_stub__", False):
        pytest.skip("blocked: P4 evaluate 仍是占位实现，等 P4 交付后再断言通过性")
    if getattr(corrections.alpha_eff, "__is_stub__", False):
        pytest.skip("blocked: P2 alpha_eff 仍是占位实现（S 修正无实际效果），等 P2 交付后再断言通过性")
    for alpha, expect_pass in [(0.05, True), (0.025, True), (0.01, True)]:
        out = online_var(syn_panel, alpha, "UP-S-log-std", cfg)
        r = syn_panel["r"].to_numpy(float)
        ev = var_tests.evaluate(r, out["var"].to_numpy(float),
                                out["var_is_inf"].to_numpy(bool), alpha)
        assert ev["pass_both"] == expect_pass
    out = online_var(syn_panel, 0.01, "UP-none-lin-std", cfg)
    ev = var_tests.evaluate(syn_panel["r"].to_numpy(float), out["var"].to_numpy(float),
                            out["var_is_inf"].to_numpy(bool), 0.01)
    assert ev["pass_both"] is False


def test_upvar_no_nan_in_test_period(cfg, syn_panel):
    """测试期内 UP-VaR 输出 NaN 的天数为 0"""
    from upvar.online_var import online_var

    panels = {"syn": syn_panel}
    spy = _spy_panel()
    if spy is not None:
        panels["SPY"] = spy
    test_start = cfg.get("test_start", "2020-01-01")
    for name, panel in panels.items():
        mask = panel["date"].astype(str) >= test_start
        for alpha in (0.05, 0.025, 0.01):
            out = online_var(panel, alpha, "UP-S-log-std", cfg)
            n_nan = int(out.loc[mask.values, "var"].isna().sum())
            assert n_nan == 0, (name, alpha, n_nan)


def test_dtaci_raw_and_cap(cfg):
    """DtACI-raw 可输出 inf；DtACI-cap 把 ±inf 换成历史分数最大/最小值"""
    from upvar.online_var import online_var

    panel = _spy_panel()
    assert panel is not None, "需要 data/panel/SPY.csv"
    raw = online_var(panel, 0.01, "DtACI-raw", cfg)
    cap = online_var(panel, 0.01, "DtACI-cap", cfg)
    assert int(raw["var_is_inf"].sum()) > 0
    assert int(cap["var_is_inf"].sum()) == 0
    finite = ~raw["var_is_inf"].to_numpy(bool)
    assert np.allclose(cap["var"].to_numpy(float)[finite], raw["var"].to_numpy(float)[finite],
                       equal_nan=True)


def test_all_methods_no_lookahead(cfg):
    """全部在线方法通过 leakage.check_no_lookahead"""
    from upvar import leakage

    if getattr(leakage.check_no_lookahead, "__is_stub__", False):
        pytest.skip("blocked: P2 check_no_lookahead 仍是占位实现，等 P2 交付后再跑")
    from upvar.online_var import online_var

    panel = _spy_panel()
    for name in ["UP-S-log-std", "UP-none-lin-std", "KT", "KT-S-log",
                 "SFOGD1", "ACI0.01", "DtACI-cap"]:
        assert leakage.check_no_lookahead(
            lambda p, n=name: online_var(p, 0.01, n, cfg), panel, t_cut=1500)
