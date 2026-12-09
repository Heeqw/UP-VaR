"""E7 仓位控制（P5，可选）的自查。执行方案 2.5 节。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from upvar import strategy as S


def test_kappa_is_z_times_sigma():
    assert S.kappa_from_sigma_target(0.01, 0.02) == pytest.approx(norm.ppf(0.99) * 0.02)
    with pytest.raises(ValueError):
        S.kappa_from_sigma_target(0.0, 0.02)
    with pytest.raises(ValueError):
        S.kappa_from_sigma_target(0.01, 0.0)


def test_weights_edge_cases():
    w = S.weights_from_var(pd.Series([0.02, np.inf, np.nan, -0.01, 1e-4, 0.0]), kappa=0.01, w_max=1.0)
    assert w[0] == pytest.approx(0.5)
    assert w[1] == 0.0                      # +inf VaR → 空仓
    assert np.isnan(w[2])                   # 还没有预测
    assert w[3] == 1.0 and w[5] == 1.0      # VaR ≤ 0 → 预算不起作用
    assert w[4] == 1.0                      # 截到 w_max


def test_rm_var_sizing_equals_vol_targeting(cfg, syn_panel):
    """按 RM 的 VaR 控制仓位 ≡ 按波动率调仓：w_t = min(1, σ_target/σ̂_t)。"""
    alpha = 0.01
    var_rm = norm.ppf(1 - alpha) * syn_panel["sig_ewma"]          # μ̂ = 0 时 RM 的 VaR
    bt = S.backtest(syn_panel, var_rm, alpha, cfg, cost_bps=0.0)
    sig_t = S.sigma_target_from_panel(syn_panel, cfg)
    sig = syn_panel.set_index("date").loc[bt["date"], "sig_ewma"].to_numpy(float)
    expected = np.minimum(1.0, sig_t / sig)
    ok = np.isfinite(expected)
    np.testing.assert_allclose(bt["w"].to_numpy(float)[ok], expected[ok], rtol=1e-12)


def test_net_formula_and_costs(cfg, syn_panel):
    alpha = 0.05
    var = norm.ppf(1 - alpha) * syn_panel["sig_ewma"]
    bt0 = S.backtest(syn_panel, var, alpha, cfg, cost_bps=0.0)
    bt10 = S.backtest(syn_panel, var, alpha, cfg, cost_bps=10.0)
    assert list(bt10.columns) == ["date", "w", "R", "cost", "net"]
    w = bt10["w"].to_numpy(float)
    w_prev = pd.Series(w).ffill().shift(1).fillna(0.0).to_numpy(float)
    np.testing.assert_allclose(bt10["cost"], 10e-4 * np.abs(w - w_prev), equal_nan=True)
    np.testing.assert_allclose(bt10["net"], bt0["net"] - bt10["cost"], equal_nan=True)
    assert (bt10["cost"].dropna() >= 0).all()


def test_perf_on_known_series():
    net = pd.Series([0.01, -0.02, 0.03, -0.01])
    p = S.perf(net)
    assert p["ann_return"] == pytest.approx(np.mean(net) * 252)
    assert p["ann_vol"] == pytest.approx(np.std(net, ddof=1) * np.sqrt(252))
    wealth = np.cumprod(1 + net.to_numpy())
    assert p["max_drawdown"] == pytest.approx(1 - wealth[1] / wealth[0])
    df = pd.DataFrame({"w": [0.5, 1.0, 1.0, 0.0], "net": net})
    assert S.perf(df)["turnover"] == pytest.approx((0.5 + 0 + 1.0) / 3 * 252)


def test_strategy_has_no_lookahead(cfg, syn_panel):
    """σ_target 只用预热期，所以截断点放在测试期内。"""
    from upvar.baselines import var_riskmetrics
    from upvar.leakage import check_no_lookahead

    def pipeline(p):
        bt = S.backtest(p, var_riskmetrics(p, 0.01), 0.01, cfg, cost_bps=10.0)
        return p[["date"]].merge(bt, on="date", how="left")[["w", "cost", "net"]]

    first_test = int(np.argmax(pd.to_datetime(syn_panel["date"]) >= pd.Timestamp(cfg["test_start"])))
    t_cut = first_test + (len(syn_panel) - first_test) // 2
    assert check_no_lookahead(pipeline, syn_panel, t_cut), getattr(check_no_lookahead, "last_failure", "")
