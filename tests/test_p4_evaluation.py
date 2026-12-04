"""P4 的单元测试：baselines.py、var_tests.py、plots/p4.py。

覆盖执行方案第 6 节 P4 自查清单的全部 6 项要求，以及边界条件与开发集基线检查。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from upvar.baselines import var_garch_t, var_hs, var_riskmetrics
from upvar.io import load_panel, panel_path, var_true_col
from upvar.var_tests import (
    EVAL_KEYS,
    christoffersen_cc,
    christoffersen_ind,
    dm_test,
    evaluate,
    kupiec_pof,
    tick_loss_series,
    traffic_light,
)


def _simulate_garch_t_panel(T=2500, omega=1e-6, a=0.08, b=0.90, nu=5.0, seed=2026) -> pd.DataFrame:
    """按执行方案 5.2 节公式构造带真实参数的 GARCH(1,1)-t 合成 panel。"""
    rng = np.random.default_rng(seed)
    z = stats.t.rvs(df=nu, size=T, random_state=rng) * np.sqrt((nu - 2.0) / nu)
    sig2 = np.empty(T, dtype=float)
    r = np.empty(T, dtype=float)
    sig2[0] = omega / (1.0 - a - b)
    r[0] = np.nan
    for t in range(1, T):
        sig2[t] = sig2[0] if t == 1 else omega + a * (r[t - 1] ** 2) + b * sig2[t - 1]
        r[t] = np.sqrt(sig2[t]) * z[t]
    sig_true = np.sqrt(sig2)
    price = 100.0 * np.exp(np.nancumsum(r))
    df = pd.DataFrame(
        {
            "date": pd.bdate_range("2018-01-01", periods=T),
            "price": price,
            "r": r,
            "R": np.expm1(r),
            "mu_zero": np.zeros(T, dtype=float),
            "mu_ar1": np.zeros(T, dtype=float),
            "sig_ewma": sig_true,
            "sig_garch": sig_true,
            "nu_garch": np.full(T, nu, dtype=float),
            "sig_true": sig_true,
        }
    )
    for alpha in (0.05, 0.025, 0.01):
        df[var_true_col(alpha)] = sig_true * stats.t.ppf(1.0 - alpha, df=nu) * np.sqrt((nu - 2.0) / nu)
    return df


def _check_no_lookahead_panel(pipeline_fn, panel: pd.DataFrame, t_cut: int, n_trials: int = 3) -> bool:
    """优先调用 P2 的 leakage.check_no_lookahead；若仍为占位则用本地严格等价检查。"""
    try:
        from upvar.leakage import check_no_lookahead

        return bool(check_no_lookahead(pipeline_fn, panel, t_cut, n_trials=n_trials))
    except NotImplementedError:
        base = pipeline_fn(panel)
        for trial in range(n_trials):
            rng = np.random.default_rng(777 + trial)
            mod = panel.copy(deep=True)
            n_tail = len(mod) - t_cut
            r_new = rng.normal(0.0, 0.06, size=n_tail)
            mod.iloc[t_cut:, mod.columns.get_loc("r")] = r_new
            mod.iloc[t_cut:, mod.columns.get_loc("R")] = np.expm1(r_new)
            p_prev = float(mod.iloc[t_cut - 1]["price"])
            mod.iloc[t_cut:, mod.columns.get_loc("price")] = p_prev * np.exp(np.cumsum(r_new))
            # 同时扰动 t_cut 之后的预测列，确保 t_cut 之前的输出不受任何未来行影响
            if t_cut + 1 < len(mod):
                for col in ("sig_ewma", "sig_garch", "nu_garch"):
                    if col in mod.columns:
                        mod.iloc[t_cut + 1 :, mod.columns.get_loc(col)] = (
                            mod.iloc[t_cut + 1 :][col].to_numpy(float) * 1.7 + 0.005
                        )
            alt = pipeline_fn(mod)
            pd.testing.assert_series_equal(base.iloc[: t_cut + 1], alt.iloc[: t_cut + 1], check_exact=True)
        return True


def test_garcht_equals_var_true():
    """SYN-garch 上 GARCHt 在给定真实参数时与 var_true 逐位相等。"""
    panel = _simulate_garch_t_panel(T=800, nu=5.0, seed=123)
    for alpha in (0.05, 0.025, 0.01):
        got = var_garch_t(panel, alpha)
        expected = panel[var_true_col(alpha)].rename("var")
        pd.testing.assert_series_equal(got, expected, check_exact=True)


def test_kupiec_size():
    """用 var_true 产生的突破序列跑 1000 次：Kupiec 在 5% 水平的拒绝率落在 3%–7%。"""
    rng = np.random.default_rng(2026)
    alpha = 0.05
    n_days = 1500
    n_rep = 1000
    nu = 5.0
    scale = np.sqrt((nu - 2.0) / nu)
    var_true = stats.t.ppf(1.0 - alpha, df=nu) * scale

    rejections = 0
    for _ in range(n_rep):
        r = stats.t.rvs(df=nu, size=n_days, random_state=rng) * scale
        b = (r < -var_true).astype(int)
        _, p = kupiec_pof(b, alpha)
        if p < 0.05:
            rejections += 1
    rej_rate = rejections / n_rep
    assert 0.03 <= rej_rate <= 0.07, f"Kupiec 经验第一类错误率为 {rej_rate:.4f}，超出 [0.03, 0.07]"


def test_christoffersen_power():
    """扎堆突破的马尔可夫链（突破后再突破概率 0.3）：Christoffersen 拒绝率高于 80%。"""
    rng = np.random.default_rng(2026)
    n_days = 1000
    n_rep = 200
    p11 = 0.30
    # 令平稳突破率约为 0.05：p01 = 0.05 * (1 - p11) / (1 - 0.05)
    p01 = 0.05 * (1.0 - p11) / 0.95

    rejections = 0
    for _ in range(n_rep):
        b = np.zeros(n_days, dtype=int)
        u = rng.random(n_days)
        b[0] = int(u[0] < 0.05)
        for t in range(1, n_days):
            prob = p11 if b[t - 1] == 1 else p01
            b[t] = int(u[t] < prob)
        _, p_ind = christoffersen_ind(b)
        if p_ind < 0.05:
            rejections += 1
    power = rejections / n_rep
    assert power > 0.80, f"Christoffersen 独立性检验功效仅为 {power:.4f}，应 > 0.80"


def test_kupiec_and_christoffersen_edge_cases():
    """边界条件：0 次突破、1 次突破、全突破不返回 NaN，且 CC 满足 LR_cc = LR_pof + LR_ind。"""
    zeros = np.zeros(500, dtype=int)
    lr_pof, p_pof = kupiec_pof(zeros, 0.01)
    assert np.isfinite(lr_pof) and lr_pof > 0.0 and 0.0 <= p_pof <= 1.0
    lr_ind, p_ind = christoffersen_ind(zeros)
    assert lr_ind == 0.0 and p_ind == 1.0
    lr_cc, p_cc = christoffersen_cc(zeros, 0.01)
    assert np.isclose(lr_cc, lr_pof + lr_ind) and 0.0 <= p_cc <= 1.0

    # 单个突破在末尾（n1 == 0）
    tail_one = np.zeros(200, dtype=int)
    tail_one[-1] = 1
    lr_ind_t, p_ind_t = christoffersen_ind(tail_one)
    assert lr_ind_t == 0.0 and p_ind_t == 1.0

    # 正常样本验证 LR_cc == LR_pof + LR_ind
    rng = np.random.default_rng(7)
    b = (rng.random(1000) < 0.03).astype(int)
    lr1, _ = kupiec_pof(b, 0.025)
    lr2, _ = christoffersen_ind(b)
    lr3, p3 = christoffersen_cc(b, 0.025)
    assert np.isclose(lr3, lr1 + lr2)
    assert np.isclose(p3, stats.chi2.sf(lr3, df=2))


def test_traffic_light_blocks():
    """Basel 红绿灯 250 天不重叠分块：绿(0-4)、黄(5-9)、红(>=10)。"""
    b = np.zeros(760, dtype=int)  # 3 个完整 250 天块 + 10 天余数
    b[0:3] = 1                    # 块 0：3 次 -> green
    b[250:257] = 1                # 块 1：7 次 -> yellow
    b[500:512] = 1                # 块 2：12 次 -> red
    tl = traffic_light(b, block=250)
    assert tl == {"green": 1, "yellow": 1, "red": 1}
    assert traffic_light(np.zeros(100, dtype=int), block=250) == {"green": 0, "yellow": 0, "red": 0}


def test_dm_test_sanity():
    """DM：相同损失 p≈1；一组损失整体加 10% 时显著。"""
    rng = np.random.default_rng(42)
    loss_a = rng.exponential(scale=0.002, size=1000)
    stat_same, p_same = dm_test(loss_a, loss_a, hac_lags=5)
    assert stat_same == 0.0 and np.isclose(p_same, 1.0)

    loss_b = loss_a * 1.10
    stat_diff, p_diff = dm_test(loss_a, loss_b, hac_lags=5)
    assert stat_diff < 0.0  # loss_a < loss_b
    assert p_diff < 1e-6


def test_evaluate_keys_and_inf():
    """evaluate 返回 EVAL_KEYS；inf 的 VaR 计入没有突破，tick loss 只在有限值上算。"""
    rng = np.random.default_rng(99)
    n = 1000
    r = rng.normal(0.0, 0.01, size=n)
    var = np.full(n, stats.norm.ppf(0.95) * 0.01)
    # 将前 200 天设为 +inf（哪怕当天大跌也计入没有突破，且不进入 tick loss / VaR 均值）
    r[:200] = -0.50
    var[:200] = np.inf
    var_is_inf = np.isinf(var)

    tl_s = tick_loss_series(r, var, alpha=0.05)
    assert tl_s.iloc[:200].isna().all()
    assert tl_s.iloc[200:].notna().all()
    assert (tl_s.iloc[200:] >= 0.0).all()

    res = evaluate(r, var, var_is_inf, alpha=0.05)
    assert set(res.keys()) == set(EVAL_KEYS)
    assert res["n"] == n
    assert np.isclose(res["inf_share"], 0.2)
    # 前 200 天为 +inf 均无突破
    assert res["n_breach"] == int(np.sum(r[200:] < -var[200:]))
    assert np.isclose(res["avg_var"], stats.norm.ppf(0.95) * 0.01)
    assert np.isclose(res["tick_loss"], float(tl_s.iloc[200:].mean()))
    assert isinstance(res["pass_both"], bool)


def test_baselines_no_lookahead(syn_panel):
    """三个基线都通过防偷看测试（HS250、RM、GARCHt）。"""
    for fn in (
        lambda p: var_hs(p, 0.01, window=250),
        lambda p: var_riskmetrics(p, 0.01),
        lambda p: var_garch_t(p, 0.01),
    ):
        assert _check_no_lookahead_panel(fn, syn_panel, t_cut=400, n_trials=3)


def test_dev_real_data_baselines_sanity(cfg):
    """开发集真实数据自查：三个基线测试期无 NaN，RM 尾部覆盖不足与附录 A 方向一致。"""
    dev_tickers = [t for t in cfg["dev"] if panel_path(t, cfg).exists()]
    if not dev_tickers:
        pytest.skip("开发集 panel 尚未生成")

    rm_passes = 0
    total = 0
    for ticker in dev_tickers:
        panel = load_panel(ticker, cfg)
        in_test = pd.to_datetime(panel["date"]) >= pd.Timestamp(cfg["test_start"])
        for alpha in cfg["alphas"]:
            for fn in (
                lambda p, a=alpha: var_hs(p, a, window=250),
                lambda p, a=alpha: var_riskmetrics(p, a),
                lambda p, a=alpha: var_garch_t(p, a),
            ):
                v = fn(panel)
                assert v.loc[in_test].notna().all(), f"{ticker} a={alpha} 测试期存在 NaN"
                assert (v.loc[in_test] > 0).all()

            v_rm = var_riskmetrics(panel, alpha)
            res = evaluate(
                panel.loc[in_test, "r"].to_numpy(),
                v_rm.loc[in_test].to_numpy(),
                np.zeros(int(in_test.sum()), dtype=bool),
                alpha,
            )
            rm_passes += int(res["pass_both"])
            total += 1
    # 附录 A：开发集+留出集共 24 组 RM 仅通过 7 组；开发集 12 组应明显不足（尾部覆盖不足）
    assert rm_passes < total, f"RM 在开发集 12 组居然全部通过（{rm_passes}/{total}），请核查实现"


def test_p4_plots_all_artifacts_and_determinism(tmp_path, cfg):
    """验证 plots/p4.py 能生成全部表 3/3b/5 和图 4/5/8，且两次运行字节级哈希一致。"""
    from upvar.io import hash_tree, write_csv
    from upvar.plots import p4 as plots_p4

    rng = np.random.default_rng(2026)
    res_dir = tmp_path / "results"
    methods = [
        "UP-S-log-std", "DtACI-raw", "DtACI-cap",
        "SFOGD0.01", "SFOGD0.1", "SFOGD1", "SFOGD10",
        "ACI0.001", "ACI0.01", "ACI0.05",
        "GARCHt", "RM", "HS250",
    ]
    tickers = ["SPY", "BTC-USD"]
    dates = pd.bdate_range("2020-01-01", periods=600)

    # 构造 var/{ticker}.csv
    for tk in tickers:
        vrows = []
        r_vals = rng.normal(0.0, 0.015, size=len(dates))
        for m in ("UP-S-log-std", "RM", "GARCHt", "DtACI-cap", "SFOGD1"):
            v = np.full(len(dates), 0.035 if m != "RM" else 0.028)
            b = (r_vals < -v).astype(int)
            vrows.append(
                pd.DataFrame({
                    "date": dates, "ticker": tk, "alpha": 0.01, "method": m, "vol": "ewma",
                    "var": v, "r": r_vals, "breach": b, "var_is_inf": False,
                })
            )
        write_csv(pd.concat(vrows, ignore_index=True), res_dir / "var" / f"{tk}.csv", "var")

    # 构造 tests/var_tests.csv（含 test 与 covid 危机区间）
    vt_rows = []
    for tk in tickers:
        for a in (0.05, 0.025, 0.01):
            for m in methods:
                for period in ("test", "covid"):
                    n = 1500 if period == "test" else 55
                    inf_sh = (0.20 if a == 0.01 else 0.01) if m == "DtACI-raw" else 0.0
                    br = a * (0.95 if m == "UP-S-log-std" else (1.8 if m in ("RM", "SFOGD0.1") else 1.0))
                    xb = max(0, min(n, int(round(n * br))))
                    vt_rows.append({
                        "ticker": tk, "set": "dev", "alpha": a, "method": m, "vol": "ewma", "period": period,
                        "n": n, "n_breach": xb, "breach_rate": xb / n,
                        "kupiec_p": 0.45 if m not in ("RM", "SFOGD0.1") else 0.001,
                        "christ_ind_p": 0.50, "christ_cc_p": 0.40,
                        "pass_both": m not in ("RM", "SFOGD0.1"),
                        "avg_var": 0.03, "med_var": 0.028, "p95_var": 0.06,
                        "inf_share": inf_sh,
                        "tick_loss": 0.0005 * (1.06 if m == "UP-S-log-std" else (1.0 if m == "SFOGD1" else 1.15)),
                        "max_consec": 2, "tl_green": 5, "tl_yellow": 1, "tl_red": 0,
                    })
    write_csv(pd.DataFrame(vt_rows), res_dir / "tests" / "var_tests.csv", "var_tests")

    # 构造 tests/dm.csv
    dm_rows = []
    for tk in tickers:
        for a in (0.05, 0.025, 0.01):
            for mb in ("DtACI-cap", "SFOGD1", "GARCHt"):
                dm_rows.append({
                    "ticker": tk, "alpha": a, "method_a": "UP-S-log-std", "method_b": mb,
                    "dm_stat": -2.5 if mb != "SFOGD1" else 1.8,
                    "dm_p": 0.012 if mb != "SFOGD1" else 0.072,
                })
    write_csv(pd.DataFrame(dm_rows), res_dir / "tests" / "dm.csv", "dm")

    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"
    res1 = res_dir
    files1 = plots_p4.make(res1, out1 / "figures", cfg)
    h1_figs = hash_tree(out1 / "figures")
    h1_tabs = hash_tree(res1 / "tables")

    files2 = plots_p4.make(res1, out2 / "figures", cfg)
    h2_figs = hash_tree(out2 / "figures")
    h2_tabs = hash_tree(res1 / "tables")

    names = {p.name for p in files1}
    expected = {
        "tab3_main_results.csv", "tab3_main_results.tex",
        "tab3b_crisis_results.csv", "tab3b_crisis_results.tex",
        "tab5_cost_of_tuning_free.csv", "tab5_cost_of_tuning_free.tex",
        "fig4_rolling_breach.pdf", "fig5_dtaci_inf_share.pdf", "fig8_lr_sensitivity.pdf",
    }
    assert expected <= names, f"缺少产出文件：{expected - names}"
    assert h1_figs == h2_figs, "两次运行生成的图文件哈希不一致"
    assert h1_tabs == h2_tabs, "两次运行生成的表文件哈希不一致"

