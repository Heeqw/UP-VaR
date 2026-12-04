"""P3 的单元测试：data.py、forecasters.py、plots/p3.py。

覆盖执行方案第 6 节 P3 自查清单的全部 6 项要求。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from upvar.forecasters import _fit_garch11_t, mean_forecast, vol_forecast
from upvar.io import load_panel, panel_path, validate
from upvar.plots import p3 as plots_p3


def _simulate_garch_t(T=2500, omega=1e-6, a=0.08, b=0.90, nu=5.0, seed=42):
    """按执行方案 5.2 节公式生成真实 GARCH(1,1)-t 对数收益与真实波动率。"""
    rng = np.random.default_rng(seed)
    z = stats.t.rvs(df=nu, size=T, random_state=rng) * np.sqrt((nu - 2.0) / nu)
    sig2 = np.empty(T, dtype=float)
    r = np.empty(T, dtype=float)
    sig2[0] = omega / (1.0 - a - b)
    r[0] = np.nan
    for t in range(1, T):
        if t == 1:
            sig2[t] = sig2[0]
        else:
            sig2[t] = omega + a * (r[t - 1] ** 2) + b * sig2[t - 1]
        r[t] = np.sqrt(sig2[t]) * z[t]
    return pd.Series(r), np.sqrt(sig2)


def _assert_no_lookahead(fn, r_series: pd.Series, t_cut: int, n_trials: int = 3) -> None:
    """严格防偷看检验：改写 t_cut 及之后的收益，验证 <= t_cut 逐位相等。"""
    base = fn(r_series)
    for seed in range(n_trials):
        rng = np.random.default_rng(1000 + seed)
        r_mod = r_series.copy()
        r_mod.iloc[t_cut:] = rng.normal(0.0, 0.05, size=len(r_mod) - t_cut)
        alt = fn(r_mod)
        if isinstance(base, pd.DataFrame):
            pd.testing.assert_frame_equal(
                base.iloc[: t_cut + 1], alt.iloc[: t_cut + 1], check_exact=True
            )
        else:
            pd.testing.assert_series_equal(
                base.iloc[: t_cut + 1], alt.iloc[: t_cut + 1], check_exact=True
            )


def test_panel_dates_and_rows(cfg):
    """日期升序不重复；测试期内没有 NaN；每年行数：美股约 252、BTC/ETH 约 365、沪深 300 约 242。"""
    tickers = cfg["dev"] + cfg["heldout"]
    existing = [t for t in tickers if panel_path(t, cfg).exists()]
    assert "SPY" in existing, "至少应存在 SPY 的 panel（data/panel/SPY.csv）"

    for t in existing:
        panel = load_panel(t, cfg)
        validate(panel, "panel", test_start=cfg["test_start"])
        dates = pd.to_datetime(panel["date"])
        assert dates.is_monotonic_increasing
        assert not dates.duplicated().any()

        in_test = dates >= pd.Timestamp(cfg["test_start"])
        assert in_test.sum() > 1000
        for col in ("price", "r", "R", "mu_zero", "mu_ar1", "sig_ewma", "sig_garch", "nu_garch"):
            assert panel.loc[in_test, col].notna().all(), f"{t} 测试期 {col} 存在 NaN"

        years = (dates.iloc[-1] - dates.iloc[0]).days / 365.25
        obs_per_year = len(panel) / years
        if t.endswith("-USD"):
            assert 360 <= obs_per_year <= 367, f"{t} 每年行数异常：{obs_per_year:.1f}"
        elif t == "CSI300":
            assert 235 <= obs_per_year <= 250, f"{t} 每年行数异常：{obs_per_year:.1f}"
        else:
            assert 245 <= obs_per_year <= 258, f"{t} 每年行数异常：{obs_per_year:.1f}"


def test_spy_sanity(cfg):
    """SPY 日收益标准差约 1%；sig_ewma 在 2020 年 3 月明显飙升。"""
    panel = load_panel("SPY", cfg)
    dates = pd.to_datetime(panel["date"])
    in_test = dates >= pd.Timestamp(cfg["test_start"])

    r_std = float(panel.loc[in_test, "r"].std(ddof=1))
    assert 0.007 <= r_std <= 0.016, f"SPY 测试期日收益标准差异常：{r_std:.4f}"

    sig_test = panel.loc[in_test, "sig_ewma"]
    in_mar2020 = (dates >= pd.Timestamp("2020-03-01")) & (dates <= pd.Timestamp("2020-04-15"))
    peak_covid = float(panel.loc[in_mar2020, "sig_ewma"].max())
    med_sig = float(sig_test.median())
    assert peak_covid > 0.03, f"SPY 2020-03 EWMA 峰值过低：{peak_covid:.4f}"
    assert peak_covid > 2.5 * med_sig, f"SPY 2020-03 EWMA 未明显飙升：{peak_covid:.4f} vs median {med_sig:.4f}"


def test_standardized_residual_std(cfg):
    """标准化残差在测试期的标准差落在 0.9–1.15。"""
    tickers = [t for t in (cfg["dev"] + cfg["heldout"]) if panel_path(t, cfg).exists()]
    assert tickers, "未找到任何真实资产 panel"

    for t in tickers:
        panel = load_panel(t, cfg)
        in_test = pd.to_datetime(panel["date"]) >= pd.Timestamp(cfg["test_start"])
        z_ewma = (panel.loc[in_test, "r"] - panel.loc[in_test, "mu_zero"]) / panel.loc[in_test, "sig_ewma"]
        z_ewma_std = float(z_ewma.std(ddof=1))
        assert 0.90 <= z_ewma_std <= 1.15, f"{t} EWMA 标准化残差标准差 {z_ewma_std:.4f} 超出 [0.90, 1.15]"

        z_garch = (panel.loc[in_test, "r"] - panel.loc[in_test, "mu_zero"]) / panel.loc[in_test, "sig_garch"]
        z_garch_std = float(z_garch.std(ddof=1))
        assert 0.85 <= z_garch_std <= 1.20, f"{t} GARCH 标准化残差标准差 {z_garch_std:.4f} 超出合理区间"


def test_garch_recovers_syn_params():
    """在合成数据上估计 GARCH(1,1)-t，参数接近真实值（a=0.08、b=0.90、ν=5）。"""
    r_syn, sig_true = _simulate_garch_t(T=2500, omega=1e-6, a=0.08, b=0.90, nu=5.0, seed=42)

    fitted = _fit_garch11_t(r_syn.dropna().to_numpy(dtype=float) * 100.0)
    assert fitted is not None
    omega_s, alpha_hat, beta_hat, nu_hat, _ = fitted
    assert abs(alpha_hat - 0.08) < 0.03, f"alpha 估计偏差过大：{alpha_hat:.4f}"
    assert abs(beta_hat - 0.90) < 0.04, f"beta 估计偏差过大：{beta_hat:.4f}"
    assert abs(nu_hat - 5.0) < 1.5, f"nu 估计偏差过大：{nu_hat:.4f}"

    garch_df = vol_forecast(r_syn, "garch", refit_every=50)
    valid = garch_df["sig"].notna().to_numpy()
    corr_all = float(np.corrcoef(garch_df["sig"].to_numpy()[valid], sig_true[valid])[0, 1])
    post_warmup = valid & (np.arange(len(r_syn)) >= 500)
    corr_test = float(np.corrcoef(garch_df["sig"].to_numpy()[post_warmup], sig_true[post_warmup])[0, 1])
    med_rel_err = float(
        np.median(np.abs(garch_df["sig"].to_numpy()[post_warmup] - sig_true[post_warmup]) / sig_true[post_warmup])
    )
    assert corr_all > 0.92, f"全样本 sig_garch 相关性偏低：{corr_all:.4f}"
    assert corr_test > 0.95, f"测试期 sig_garch 与真实波动率相关性偏低：{corr_test:.4f}"
    assert med_rel_err < 0.08, f"测试期 sig_garch 相对误差偏高：{med_rel_err:.4f}"


def test_ewma_hand_example():
    """EWMA 与 AR(1) 手算小例子；所有预测函数通过防偷看测试。"""
    rng = np.random.default_rng(7)
    r_vals = np.concatenate([[np.nan], rng.normal(0.0, 0.015, size=34)])
    r_s = pd.Series(r_vals)
    lam = 0.94

    ewma = vol_forecast(r_s, "ewma", lam=lam)
    assert ewma["nu"].isna().all()
    assert ewma["sig"].iloc[:31].isna().all()

    v_expected = float(np.var(r_vals[1:31], ddof=1))
    assert np.isclose(ewma["sig"].iloc[31], np.sqrt(v_expected), rtol=1e-12, atol=1e-15)
    for t in range(32, len(r_vals)):
        v_expected = lam * v_expected + (1.0 - lam) * (r_vals[t - 1] ** 2)
        assert np.isclose(ewma["sig"].iloc[t], np.sqrt(v_expected), rtol=1e-12, atol=1e-15)

    # AR(1) 手算验证（第 32 行仅使用 r[1:32]）
    ar1 = mean_forecast(r_s, "ar1", window=30)
    x = r_vals[1:31]
    y = r_vals[2:32]
    phi = np.cov(x, y, ddof=0)[0, 1] / np.var(x, ddof=0)
    c = np.mean(y) - phi * np.mean(x)
    assert np.isclose(ar1.iloc[32], c + phi * r_vals[31], rtol=1e-12, atol=1e-15)

    # 严格防偷看测试（覆盖全部 4 个预测器）
    r_long, _ = _simulate_garch_t(T=420, seed=123)
    t_cut = 320
    _assert_no_lookahead(lambda s: mean_forecast(s, "zero"), r_long, t_cut)
    _assert_no_lookahead(lambda s: mean_forecast(s, "ar1", window=100), r_long, t_cut)
    _assert_no_lookahead(lambda s: vol_forecast(s, "ewma", lam=0.94), r_long, t_cut)
    _assert_no_lookahead(lambda s: vol_forecast(s, "garch", refit_every=20), r_long, t_cut)

    # 若 P2 已实现 leakage.check_no_lookahead，额外用全组工具再测一遍
    try:
        from upvar.leakage import check_no_lookahead
        panel_mini = pd.DataFrame({
            "date": pd.bdate_range("2018-01-01", periods=len(r_long)),
            "price": 100.0 * np.exp(np.nancumsum(r_long.to_numpy())),
            "r": r_long.to_numpy(),
            "R": np.expm1(r_long.to_numpy()),
        })
        assert check_no_lookahead(lambda p: vol_forecast(p["r"], "ewma", lam=0.94), panel_mini, t_cut)
    except NotImplementedError:
        pass


def test_ewma_matches_pilot(cfg, tmp_path: Path):
    """开发集 EWMA 与标准 RiskMetrics（λ=0.94、前 30 日方差初值）严格一致；表 1 确定性生成。"""
    lam = cfg["forecast"]["ewma_lambda"]
    for t in cfg["dev"]:
        if not panel_path(t, cfg).exists():
            continue
        panel = load_panel(t, cfg)
        r = panel["r"].to_numpy(dtype=float)

        # 独立按定义重算 RiskMetrics EWMA 递推
        v = float(np.var(r[1:31], ddof=1))
        ref = np.full(len(r), np.nan, dtype=float)
        ref[31] = np.sqrt(v)
        for i in range(32, len(r)):
            v = lam * v + (1.0 - lam) * (r[i - 1] ** 2)
            ref[i] = np.sqrt(v)

        np.testing.assert_allclose(panel["sig_ewma"].to_numpy(dtype=float), ref, rtol=1e-12, atol=1e-15, equal_nan=True)

    # 表 1 生成与确定性（两次运行哈希一致）
    out1 = plots_p3.make(tmp_path / "r1", tmp_path / "r1" / "figures", cfg)
    out2 = plots_p3.make(tmp_path / "r2", tmp_path / "r2" / "figures", cfg)
    assert len(out1) == 2 and len(out2) == 2
    for f1, f2 in zip(out1, out2):
        assert f1.read_bytes() == f2.read_bytes(), f"{f1.name} 两次运行输出不一致"
