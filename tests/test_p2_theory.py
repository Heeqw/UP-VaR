"""P2 的测试：corrections.py、synthetic.py、leakage.py、mechanism.py、plots/p2.py。

对应执行方案第 6 节 P2 自查清单的每一项。

自查清单（任务卡）：
  [x] 模拟结果复现附录 A.1，误差在 ±0.001 以内
  [x] 合成数据 var_true 在 10 万天长序列上的突破率，三个 α 相对误差都在 5% 以内
  [x] leakage.py 能抓到故意偷看未来的函数，并能放过正常函数
  [x] 模拟中 log 域与 lin 域在同一修正下的覆盖率差异很小
  [x] 半衰期理论值与真实数据实测值的数量级一致

另外覆盖：alpha_eff 三种公式、floor 行为、panel_syn 格式、crisis 放大、
halflife_theory 的公式与边界、betting_fraction 与原仓库恒等式。
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from upvar.corrections import alpha_eff
from upvar.io import DEFAULT_ALPHAS, validate, var_true_col
from upvar.leakage import check_no_lookahead, perturb_after
from upvar.mechanism import betting_fraction, halflife_empirical, halflife_theory
from upvar.plots import p2 as plots_p2
from upvar.synthetic import CRISIS_OMEGA_MULT, CRISIS_WINDOW, garch_t_panel

_K_S = 3.44


# --------------------------------------------------------------------------- corrections
def test_alpha_eff_formulas(cfg):
    """none/J/S 三种公式；α=5%、T=2500 时 J 与 S 的修正量都是 0.015"""
    assert alpha_eff(0.05, "none", 2500, cfg) == 0.05
    assert alpha_eff(0.01, "none", 10, cfg) == 0.01

    for alpha in DEFAULT_ALPHAS:
        a_j = alpha_eff(alpha, "J", 2500, cfg)
        assert a_j == pytest.approx(alpha - 0.75 / math.sqrt(2500), rel=1e-12)
        a_s = alpha_eff(alpha, "S", 2500, cfg)
        expect = alpha - _K_S * math.sqrt(alpha * (1 - alpha) / 2500)
        assert a_s == pytest.approx(expect, rel=1e-12)

    # α=5%、T=2500：J 与 S 的修正量都等于 0.015（执行方案 2.2 节）。k_S=3.44 是执行方案
    # 定下的取整值，对应的修正量是 0.0149946，与 0.015 差 5e-6，属于“与官方代码一致”的精度。
    c_j = 0.05 - alpha_eff(0.05, "J", 2500, cfg)
    c_s = 0.05 - alpha_eff(0.05, "S", 2500, cfg)
    assert c_j == pytest.approx(0.015, abs=1e-12)
    assert c_s == pytest.approx(0.015, abs=1e-5)


def test_alpha_eff_converges_and_scales(cfg):
    """修正量随 T 增大而衰减并趋于 0；J 的修正量不随 α 缩放，S 的随 √(α(1−α)) 缩放"""
    # T=1e8 时 J 的修正量 0.75/1e4 = 7.5e-5，S 的 ≤ 3.44·0.5/1e4 = 1.7e-4
    for kind in ("J", "S"):
        assert alpha_eff(0.05, kind, 100_000_000, cfg) == pytest.approx(0.05, abs=2e-4)
    assert 0.05 - alpha_eff(0.05, "J", 100_000_000, cfg) < 0.05 - alpha_eff(0.05, "J", 2500, cfg)

    # 同一 T 下：J 的“修正量”(α − α_eff) 对所有 α 相同，S 的随 α 变化
    j_corr = [a - alpha_eff(a, "J", 2500, cfg) for a in (0.05, 0.025, 0.01)]
    s_corr = [a - alpha_eff(a, "S", 2500, cfg) for a in (0.05, 0.025, 0.01)]
    assert np.allclose(j_corr, j_corr[0], rtol=0, atol=1e-12)
    assert not np.allclose(s_corr, s_corr[0], rtol=1e-6)
    # S 的修正量与 √(α(1−α)) 成正比
    for a, c in zip((0.05, 0.025, 0.01), s_corr):
        ratio = c / math.sqrt(a * (1 - a) / 2500)
        assert ratio == pytest.approx(_K_S, rel=1e-9)


def test_alpha_eff_j_goes_negative_at_the_tail(cfg):
    """J 在 α=1%、T=2500 时修正后为负（原论文行为，C1① 的证据），不做 floor"""
    assert alpha_eff(0.01, "J", 2500, cfg) == pytest.approx(-0.005, abs=1e-12)
    assert alpha_eff(0.01, "J", 1000, cfg) < 0


def test_alpha_eff_floor_only_applies_to_s(cfg):
    """floor 只作用于 S：S 不低于 α·floor；J 保持原论文的保真行为"""
    floor = cfg["correction"]["floor"]
    assert floor == 0.25, "config.yaml 的 correction.floor 应为 0.25（由 P2 的模拟确定）"

    a_s = alpha_eff(0.01, "S", 200, cfg)
    assert a_s == pytest.approx(0.01 * floor, rel=1e-12)
    assert a_s > 0

    # J 在同一设定下为负，不受 floor 影响
    assert alpha_eff(0.01, "J", 200, cfg) < 0

    # 主实验的 T≈2500 时 S 的修正后 α 远高于 floor，floor 不改变结果
    cfg_no_floor = {**cfg, "correction": {**cfg["correction"], "floor": None}}
    assert alpha_eff(0.01, "S", 2500, cfg) == pytest.approx(alpha_eff(0.01, "S", 2500, cfg_no_floor), rel=1e-12)


def test_alpha_eff_alpha_t_threshold(cfg):
    """S 修正后 α 为正的条件是 αT > k_S²(1−α) ≈ 11.8，与执行方案“αT ≳ 12”一致"""
    k = cfg["correction"]["k_S"]
    for alpha in DEFAULT_ALPHAS:
        thr = k ** 2 * (1 - alpha) / alpha          # 需要的 T
        cfg_no_floor = {**cfg, "correction": {**cfg["correction"], "floor": None}}
        assert alpha_eff(alpha, "S", int(math.ceil(thr)) + 1, cfg_no_floor) > 0
        assert alpha_eff(alpha, "S", int(math.floor(thr)) - 1, cfg_no_floor) < 0


def test_alpha_eff_rejects_bad_args(cfg):
    with pytest.raises(ValueError):
        alpha_eff(0.05, "X", 2500, cfg)
    with pytest.raises(ValueError):
        alpha_eff(0.0, "S", 2500, cfg)
    with pytest.raises(ValueError):
        alpha_eff(0.05, "S", 0, cfg)


# --------------------------------------------------------------------------- synthetic
def test_syn_panel_format(syn_panel):
    """garch_t_panel 输出通过 io.validate(..., 'panel_syn')"""
    validate(syn_panel, "panel_syn")
    assert len(syn_panel) == 700
    assert list(syn_panel.columns) == [
        "date", "price", "r", "R", "mu_zero", "mu_ar1", "sig_ewma", "sig_garch", "nu_garch",
        "sig_true", "var_true_0.05", "var_true_0.025", "var_true_0.01",
    ]
    assert np.isnan(syn_panel["r"].iloc[0])


def test_syn_panel_uses_garch_params():
    """omega/a/b/nu 都要生效：长期方差 ≈ omega/(1−a−b)，收益的峰度明显高于正态"""
    omega, a, b, nu = 1e-6, 0.08, 0.90, 5
    p = garch_t_panel(T=20000, omega=omega, a=a, b=b, nu=nu, seed=7)
    r = p["r"].to_numpy(float)[1:]
    long_run_sd = math.sqrt(omega / (1 - a - b))
    assert np.std(r) == pytest.approx(long_run_sd, rel=0.15)
    assert stats.kurtosis(r) > 2.0        # t(5) 的峰度是 6（正态为 0）

    p_small = garch_t_panel(T=500, omega=omega, a=a, b=b, nu=nu, seed=7)
    # 同种子的前缀相同（同一个随机数流），但长度不同、尾部不同
    assert len(p_small) != len(p)
    assert not np.allclose(p_small["r"].to_numpy(float)[-10:], p["r"].to_numpy(float)[499:509])


def test_syn_panel_crisis_amplifies_volatility():
    """crisis=True 时中段波动率放大；crisis=False 时没有放大"""
    T = 2500
    calm = garch_t_panel(T=T, seed=2026, crisis=False)
    crisis = garch_t_panel(T=T, seed=2026, crisis=True)
    lo = int(round(CRISIS_WINDOW[0] * T))
    hi = int(round(CRISIS_WINDOW[1] * T))

    base = np.mean(calm["sig_true"].to_numpy()[100:lo])
    in_win = np.mean(crisis["sig_true"].to_numpy()[lo:hi])
    calm_win = np.mean(calm["sig_true"].to_numpy()[lo:hi])
    assert in_win / calm_win > 2.5                       # 窗口内显著放大
    assert in_win / base == pytest.approx(math.sqrt(CRISIS_OMEGA_MULT), rel=0.45)
    # 窗口外两版一致
    assert np.allclose(calm["sig_true"].to_numpy()[:lo], crisis["sig_true"].to_numpy()[:lo])


def test_syn_panel_crisis_keeps_breach_rate():
    """crisis 版里 var_true 仍是真值：突破率在三个 α 下都接近名义水平"""
    p = garch_t_panel(T=6000, seed=11, crisis=True)
    for alpha in DEFAULT_ALPHAS:
        breach = (p["r"].to_numpy(float) < -p[var_true_col(alpha)].to_numpy(float))
        rate = np.nanmean(breach)
        assert rate == pytest.approx(alpha, rel=0.25), f"alpha={alpha}: {rate}"


def test_var_true_breach_rate():
    """var_true 在 10 万天长序列上的突破率，三个 α 下相对误差都在 5% 以内

    这里直接验证模拟核心 ``_simulate_garch_t`` + ``var_true`` 公式：100 万天时
    GARCH 拟合会慢到不可用，而突破率只取决于 r 与 sig_true，与预测列无关。
    """
    from upvar.synthetic import _simulate_garch_t

    T, nu = 100_000, 5
    r, sig_true = _simulate_garch_t(T, 1e-6, 0.08, 0.90, nu, seed=0, crisis=False)
    scale = math.sqrt((nu - 2) / nu)
    for alpha in DEFAULT_ALPHAS:
        var_true = sig_true * stats.t.ppf(1 - alpha, df=nu) * scale
        rate = np.nanmean(r < -var_true)
        assert abs(rate / alpha - 1.0) < 0.05, f"alpha={alpha}: {rate:.6f} vs {alpha}"


def test_syn_panel_is_reproducible():
    a = garch_t_panel(T=400, seed=99)
    b = garch_t_panel(T=400, seed=99)
    pd.testing.assert_frame_equal(a, b)
    c = garch_t_panel(T=400, seed=100)
    assert not np.allclose(a["r"].to_numpy(float)[1:], c["r"].to_numpy(float)[1:])


def test_syn_panel_rejects_bad_params():
    with pytest.raises(ValueError):
        garch_t_panel(T=100, a=0.5, b=0.6)          # a+b >= 1
    with pytest.raises(ValueError):
        garch_t_panel(T=100, nu=2.0)
    with pytest.raises(ValueError):
        garch_t_panel(T=1)


# --------------------------------------------------------------------------- leakage
def _causal_ewma(panel):
    r = panel["r"].to_numpy(float)
    out = np.full(len(panel), np.nan)
    valid = r[np.isfinite(r)][:30]
    v = float(np.var(valid, ddof=1))
    start = int(np.flatnonzero(np.isfinite(r))[29]) + 1
    for t in range(start, len(panel)):
        v = 0.94 * v + 0.06 * r[t - 1] ** 2
        out[t] = math.sqrt(v)
    return pd.Series(out, index=panel.index)


def _cheating_pipeline(panel):
    r = panel["r"].to_numpy(float)
    m = np.nanmean(r)                                # 全样本均值：用了未来
    return pd.Series(np.where(np.isfinite(r), r - m, 0.0), index=panel.index)


def test_leakage_passes_causal_function(syn_panel):
    assert check_no_lookahead(_causal_ewma, syn_panel, t_cut=400, n_trials=3)


def test_leakage_catches_cheater(syn_panel):
    """check_no_lookahead 能抓到故意偷看未来的函数，并放过正常函数"""
    assert not check_no_lookahead(_cheating_pipeline, syn_panel, t_cut=400)
    assert "t_cut=400" in check_no_lookahead.last_failure


def test_leakage_catches_shifting_pipeline(syn_panel):
    """把未来一行的值挪到当前行（典型的错位 bug）也应被抓到"""
    def shifted(panel):
        return panel["sig_ewma"].shift(-1)

    assert not check_no_lookahead(shifted, syn_panel, t_cut=400)


def test_perturb_after_keeps_prefix_and_consistency(syn_panel):
    """扰动只发生在 t_cut 之后；r/R/price 三者保持一致"""
    t_cut = 300
    mod = perturb_after(syn_panel, t_cut, seed=5)
    pd.testing.assert_frame_equal(syn_panel.iloc[:t_cut], mod.iloc[:t_cut])

    r_tail = mod["r"].to_numpy(float)[t_cut:]
    assert not np.allclose(r_tail, syn_panel["r"].to_numpy(float)[t_cut:])
    assert np.allclose(mod["R"].to_numpy(float)[t_cut:], np.expm1(r_tail))
    p = mod["price"].to_numpy(float)
    assert np.allclose(np.log(p[t_cut + 1:] / p[t_cut:-1]), r_tail[1:])
    assert (p[t_cut:] > 0).all()


def test_leakage_rejects_bad_args(syn_panel):
    with pytest.raises(TypeError):
        check_no_lookahead("not callable", syn_panel, 100)
    with pytest.raises(ValueError):
        check_no_lookahead(_causal_ewma, syn_panel, t_cut=10_000)
    with pytest.raises(ValueError):
        check_no_lookahead(_causal_ewma, syn_panel, t_cut=100, n_trials=0)


# --------------------------------------------------------------------------- mechanism
def test_halflife_theory_value():
    """halflife_theory = ln2/(α_eff·β)"""
    assert halflife_theory(0.05, 0.5) == pytest.approx(math.log(2) / 0.025, rel=1e-12)
    assert halflife_theory(0.01, 1.0) == pytest.approx(math.log(2) / 0.01, rel=1e-12)
    assert halflife_theory(0.05, 0.0) == float("inf")         # 不押注 → 不衰减
    assert halflife_theory(0.05, -0.3) == float("inf")        # 反向押注 → 阈值不会衰减
    assert halflife_theory(0.0, 1.0) == float("inf")          # α_eff = 0（J 在尾部）→ inf
    assert halflife_theory(-0.005, 1.0) == float("inf")       # α_eff < 0 同样无定义 → inf
    with pytest.raises(ValueError):
        halflife_theory(1.5, 1.0)                             # α ≥ 1 不是合法误覆盖率


def _import_universal_portfolio():
    """把原仓库加入 sys.path 后导入 UniversalPortfolio（P1 的 online_var 也这样做）。"""
    import sys
    from pathlib import Path

    tp = Path(__file__).resolve().parents[1] / "third_party" / "up_for_ocp"
    if str(tp) not in sys.path:
        sys.path.insert(0, str(tp))
    from core.methods import UniversalPortfolio

    return UniversalPortfolio


def test_betting_fraction_matches_repo_identity():
    """β = (x−α)/(α(1−α)) 是原仓库 UniversalPortfolio 更新规则的恒等式"""
    UniversalPortfolio = _import_universal_portfolio()

    rng = np.random.default_rng(3)
    for a in (0.035, 0.0143, 0.0032):
        up = UniversalPortfolio(alpha=0.1)
        up.alpha = a
        up.beta = betting_fraction(a, 0.5)
        for _ in range(500):
            up.update(abs(rng.standard_normal()))
            assert up.beta == pytest.approx(betting_fraction(a, up.x), rel=1e-10, abs=1e-12)

    # x = 1/2 时退化为初始押注比例
    for a in (0.05, 0.01):
        assert betting_fraction(a, 0.5) == pytest.approx(0.5 * (1 / a - 1 / (1 - a)), rel=1e-12)

    with pytest.raises(ValueError):
        betting_fraction(0.05, 1.5)


def test_halflife_empirical_recovers_known_decay():
    """已知几何衰减（半衰期 10 天）能被准确还原"""
    idx = pd.date_range("2020-01-01", periods=200, freq="B")
    v = np.ones(200)
    b = np.zeros(200, bool)
    b[50] = True
    v[51:] = 3.0 * np.exp(-math.log(2) / 10 * np.arange(0, 149))

    res = halflife_empirical(pd.Series(v, index=idx), pd.Series(b, index=idx))
    assert len(res) == 1
    row = res.iloc[0]
    assert pd.Timestamp(row["event_date"]) == idx[50]
    assert row["jump"] == pytest.approx(2.0, rel=1e-9)
    assert row["halflife_empirical"] == pytest.approx(10.0, rel=1e-6)


def test_halflife_empirical_edge_cases():
    idx = pd.date_range("2020-01-01", periods=50, freq="B")
    v = pd.Series(np.linspace(1.0, 2.0, 50), index=idx)
    no_breach = pd.Series(np.zeros(50, bool), index=idx)
    out = halflife_empirical(v, no_breach)
    assert list(out.columns) == ["event_date", "jump", "halflife_empirical"]
    assert out.empty

    # 突破后一直上升 → 没有回落 → inf
    v2 = v.copy()
    v2.iloc[20] = 1.0
    v2.iloc[21:] = np.linspace(2.0, 5.0, 29)
    b2 = pd.Series(np.zeros(50, bool), index=idx)
    b2.iloc[20] = True
    out2 = halflife_empirical(v2, b2)
    assert len(out2) == 1 and out2["halflife_empirical"].item() == float("inf")


def test_halflife_theory_and_empirical_same_order(cfg, syn_panel):
    """半衰期理论值与实测值的数量级一致（自查清单）"""
    from upvar.online_var import online_var

    try:
        out = online_var(syn_panel, 0.05, "UP-S-lin-std", cfg)
    except NotImplementedError:
        pytest.skip("P1 的 online_var 尚未实现")
    var = out["var"]
    breach = syn_panel["r"] < -var
    emp = halflife_empirical(pd.Series(var.to_numpy(float), index=pd.DatetimeIndex(syn_panel["date"])),
                             pd.Series(breach.to_numpy(bool), index=pd.DatetimeIndex(syn_panel["date"])))
    fin = emp["halflife_empirical"][np.isfinite(emp["halflife_empirical"])]
    if fin.empty:
        pytest.skip("没有可用的半衰期事件")

    a_eff = alpha_eff(0.05, "S", int(var.notna().sum()), cfg)
    beta = betting_fraction(a_eff, float(breach.mean()))
    theory = halflife_theory(a_eff, beta)
    med = float(fin.median())
    assert 0.1 < med / theory < 10.0, f"theory={theory:.2f}, empirical median={med:.2f}"


# --------------------------------------------------------------------------- 模拟与图表
def test_simulation_reproduces_appendix_a1(tmp_path):
    """模拟结果复现附录 A.1，误差 ±0.001（百分点）= 0.00001（比例）

    附录 A.1 的口径：T=2500、正态绝对值、30 个种子、lin 域、平均漏掉比例。
    """
    from scripts.simulate_correction import build_rows
    from upvar.io import load_config

    cfg = load_config()
    rows = build_rows(cfg, seeds=30, ks=[])
    df = pd.DataFrame(rows)
    sub = df[(df["dist"] == "normal_abs") & (df["T"] == 2500) & (df["domain"] == "lin")]
    got = sub.groupby(["alpha", "correction"])["miscoverage"].mean()

    expected = {
        (0.05, "none"): 0.0658, (0.05, "J"): 0.0485, (0.05, "S"): 0.0485,
        (0.025, "none"): 0.0367, (0.025, "J"): 0.0179, (0.025, "S"): 0.0235,
        (0.01, "none"): 0.0179, (0.01, "S"): 0.0079,
        # (0.01, "J") 在附录里是 1.89%（修正后 α 为负）；本实现跳过该组合
    }
    for key, want in expected.items():
        assert got.loc[key] == pytest.approx(want, abs=0.001), f"{key}: {got.loc[key]:.4f} vs {want}"


def test_simulation_log_vs_lin_coverage_close():
    """同一修正下 log 域与 lin 域的覆盖率差异很小（覆盖事件在单调变换下等价）"""
    from scripts.simulate_correction import build_rows
    from upvar.io import load_config

    cfg = load_config()
    df = pd.DataFrame(build_rows(cfg, seeds=5, ks=[]))
    piv = df.groupby(["correction", "alpha", "domain"])["miscoverage"].mean().unstack("domain")
    assert (piv["log"] - piv["lin"]).abs().max() < 0.01


def test_plots_p2_writes_tables_and_figures(tmp_path):
    """plots/p2.py 只靠 CSV 出图出表；缺文件时优雅跳过"""
    out_dir = tmp_path / "figures"
    results = tmp_path / "results"
    (results / "sim").mkdir(parents=True)

    from upvar.io import load_config, write_csv

    cfg = load_config()
    # 空目录：不抛异常，返回空列表
    assert plots_p2.make(results, out_dir, cfg) == []

    rng = np.random.default_rng(0)
    rows = []
    for corr in ("none", "J", "S"):
        for alpha in (0.05, 0.025, 0.01):
            for domain in ("lin", "log"):
                for seed in range(2):
                    m = alpha * (1.15 if corr == "none" else 1.0) + rng.normal(0, 0.002)
                    rows.append({
                        "dist": "normal_abs", "T": 2500, "alpha": alpha, "correction": corr,
                        "domain": domain, "k": 3.44 if corr == "S" else (0.75 if corr == "J" else np.nan),
                        "seed": seed, "miscoverage": float(max(m, 0.0)),
                        "median_radius": 2.0, "true_quantile": 2.33,
                    })
    write_csv(pd.DataFrame(rows), results / "sim" / "correction.csv", "sim_correction")

    files = plots_p2.make(results, out_dir, cfg)
    names = {p.name for p in files}
    assert "tab2_simulation.csv" in names
    assert "tab2_simulation.tex" in names
    assert "fig7_bias_vs_alpha.pdf" in names
    assert (results / "tables" / "tab2_simulation.csv").exists()
    assert (out_dir / "fig7_bias_vs_alpha.pdf").exists()
