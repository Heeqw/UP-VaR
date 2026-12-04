"""接口冻结检查（P5）。执行方案 4.8 节：M0 之后不能单方面改函数签名和文件格式。

这里的签名逐字取自执行方案第 6 节。确实需要改时：先在群里说明，再在同一个 PR 里改这个文件，由 P5 审阅。
"""
from __future__ import annotations

import importlib
import inspect

import pytest

FROZEN = {
    # P2
    "upvar.corrections.alpha_eff": "(alpha, kind, T, cfg)",
    "upvar.synthetic.garch_t_panel": "(T=2500, omega=1e-06, a=0.08, b=0.9, nu=5, seed=0, crisis=False)",
    "upvar.leakage.check_no_lookahead": "(pipeline_fn, panel, t_cut, n_trials=3)",
    "upvar.mechanism.halflife_theory": "(alpha_eff, beta)",
    "upvar.mechanism.halflife_empirical": "(var_series, breach_series)",
    # P3
    "upvar.data.download_prices": "(tickers, start, end, cache_dir='data/raw')",
    "upvar.data.load_returns": "(ticker, start, end)",
    "upvar.data.build_panel": "(ticker, cfg)",
    "upvar.forecasters.mean_forecast": "(r, kind, window=500)",
    "upvar.forecasters.vol_forecast": "(r, kind, lam=0.94, refit_every=20)",
    # P1
    "upvar.online_var.make_predictor": "(name, alpha, T, cfg)",
    "upvar.online_var.compute_scores": "(panel, score='std', mean='zero', vol='ewma')",
    "upvar.online_var.online_var": "(panel, alpha, name, cfg, vol='ewma')",
    # P4
    "upvar.baselines.var_hs": "(panel, alpha, window=250)",
    "upvar.baselines.var_riskmetrics": "(panel, alpha)",
    "upvar.baselines.var_garch_t": "(panel, alpha)",
    "upvar.var_tests.kupiec_pof": "(b, alpha)",
    "upvar.var_tests.christoffersen_ind": "(b)",
    "upvar.var_tests.christoffersen_cc": "(b, alpha)",
    "upvar.var_tests.traffic_light": "(b, block=250)",
    "upvar.var_tests.tick_loss_series": "(r, var, alpha)",
    "upvar.var_tests.dm_test": "(loss_a, loss_b, hac_lags=5)",
    "upvar.var_tests.evaluate": "(r, var, var_is_inf, alpha)",
    # P5
    "upvar.io.validate": "(df, schema, *, test_start=None)",
    "upvar.plots.p1.make": "(results_dir, out_dir, cfg)",
    "upvar.plots.p2.make": "(results_dir, out_dir, cfg)",
    "upvar.plots.p3.make": "(results_dir, out_dir, cfg)",
    "upvar.plots.p4.make": "(results_dir, out_dir, cfg)",
    "upvar.plots.p5.make": "(results_dir, out_dir, cfg)",
}


def _resolve(path):
    mod, name = path.rsplit(".", 1)
    return getattr(importlib.import_module(mod), name)


def _sig(fn) -> str:
    s = inspect.signature(fn)
    params = [p.replace(annotation=inspect.Parameter.empty) for p in s.parameters.values()]
    return str(s.replace(parameters=params, return_annotation=inspect.Signature.empty))


@pytest.mark.parametrize("path", sorted(FROZEN))
def test_signature_frozen(path):
    assert _sig(_resolve(path)) == FROZEN[path], f"{path} 的签名与执行方案第 6 节不一致"


def test_up_with_alpha_is_universal_portfolio():
    from upvar.online_var import UPWithAlpha, UniversalPortfolio
    assert issubclass(UPWithAlpha, UniversalPortfolio)


def test_log_domain_has_predictor_api():
    from upvar.online_var import LogDomain
    assert callable(LogDomain.update) and callable(LogDomain.predict)


def test_stub_listing_runs():
    from upvar import stubs
    assert stubs.main([]) == 0
