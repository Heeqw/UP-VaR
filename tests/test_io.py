"""io.validate 与读写的测试（P5）。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from upvar.io import SCHEMAS, SchemaError, read_csv, upsert_csv, validate, var_true_col, write_csv

# 4.5 节的列，逐字照抄
DOC_COLUMNS = {
    "panel": "date, price, r, R, mu_zero, mu_ar1, sig_ewma, sig_garch, nu_garch",
    "var": "date, ticker, alpha, method, vol, var, r, breach, var_is_inf",
    "var_tests": "ticker, set, alpha, method, vol, period, n, n_breach, breach_rate, kupiec_p, christ_ind_p, "
                 "christ_cc_p, pass_both, avg_var, med_var, p95_var, inf_share, tick_loss, max_consec, "
                 "tl_green, tl_yellow, tl_red",
    "dm": "ticker, alpha, method_a, method_b, dm_stat, dm_p",
    "sim_correction": "dist, T, alpha, correction, domain, k, seed, miscoverage, median_radius, true_quantile",
    "mech_halflife": "ticker, alpha, method, event_date, jump, halflife_theory, halflife_empirical",
}


@pytest.mark.parametrize("name", sorted(DOC_COLUMNS))
def test_schema_columns_match_doc(name):
    assert SCHEMAS[name].names == [c.strip() for c in DOC_COLUMNS[name].split(",")]


def test_syn_panel_extra_columns():
    extra = SCHEMAS["panel_syn"].names[len(SCHEMAS["panel"].names):]
    assert extra == ["sig_true", var_true_col(0.05), var_true_col(0.025), var_true_col(0.01)]
    assert var_true_col(0.025) == "var_true_0.025"


def _var_df(n=5):
    r = np.array([0.01, -0.03, 0.002, -0.001, 0.0])[:n]
    v = np.array([np.nan, 0.02, 0.02, np.inf, 0.02])[:n]
    with np.errstate(invalid="ignore"):
        b = (r < -v).astype(int)
    return pd.DataFrame({
        "date": pd.bdate_range("2019-12-30", periods=n), "ticker": "SPY", "alpha": 0.01,
        "method": "UP-S-log-std", "vol": "ewma", "var": v, "r": r, "breach": b, "var_is_inf": np.isinf(v),
    })


def test_var_ok():
    validate(_var_df(), "var")


@pytest.mark.parametrize("mutate, msg", [
    (lambda d: d.drop(columns="var_is_inf"), "缺少"),
    (lambda d: d[list(reversed(d.columns))], "顺序"),
    (lambda d: d.assign(breach=0), "breach"),
    (lambda d: d.assign(var_is_inf=False), "var_is_inf"),
    (lambda d: d.assign(method="UP-S-log"), "4.3"),
    (lambda d: d.assign(vol="egarch"), "vol"),
    (lambda d: d.assign(date=d["date"].iloc[0]), "重复"),
    (lambda d: d.iloc[::-1], "升序"),
    (lambda d: d.assign(r=np.nan), "NaN"),
])
def test_var_rejects(mutate, msg):
    with pytest.raises(SchemaError, match=msg):
        validate(mutate(_var_df()), "var")


def test_var_nan_in_test_period():
    validate(_var_df(), "var", test_start="2020-01-01")          # NaN 在 2019-12-30，预热期内
    d = _var_df()
    d.loc[2, "var"] = np.nan
    with pytest.raises(SchemaError, match="测试期"):
        validate(d, "var", test_start="2020-01-01")


def test_panel_checks(syn_panel):
    validate(syn_panel, "panel_syn", test_start="2020-01-01")
    base = syn_panel[SCHEMAS["panel"].names]
    validate(base, "panel")
    with pytest.raises(SchemaError, match="简单收益"):
        validate(base.assign(R=base["r"]), "panel")
    with pytest.raises(SchemaError, match="ln"):
        validate(base.assign(r=base["r"] * 1.01), "panel")
    with pytest.raises(SchemaError, match="多出"):
        validate(syn_panel, "panel")


def test_roundtrip_is_exact(tmp_path):
    d = _var_df()
    d["r"] = d["r"] / 3.0                                        # 不能被短小数表示的值
    d["breach"] = (d["r"] < -d["var"]).astype(int)
    p = write_csv(d, tmp_path / "v.csv", "var")
    back = read_csv(p, "var")
    np.testing.assert_array_equal(back["r"].to_numpy(), d["r"].to_numpy())
    assert np.isinf(back["var"]).sum() == 1
    first = p.read_bytes()
    write_csv(back, p, "var")
    assert p.read_bytes() == first                                # 读回再写，字节不变
    assert b"\r\n" not in first


def test_upsert(tmp_path):
    row = dict(ticker="SPY", alpha=0.01, method_a="UP-S-log-std", method_b="RM", dm_stat=1.0, dm_p=0.3)
    p = tmp_path / "dm.csv"
    upsert_csv(pd.DataFrame([row]), p, "dm")
    upsert_csv(pd.DataFrame([{**row, "dm_stat": 2.0}, {**row, "method_b": "GARCHt"}]), p, "dm")
    out = read_csv(p, "dm")
    assert len(out) == 2 and out.loc[out["method_b"] == "RM", "dm_stat"].item() == 2.0


def test_none_string_survives(tmp_path):
    row = dict(dist="normal", T=2500, alpha=0.01, correction="none", domain="lin", k=np.nan, seed=0,
               miscoverage=0.0179, median_radius=2.3, true_quantile=2.33)
    p = write_csv(pd.DataFrame([row]), tmp_path / "s.csv", "sim_correction")
    assert read_csv(p, "sim_correction")["correction"].item() == "none"
