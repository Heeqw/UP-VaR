"""行情下载与 panel 构建（P3）。执行方案 4.2、6 节（P3 任务卡）。

产出 ``data/panel/{ticker}.csv``，格式见 upvar/io.py 的 ``panel``：
``date, price, r, R, mu_zero, mu_ar1, sig_ewma, sig_garch, nu_garch``。
写出时用 ``upvar.io.write_csv(panel, path, "panel", test_start=cfg["test_start"])``。

命令行（实现后）：``python -m upvar.data SPY QQQ``  → 构建并写出这些标的的 panel。
"""
from __future__ import annotations

import sys

import pandas as pd

from upvar import utf8_console
from upvar._stub import stub
from upvar.forecasters import mean_forecast, vol_forecast
from upvar.io import load_config, panel_path, write_csv


@stub("P3")
def download_prices(tickers, start, end, cache_dir="data/raw") -> None:
    """下载复权收盘价并缓存到 cache_dir。yfinance；CSI300 用 AkShare。

    TODO(P3): 实现。占位实现直接报错（不伪造真实行情）。
    """
    raise NotImplementedError("download_prices 尚未实现（P3）")


@stub("P3")
def load_returns(ticker, start, end) -> pd.DataFrame:
    """从缓存读价格，返回列 [date, price, r, R]（index 为 0..n-1；第一行 r、R 为 NaN）。

    TODO(P3): 实现。占位实现直接报错（不伪造真实行情）。
    """
    raise NotImplementedError("load_returns 尚未实现（P3）")


@stub("P3")
def build_panel(ticker, cfg) -> pd.DataFrame:
    """组装一个标的的 panel（列顺序与 io.SCHEMAS['panel'] 一致）。

    TODO(P3): 按需修改；占位实现只是把 load_returns 和 forecasters 拼起来。
    """
    ret = load_returns(ticker, cfg["start"], cfg["end"])
    fc = cfg["forecast"]
    r = ret["r"]
    ewma = vol_forecast(r, "ewma", lam=fc["ewma_lambda"])
    garch = vol_forecast(r, "garch", refit_every=fc["garch_refit_every"])
    return pd.DataFrame({
        "date": ret["date"], "price": ret["price"], "r": r, "R": ret["R"],
        "mu_zero": mean_forecast(r, "zero"),
        "mu_ar1": mean_forecast(r, "ar1", window=fc["ar1_window"]),
        "sig_ewma": ewma["sig"], "sig_garch": garch["sig"], "nu_garch": garch["nu"],
    })


def main(argv=None) -> int:
    cfg = load_config()
    tickers = (argv if argv is not None else sys.argv[1:]) or (cfg["dev"] + cfg["heldout"])
    for t in tickers:
        panel = build_panel(t, cfg)
        print("wrote", write_csv(panel, panel_path(t, cfg), "panel", test_start=cfg["test_start"]))
    return 0


if __name__ == "__main__":
    utf8_console()
    sys.exit(main())
