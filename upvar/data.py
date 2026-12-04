"""行情下载与 panel 构建（P3）。执行方案 4.2、6 节（P3 任务卡）。

产出 ``data/panel/{ticker}.csv``，格式见 upvar/io.py 的 ``panel``：
``date, price, r, R, mu_zero, mu_ar1, sig_ewma, sig_garch, nu_garch``。
写出时用 ``upvar.io.write_csv(panel, path, "panel", test_start=cfg["test_start"])``。

命令行：``python -m upvar.data SPY QQQ``  → 构建并写出这些标的的 panel。
"""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from upvar import utf8_console
from upvar.forecasters import mean_forecast, vol_forecast
from upvar.io import ROOT, load_config, panel_path, validate, write_csv

logger = logging.getLogger(__name__)


def _resolve_cache_dir(cache_dir) -> Path:
    p = Path(cache_dir)
    return p if p.is_absolute() else ROOT / p


def _normalize_price_frame(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """规范化原始价格表为严格升序、无重复、正价格的 [date, price] DataFrame。"""
    out = df[["date", "price"]].copy()
    out["date"] = pd.to_datetime(out["date"], format="mixed").dt.tz_localize(None).dt.normalize()
    out["price"] = pd.to_numeric(out["price"], errors="coerce")
    out = out.dropna(subset=["date", "price"])
    out = out[out["price"] > 0.0]
    out = out.sort_values("date", kind="mergesort").drop_duplicates(subset=["date"], keep="last")
    if start is not None:
        out = out[out["date"] >= pd.Timestamp(start)]
    if end is not None:
        out = out[out["date"] <= pd.Timestamp(end)]
    return out.reset_index(drop=True)


def _download_yfinance(ticker: str, start: str, end: str) -> pd.DataFrame:
    import yfinance as yf

    # yfinance 的 end 为开区间，向后延一天以包含 end 当日
    end_excl = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    raw = yf.download(
        ticker,
        start=start,
        end=end_excl,
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    if raw is None or raw.empty:
        raise RuntimeError(f"yfinance 未返回 {ticker} 在 {start}..{end} 的数据")

    if isinstance(raw.columns, pd.MultiIndex):
        level0 = raw.columns.get_level_values(0)
        if "Close" in level0:
            sub = raw["Close"]
        elif "Adj Close" in level0:
            sub = raw["Adj Close"]
        else:
            raise KeyError(f"yfinance 返回列缺少 Close/Adj Close：{list(raw.columns)}")
        price_series = sub[ticker] if isinstance(sub, pd.DataFrame) and ticker in sub.columns else sub.iloc[:, 0]
    else:
        col = "Close" if "Close" in raw.columns else "Adj Close"
        price_series = raw[col]

    df = pd.DataFrame({"date": raw.index, "price": price_series.to_numpy(dtype=float)})
    return _normalize_price_frame(df, start, end)


def _download_csi300_akshare(start: str, end: str) -> pd.DataFrame:
    """使用 AkShare 下载沪深 300 指数日线收盘价，带多接口回退。"""
    import akshare as ak

    start_compact = pd.Timestamp(start).strftime("%Y%m%d")
    end_compact = pd.Timestamp(end).strftime("%Y%m%d")
    errors = []

    fetchers = [
        ("index_zh_daily_sina", lambda: ak.index_zh_daily_sina(symbol="sh000300"), "date", "close"),
        ("index_zh_daily_em", lambda: ak.index_zh_daily_em(
            symbol="sh000300", start_date=start_compact, end_date=end_compact
        ), "date", "close"),
        ("index_zh_hist_em", lambda: ak.index_zh_hist_em(
            symbol="000300", period="daily", start_date=start_compact, end_date=end_compact
        ), "日期", "收盘"),
        ("index_zh_a_hist", lambda: ak.index_zh_a_hist(
            symbol="000300", period="daily", start_date=start_compact, end_date=end_compact
        ), "日期", "收盘"),
        ("stock_zh_index_daily_em", lambda: ak.stock_zh_index_daily_em(symbol="sh000300"), "date", "close"),
        ("stock_zh_index_daily", lambda: ak.stock_zh_index_daily(symbol="sh000300"), "date", "close"),
    ]

    for name, fn, date_col, price_col in fetchers:
        try:
            raw = fn()
            if raw is not None and not raw.empty and date_col in raw.columns and price_col in raw.columns:
                df = pd.DataFrame({"date": raw[date_col], "price": raw[price_col]})
                norm = _normalize_price_frame(df, start, end)
                if not norm.empty:
                    logger.info("CSI300 通过 AkShare.%s 获取成功（%d 行）", name, len(norm))
                    return norm
        except Exception as exc:
            errors.append(f"{name}: {exc}")

    raise RuntimeError("AkShare 获取 CSI300 失败：" + " | ".join(errors))


def _write_raw_csv(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False, lineterminator="\n", date_format="%Y-%m-%d")
    os.replace(tmp, path)
    return path


def download_prices(tickers, start, end, cache_dir="data/raw") -> None:
    """下载复权收盘价并缓存到 cache_dir。yfinance；CSI300 用 AkShare。"""
    if isinstance(tickers, str):
        tickers = [tickers]
    cdir = _resolve_cache_dir(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)

    for ticker in tickers:
        if ticker == "CSI300":
            df = _download_csi300_akshare(start, end)
        else:
            df = _download_yfinance(ticker, start, end)
        if df.empty:
            raise RuntimeError(f"{ticker} 在 {start}..{end} 清洗后为空")
        out_path = _write_raw_csv(df, cdir / f"{ticker}.csv")
        logger.info("已缓存 %s (%d 行) → %s", ticker, len(df), out_path)


def load_returns(ticker, start, end) -> pd.DataFrame:
    """从缓存读价格，返回列 [date, price, r, R]（index 为 0..n-1；第一行 r、R 为 NaN）。"""
    raw_path = _resolve_cache_dir("data/raw") / f"{ticker}.csv"
    if not raw_path.exists():
        download_prices([ticker], start, end, cache_dir=raw_path.parent)

    raw = pd.read_csv(raw_path, float_precision="round_trip")
    df = _normalize_price_frame(raw, start, end)
    if len(df) < 2:
        raise ValueError(f"{ticker} 在 {start}..{end} 仅有 {len(df)} 行有效价格，无法计算收益")

    price = df["price"].astype("float64")
    r = np.log(price / price.shift(1))
    R = np.expm1(r)
    return pd.DataFrame({
        "date": df["date"],
        "price": price,
        "r": r.astype("float64"),
        "R": R.astype("float64"),
    }).reset_index(drop=True)


def build_panel(ticker, cfg) -> pd.DataFrame:
    """组装一个标的的 panel（列顺序与 io.SCHEMAS['panel'] 一致）。"""
    ret = load_returns(ticker, cfg["start"], cfg["end"])
    fc = cfg["forecast"]
    r = ret["r"]
    ewma = vol_forecast(r, "ewma", lam=fc["ewma_lambda"])
    garch = vol_forecast(r, "garch", refit_every=fc["garch_refit_every"])
    panel = pd.DataFrame({
        "date": ret["date"],
        "price": ret["price"],
        "r": r,
        "R": ret["R"],
        "mu_zero": mean_forecast(r, "zero"),
        "mu_ar1": mean_forecast(r, "ar1", window=fc["ar1_window"]),
        "sig_ewma": ewma["sig"],
        "sig_garch": garch["sig"],
        "nu_garch": garch["nu"],
    })
    validate(panel, "panel", test_start=cfg["test_start"])
    return panel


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
