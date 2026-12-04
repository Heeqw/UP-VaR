"""P3 的图表。表 1（数据概况，分开发集和留出集）。

约定见 upvar/plots/style.py：不联网、不重算，只读本地已有 panel CSV，写出确定性文件（无时间戳）。
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from upvar.io import load_panel, panel_path


def _summarize_panel(ticker: str, set_name: str, panel: pd.DataFrame, test_start: str) -> dict:
    dates = pd.to_datetime(panel["date"])
    in_test = dates >= pd.Timestamp(test_start)
    r_test = panel.loc[in_test, "r"].to_numpy(dtype=float)
    sig_ewma_test = panel.loc[in_test, "sig_ewma"].to_numpy(dtype=float)
    sig_garch_test = panel.loc[in_test, "sig_garch"].to_numpy(dtype=float)

    n_total = int(len(panel))
    n_test = int(in_test.sum())
    years_total = max((dates.iloc[-1] - dates.iloc[0]).days / 365.25, 1e-6)
    obs_per_year = n_total / years_total

    # 加密资产按 365 天年化，股市按 252 天年化
    ann_factor = 365.0 if ticker.endswith("-USD") else 252.0
    std_daily = float(np.std(r_test, ddof=1))
    mean_daily = float(np.mean(r_test))
    s_test = pd.Series(r_test)

    z_ewma = r_test / sig_ewma_test
    z_garch = r_test / sig_garch_test

    return {
        "set": set_name,
        "ticker": ticker,
        "start_date": dates.iloc[0].strftime("%Y-%m-%d"),
        "end_date": dates.iloc[-1].strftime("%Y-%m-%d"),
        "n_total": n_total,
        "n_test": n_test,
        "obs_per_year": round(obs_per_year, 1),
        "mean_bps": round(mean_daily * 1e4, 2),
        "std_pct": round(std_daily * 100.0, 2),
        "ann_vol_pct": round(std_daily * np.sqrt(ann_factor) * 100.0, 2),
        "skew": round(float(s_test.skew()), 3),
        "excess_kurt": round(float(s_test.kurt()), 2),
        "min_pct": round(float(np.min(r_test)) * 100.0, 2),
        "q01_pct": round(float(np.quantile(r_test, 0.01)) * 100.0, 2),
        "max_pct": round(float(np.max(r_test)) * 100.0, 2),
        "ewma_z_std": round(float(np.std(z_ewma, ddof=1)), 3),
        "garch_z_std": round(float(np.std(z_garch, ddof=1)), 3),
    }


def _to_latex(df: pd.DataFrame) -> str:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Summary statistics of daily log-returns in the test period (2020--2026), grouped by development and held-out sets.}",
        r"\label{tab:data-summary}",
        r"\small",
        r"\begin{tabular}{llrrrrrrrr}",
        r"\toprule",
        r"Set & Ticker & $N_{\text{all}}$ & $N_{\text{test}}$ & Mean (bps) & Std (\%) & Ann. Vol (\%) & Skew & Kurt & $q_{1\%}$ (\%) \\",
        r"\midrule",
    ]
    prev_set = None
    for _, row in df.iterrows():
        set_label = "Dev" if row["set"] == "dev" else "Held-out"
        if prev_set is not None and row["set"] != prev_set:
            lines.append(r"\midrule")
        prev_set = row["set"]
        ticker_tex = str(row["ticker"]).replace("_", r"\_")
        lines.append(
            f"{set_label} & {ticker_tex} & {int(row['n_total'])} & {int(row['n_test'])} "
            f"& {row['mean_bps']:.2f} & {row['std_pct']:.2f} & {row['ann_vol_pct']:.2f} "
            f"& {row['skew']:.3f} & {row['excess_kurt']:.2f} & {row['q01_pct']:.2f} \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]
    return "\n".join(lines)


def _atomic_write_text(text: str, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)
    return path


def make(results_dir: Path, out_dir: Path, cfg: dict) -> list:
    """生成 P3 负责的表 1（开发集与留出集数据概况），返回写出的文件路径列表。"""
    rows = []
    for set_name in ("dev", "heldout"):
        for ticker in cfg.get(set_name, []):
            p_path = panel_path(ticker, cfg)
            if not p_path.exists():
                continue
            panel = load_panel(ticker, cfg)
            rows.append(_summarize_panel(ticker, set_name, panel, cfg["test_start"]))

    if not rows:
        return []

    df = pd.DataFrame(rows)
    tables_dir = Path(results_dir) / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    csv_path = tables_dir / "tab1_data_summary.csv"
    tmp_csv = csv_path.with_name(csv_path.name + ".tmp")
    df.to_csv(tmp_csv, index=False, lineterminator="\n")
    os.replace(tmp_csv, csv_path)

    tex_path = _atomic_write_text(_to_latex(df), tables_dir / "tab1_data_summary.tex")
    return [csv_path, tex_path]
