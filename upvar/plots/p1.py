"""P1 的图表。图 2（E0 复现）、图 3（VaR 路径）、表 4（UP 消融，含 E3b）。

约定见 upvar/plots/style.py：只读 results_dir 下的 CSV，不联网、不重算，用 style.savefig 保存。
输入缺失时跳过该图（P5 的批量脚本按 E1/E3 产出 results/var、results/tests 后再补）。
注：标题用英文，默认字体无中文字形。
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from upvar.plots.style import WIDTH_FULL, apply_style, savefig

PAPER_E0 = {
    "AAPL": {"UP": 0.932, "DtACI": 0.958},
    "AMZN": {"UP": 0.931, "DtACI": 0.962},
    "GOOGL": {"UP": 0.932, "DtACI": 0.952},
}
FIG3_METHODS = ["UP-S-lin-std", "UP-S-log-std", "DtACI-raw", "SFOGD1"]
E3_METHODS = ["UP-none-lin-std", "UP-J-lin-std", "UP-S-lin-std", "UP-none-log-std",
              "UP-J-log-std", "UP-S-log-std", "UP-S-log-ret", "KT", "KT-S-log", "DtACI-raw", "DtACI-cap"]


def _fig2_e0(results_dir: Path, out_dir: Path) -> Path | None:
    src = results_dir / "e0" / "coverage.csv"
    if not src.exists():
        print("p1/fig2 skip: missing results/e0/coverage.csv, run scripts/reproduce_e0.py first")
        return None
    apply_style()
    df = pd.read_csv(src)
    tickers = [t for t in ["AAPL", "AMZN", "GOOGL"] if t in set(df["ticker"])]
    x = np.arange(len(tickers), dtype=float)
    w = 0.16
    offsets = {
        ("UP", "paper"): -0.27,
        ("UP", "repro"): -0.10,
        ("DtACI", "paper"): +0.10,
        ("DtACI", "repro"): +0.27,
    }
    colors = {
        ("UP", "paper"): "#92C5DE",
        ("UP", "repro"): "#0072B2",
        ("DtACI", "paper"): "#FDBB84",
        ("DtACI", "repro"): "#D55E00",
    }
    labels = {
        ("UP", "paper"): "UP-OCP (original paper)",
        ("UP", "repro"): "UP-OCP (reproduced)",
        ("DtACI", "paper"): "DtACI (original paper)",
        ("DtACI", "repro"): "DtACI (reproduced)",
    }

    fig, ax = plt.subplots(figsize=(WIDTH_FULL, 2.65))
    for method in ["UP", "DtACI"]:
        pap = [PAPER_E0[t][method] for t in tickers]
        rep = [float(df[(df.ticker == t) & (df.method == method)]["coverage"].iloc[0]) for t in tickers]
        for kind, vals in [("paper", pap), ("repro", rep)]:
            pos = x + offsets[(method, kind)]
            bars = ax.bar(pos, vals, width=w, color=colors[(method, kind)],
                          label=labels[(method, kind)], edgecolor="white", linewidth=0.5, zorder=3)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.0012, f"{v:.3f}",
                        ha="center", va="bottom", fontsize=6.8, color="#333333")

    ax.axhline(0.95, color="#444444", linestyle=":", linewidth=1.0, zorder=2, label="Target (0.95)")
    ax.set_xticks(x)
    ax.set_xticklabels(tickers)
    ax.set_ylabel(r"Empirical Coverage ($\alpha = 5\%$)")
    ax.set_ylim(0.90, 0.978)
    ax.yaxis.grid(True, linestyle="-", alpha=0.25, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.24), ncol=3, frameon=False, fontsize=7.5)
    fig.tight_layout()
    return savefig(fig, out_dir / "fig2_e0_coverage.pdf")


def _load_var(results_dir: Path, ticker: str) -> pd.DataFrame | None:
    for cand in (results_dir / "var" / f"{ticker}.csv", results_dir / f"{ticker}.csv"):
        if cand.exists():
            return pd.read_csv(cand, parse_dates=["date"])
    return None


def _fig3_paths(results_dir: Path, out_dir: Path) -> Path | None:
    need = {}
    for t in ["SPY", "BTC-USD"]:
        df = _load_var(results_dir, t)
        if df is None:
            print(f"p1/fig3 skip: missing results/var/{t}.csv (draw after running E1/E3)")
            return None
        need[t] = df
    apply_style()
    method_specs = [
        ("UP-S-lin-std", "UP-S-lin",      "#D55E00", "-",  1.15, 0.90, 3),
        ("UP-S-log-std", "UP-VaR (Ours)", "#0072B2", "-",  1.55, 1.00, 4),
        ("SFOGD1",       "SF-OGD (1.0)",  "#009E73", "-.", 1.05, 0.90, 3),
        ("DtACI-raw",    "DtACI (raw)",   "#7570B3", "--", 1.00, 0.85, 2),
    ]
    fig, axes = plt.subplots(2, 1, figsize=(WIDTH_FULL, 4.5), sharex=True)
    for idx, (ax, ticker, panel_lbl) in enumerate(zip(axes, ["SPY", "BTC-USD"], ["(a) SPY", "(b) BTC-USD"])):
        df = need[ticker]
        sub = df[(df["alpha"] == 0.01) & (df["vol"] == "ewma")
                 & (df["date"] >= "2020-01-01") & (df["date"] <= "2020-12-31")]
        if sub.empty:
            ax.set_title(f"{panel_lbl} (no alpha=0.01/ewma rows)", loc="left")
            continue
        finite_max = 0.0
        for m, *_ in method_specs:
            s = sub[sub["method"] == m]["var"]
            fin = s[np.isfinite(s)]
            if not fin.empty:
                finite_max = max(finite_max, float(fin.max()) * 100.0)
        for m, disp, col, ls, lw, alp, zo in method_specs:
            s = sub[sub["method"] == m].sort_values("date")
            if s.empty:
                continue
            y = s["var"].to_numpy(dtype=float) * 100.0
            y_plot = np.where(np.isfinite(y), y, np.nan)
            ax.plot(s["date"], y_plot, color=col, linestyle=ls, linewidth=lw, alpha=alp,
                    label=disp if idx == 0 else None, zorder=zo)
            if m == "DtACI-raw" and "var_is_inf" in s.columns:
                infd = s[s["var_is_inf"].astype(bool)]
                if not infd.empty and finite_max > 0:
                    y_tick = finite_max * 1.07
                    ax.scatter(infd["date"], np.full(len(infd), y_tick),
                               marker="|", s=28, linewidths=1.1, color="#C0392B",
                               label=r"DtACI (raw): $\mathrm{VaR}=+\infty$" if idx == 0 else None,
                               zorder=5)
        if finite_max > 0:
            ax.set_ylim(0, finite_max * 1.15)
        ax.set_title(rf"{panel_lbl} ($\alpha = 1\%$, EWMA)", fontweight="bold", loc="left", pad=5)
        ax.set_ylabel("Daily VaR (%)")
        ax.yaxis.grid(True, linestyle="-", alpha=0.25, zorder=0)
        ax.set_axisbelow(True)

    axes[-1].xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.52, 1.02),
                   ncol=3, frameon=False, fontsize=8, columnspacing=1.2)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    return savefig(fig, out_dir / "fig3_var_paths_2020.pdf")


def _tab4_ablation(results_dir: Path, out_dir: Path) -> list:
    src = results_dir / "tests" / "var_tests.csv"
    if not src.exists():
        print("p1/tab4 skip: missing results/tests/var_tests.csv (build after P4 evaluate runs E3)")
        return []
    df = pd.read_csv(src)
    # E3/E3b 口径：开发集测试期（执行方案 §7：E3/E3b periods=[test]）。
    for col, val in (("set", "dev"), ("period", "test")):
        if col in df.columns:
            df = df[df[col] == val]
    df = df[(df["vol"] == "ewma") & (df["method"].isin(E3_METHODS))]
    if df.empty:
        return []
    piv = df.pivot_table(index="method", columns="alpha",
                         values=["pass_both", "tick_loss"],
                         aggfunc={"pass_both": "sum", "tick_loss": "mean"})
    out_csv = out_dir / "tab4_ablation.csv"
    piv.to_csv(out_csv)
    tex = out_csv.with_suffix(".tex")
    tex.write_text(_plain_latex(piv) + "\n", encoding="utf-8")
    return [out_csv, tex]


def _plain_latex(piv: pd.DataFrame) -> str:
    """不依赖 jinja2 的最小 booktabs 表格（pandas to_latex 在本环境缺依赖）。"""
    cols = ["method"] + [f"{a} {b}" for b in piv.columns.levels[0] for a in piv.columns.levels[1]]
    lines = [r"\begin{tabular}{l" + "r" * (len(cols) - 1) + "}", r"\toprule",
             " & ".join(cols) + r" \\", r"\midrule"]
    for m in piv.index:
        vals = []
        for b in piv.columns.levels[0]:
            for a in piv.columns.levels[1]:
                v = piv.loc[m, (b, a)]
                vals.append(f"{v:.4g}")
        lines.append(f"{m} & " + " & ".join(vals) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def make(results_dir: Path, out_dir: Path, cfg: dict) -> list:
    """生成 P1 负责的全部图表，返回写出的文件路径列表。"""
    results_dir, out_dir = Path(results_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tables_dir = results_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    outs = []
    for p in (_fig2_e0(results_dir, out_dir), _fig3_paths(results_dir, out_dir)):
        if p is not None:
            outs.append(p)
    outs.extend(_tab4_ablation(results_dir, tables_dir))
    print(f"p1: {len(outs)} files" + "".join(f"\n  {p}" for p in outs))
    return outs
