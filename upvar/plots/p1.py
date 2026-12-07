"""P1 的图表。图 2（E0 复现）、图 3（VaR 路径）、表 4（UP 消融，含 E3b）。

约定见 upvar/plots/style.py：只读 results_dir 下的 CSV，不联网、不重算，用 style.savefig 保存。
输入缺失时跳过该图（P5 的批量脚本按 E1/E3 产出 results/var、results/tests 后再补）。
注：标题用英文，默认字体无中文字形。
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from upvar.plots.style import WIDTH_FULL, savefig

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
    df = pd.read_csv(src)
    tickers = [t for t in ["AAPL", "AMZN", "GOOGL"] if t in set(df["ticker"])]
    x = list(range(len(tickers)))
    w = 0.2
    fig, ax = plt.subplots(figsize=(WIDTH_FULL, WIDTH_FULL * 0.55))
    for i, method in enumerate(["UP", "DtACI"]):
        rep = [float(df[(df.ticker == t) & (df.method == method)]["coverage"].iloc[0]) for t in tickers]
        pap = [PAPER_E0[t][method] for t in tickers]
        ax.bar([p + (i * 2 - 1) * w / 2 - w / 2 for p in x], pap, w, label=f"{method} paper", alpha=0.5)
        ax.bar([p + (i * 2 - 1) * w / 2 + w / 2 for p in x], rep, w, label=f"{method} reproduced")
    ax.set_xticks(x, tickers)
    ax.set_ylabel("coverage (alpha=0.05)")
    ax.set_ylim(0.88, 1.0)
    ax.legend(ncols=2)
    ax.set_title("Fig.2 E0: paper coverage replication (mean over t>=T_burnin)")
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
            print(f"p1/fig3 skip: missing results/var/{t}.csv (draw after P5 runs E1/E3)")
            return None
        need[t] = df
    fig, axes = plt.subplots(2, 1, figsize=(WIDTH_FULL, WIDTH_FULL * 1.1), sharex=True)
    for ax, ticker in zip(axes, ["SPY", "BTC-USD"]):
        df = need[ticker]
        sub = df[(df["alpha"] == 0.01) & (df["vol"] == "ewma")
                 & (df["date"] >= "2020-01-01") & (df["date"] < "2021-01-01")]
        if sub.empty:
            ax.set_title(f"{ticker} 2020 (no alpha=0.01/ewma rows)")
            continue
        for m in FIG3_METHODS:
            s = sub[sub["method"] == m].sort_values("date")
            if s.empty:
                continue
            ax.plot(s["date"], s["var"], lw=1.0, label=m)
            if m == "DtACI-raw" and "var_is_inf" in s:
                infd = s[s["var_is_inf"].astype(bool)]
                if not infd.empty:
                    top = float(s["var"].replace([float("inf")], float("nan")).max())
                    ax.scatter(infd["date"], [top] * len(infd), s=8, label="DtACI-raw inf days")
        ax.set_title(f"{ticker} daily VaR in 2020 (alpha=0.01, ewma)")
        ax.set_ylabel("VaR")
    axes[0].legend(ncols=2, fontsize=7)
    fig.autofmt_xdate()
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
