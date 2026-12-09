"""P4 的图表与表格：表 3（主结果 + 危机区间）、表 5（免调参的代价）、
图 4（滚动突破率）、图 5（DtACI 无穷 VaR 比例）、图 8（学习率敏感性）。

约定见 upvar/plots/style.py：
- 只读 results_dir 下的 CSV，不联网、不重算；
- 图写到 out_dir（results/figures/），一律用 style.savefig 保存；
- 表写到 results_dir/tables/，使用原子写入与固定换行符，保证两次运行哈希一致；
- 对不完整的结果（如仅合成数据或仅部分方法）优雅跳过对应图表，不抛异常。
"""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from upvar.io import read_csv
from upvar.naming import parse_method
from upvar.plots.style import WIDTH_FULL, apply_style, savefig

_METHOD_ORDER = [
    "UP-S-log-std",
    "UP-S-lin-std",
    "UP-J-lin-std",
    "UP-none-lin-std",
    "UP-J-log-std",
    "UP-none-log-std",
    "UP-S-log-ret",
    "KT",
    "KT-S-log",
    "DtACI-raw",
    "DtACI-cap",
    "SFOGD0.01",
    "SFOGD0.1",
    "SFOGD1",
    "SFOGD10",
    "ACI0.001",
    "ACI0.01",
    "ACI0.05",
    "GARCHt",
    "RM",
    "HS250",
    "ORACLE",
]

_DISPLAY_NAMES = {
    "UP-S-log-std": "UP-VaR (Ours)",
    "UP-S-lin-std": "UP-S-lin",
    "UP-J-lin-std": "UP-J-lin",
    "UP-none-lin-std": "UP-OCP (raw)",
    "UP-none-log-std": "UP-none-log",
    "UP-J-log-std": "UP-J-log",
    "UP-S-log-ret": "UP-S-log (ret)",
    "DtACI-raw": "DtACI (raw)",
    "DtACI-cap": "DtACI (cap)",
    "SFOGD0.01": "SF-OGD (0.01)",
    "SFOGD0.1": "SF-OGD (0.1)",
    "SFOGD1": "SF-OGD (1.0)",
    "SFOGD10": "SF-OGD (10)",
    "ACI0.001": "ACI (0.001)",
    "ACI0.01": "ACI (0.01)",
    "ACI0.05": "ACI (0.05)",
    "GARCHt": "GARCH-t",
    "RM": "RiskMetrics",
    "HS250": "HS-250",
    "KT": "KT",
    "KT-S-log": "KT-S-log",
    "ORACLE": "Oracle",
}

_COLORS = {
    "UP-S-log-std": "#0072B2",
    "DtACI-cap": "#D55E00",
    "DtACI-raw": "#CC79A7",
    "SFOGD1": "#009E73",
    "GARCHt": "#6A51A3",
    "RM": "#B8860B",
    "HS250": "#666666",
}


def _atomic_write_text(text: str, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)
    return path


def _atomic_write_csv(df: pd.DataFrame, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False, lineterminator="\n")
    os.replace(tmp, path)
    return path


def _method_sort_key(name: str) -> tuple[int, str]:
    try:
        return (_METHOD_ORDER.index(name), name)
    except ValueError:
        return (len(_METHOD_ORDER), name)


def _tex_escape(s: str) -> str:
    return str(s).replace("_", r"\_").replace("%", r"\%")


def _select_sets(vt: pd.DataFrame) -> list[str]:
    present = set(vt["set"].unique())
    ordered = [s for s in ("dev", "heldout") if s in present]
    if ordered:
        return ordered
    return ["syn"] if "syn" in present else sorted(present)


# --------------------------------------------------------------------------- 表 3：主结果 + 危机区间
def _make_table3(vt: pd.DataFrame, dm: pd.DataFrame | None, tables_dir: Path) -> list[Path]:
    sub = vt[(vt["vol"] == "ewma") & (vt["period"] == "test")].copy()
    if sub.empty:
        return []

    sets = _select_sets(sub)
    sub = sub[sub["set"].isin(sets)]
    if sub.empty:
        return []

    dm_lookup: dict[tuple[str, float, str], tuple[int, int, float]] = {}
    if dm is not None and not dm.empty:
        ticker_to_set = dict(zip(sub["ticker"], sub["set"]))
        dm_sub = dm[dm["ticker"].isin(ticker_to_set)].copy()
        dm_sub["set"] = dm_sub["ticker"].map(ticker_to_set)
        for (s_name, a, mb), g in dm_sub[dm_sub["method_a"] == "UP-S-log-std"].groupby(["set", "alpha", "method_b"]):
            n_win = int(((g["dm_stat"] < 0) & (g["dm_p"] < 0.05)).sum())
            n_loss = int(((g["dm_stat"] > 0) & (g["dm_p"] < 0.05)).sum())
            med_stat = float(g["dm_stat"].median()) if g["dm_stat"].notna().any() else float("nan")
            dm_lookup[(str(s_name), float(a), str(mb))] = (n_win, n_loss, med_stat)

    rows = []
    alphas = sorted(sub["alpha"].unique(), reverse=True)
    for set_name in sets:
        s_set = sub[sub["set"] == set_name]
        methods = sorted(s_set["method"].unique(), key=_method_sort_key)
        for alpha in alphas:
            sa = s_set[np.isclose(s_set["alpha"], alpha)]
            for m in methods:
                sm = sa[sa["method"] == m]
                if sm.empty:
                    continue
                n_assets = int(len(sm))
                n_pass = int(sm["pass_both"].sum())
                n_kup = int((sm["kupiec_p"] >= 0.05).sum())
                n_ind = int((sm["christ_ind_p"] >= 0.05).sum())
                dm_w, dm_l, dm_med = dm_lookup.get((set_name, float(alpha), m), (0, 0, float("nan")))
                rows.append(
                    {
                        "set": set_name,
                        "alpha": float(alpha),
                        "method": m,
                        "n_assets": n_assets,
                        "pass_both": n_pass,
                        "pass_kupiec": n_kup,
                        "pass_ind": n_ind,
                        "breach_rate_pct": round(float(sm["breach_rate"].mean()) * 100.0, 3),
                        "tick_loss_bps": round(float(sm["tick_loss"].mean()) * 1e4, 3)
                        if sm["tick_loss"].notna().any()
                        else float("nan"),
                        "med_var_pct": round(float(sm["med_var"].mean()) * 100.0, 3)
                        if sm["med_var"].notna().any()
                        else float("nan"),
                        "p95_var_pct": round(float(sm["p95_var"].mean()) * 100.0, 3)
                        if sm["p95_var"].notna().any()
                        else float("nan"),
                        "inf_share_pct": round(float(sm["inf_share"].mean()) * 100.0, 2),
                        "max_inf_share_pct": round(float(sm["inf_share"].max()) * 100.0, 2),
                        "dm_up_wins": dm_w,
                        "dm_up_losses": dm_l,
                        "dm_med_stat": round(dm_med, 3) if np.isfinite(dm_med) else float("nan"),
                    }
                )

    if not rows:
        return []

    df = pd.DataFrame(rows)
    out_files = [_atomic_write_csv(df, tables_dir / "tab3_main_results.csv")]

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Main VaR backtesting and efficiency comparison (EWMA volatility, test period 2020--2026). Pass denotes passing both Kupiec POF and Christoffersen independence tests at the 5\% level; Tick Loss is reported in basis points ($\times 10^{-4}$).}",
        r"\label{tab:main-results}",
        r"\small",
        r"\begin{tabular}{llrrrrrr}",
        r"\toprule",
        r"Set & $\alpha$ & Method & Pass & Breach (\%) & Tick Loss (bps) & p95 VaR (\%) & Inf (\%) \\",
        r"\midrule",
    ]
    prev_grp = None
    for _, row in df.iterrows():
        grp = (row["set"], row["alpha"])
        if prev_grp is not None and grp != prev_grp:
            lines.append(r"\midrule")
        prev_grp = grp
        disp = _tex_escape(_DISPLAY_NAMES.get(row["method"], row["method"]))
        if row["method"] == "UP-S-log-std":
            disp = rf"\textbf{{{disp}}}"
        tl_str = f"{row['tick_loss_bps']:.2f}" if pd.notna(row["tick_loss_bps"]) else "--"
        p95_str = f"{row['p95_var_pct']:.2f}" if pd.notna(row["p95_var_pct"]) else "--"
        lines.append(
            f"{_tex_escape(row['set'])} & {row['alpha']*100:.1f}\\% & {disp} "
            f"& {int(row['pass_both'])}/{int(row['n_assets'])} & {row['breach_rate_pct']:.2f} "
            f"& {tl_str} & {p95_str} & {row['inf_share_pct']:.1f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    out_files.append(_atomic_write_text("\n".join(lines), tables_dir / "tab3_main_results.tex"))
    return out_files


def _make_table3b_crisis(vt: pd.DataFrame, tables_dir: Path) -> list[Path]:
    sub = vt[(vt["vol"] == "ewma") & (vt["period"] != "test")].copy()
    if sub.empty:
        return []
    sets = _select_sets(sub)
    sub = sub[sub["set"].isin(sets)]
    if sub.empty:
        return []

    rows = []
    for period in sorted(sub["period"].unique()):
        sp = sub[sub["period"] == period]
        for alpha in sorted(sp["alpha"].unique(), reverse=True):
            sa = sp[np.isclose(sp["alpha"], alpha)]
            for m in sorted(sa["method"].unique(), key=_method_sort_key):
                sm = sa[sa["method"] == m]
                rows.append(
                    {
                        "period": period,
                        "alpha": float(alpha),
                        "method": m,
                        "n_assets": int(len(sm)),
                        "total_breaches": int(sm["n_breach"].sum()),
                        "mean_breach_rate_pct": round(float(sm["breach_rate"].mean()) * 100.0, 3),
                        "pass_both": int(sm["pass_both"].sum()),
                        "tick_loss_bps": round(float(sm["tick_loss"].mean()) * 1e4, 3)
                        if sm["tick_loss"].notna().any()
                        else float("nan"),
                        "p95_var_pct": round(float(sm["p95_var"].mean()) * 100.0, 3)
                        if sm["p95_var"].notna().any()
                        else float("nan"),
                        "inf_share_pct": round(float(sm["inf_share"].mean()) * 100.0, 2),
                    }
                )
    if not rows:
        return []
    df = pd.DataFrame(rows)
    out_files = [_atomic_write_csv(df, tables_dir / "tab3b_crisis_results.csv")]

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Stress-period VaR performance across crisis windows (EWMA volatility).}",
        r"\label{tab:crisis-results}",
        r"\small",
        r"\begin{tabular}{llrrrrrr}",
        r"\toprule",
        r"Period & $\alpha$ & Method & Breaches & Breach (\%) & Pass & Tick Loss (bps) & Inf (\%) \\",
        r"\midrule",
    ]
    prev_grp = None
    for _, row in df.iterrows():
        grp = (row["period"], row["alpha"])
        if prev_grp is not None and grp != prev_grp:
            lines.append(r"\midrule")
        prev_grp = grp
        disp = _tex_escape(_DISPLAY_NAMES.get(row["method"], row["method"]))
        tl_str = f"{row['tick_loss_bps']:.2f}" if pd.notna(row["tick_loss_bps"]) else "--"
        lines.append(
            f"{_tex_escape(row['period'])} & {row['alpha']*100:.1f}\\% & {disp} "
            f"& {int(row['total_breaches'])} & {row['mean_breach_rate_pct']:.2f} "
            f"& {int(row['pass_both'])}/{int(row['n_assets'])} & {tl_str} & {row['inf_share_pct']:.1f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    out_files.append(_atomic_write_text("\n".join(lines), tables_dir / "tab3b_crisis_results.tex"))
    return out_files


# --------------------------------------------------------------------------- 表 5：免调参的代价
def _make_table5(vt: pd.DataFrame, tables_dir: Path) -> list[Path]:
    sub = vt[(vt["vol"] == "ewma") & (vt["period"] == "test")].copy()
    if sub.empty:
        return []
    sets = _select_sets(sub)
    sub = sub[sub["set"].isin(sets)]

    tuned_methods = [
        m for m in sorted(sub["method"].unique(), key=_method_sort_key)
        if parse_method(m).base in ("SFOGD", "ACI")
    ]
    if not tuned_methods:
        return []

    up_sub = sub[sub["method"] == "UP-S-log-std"]
    rows = []
    for alpha in sorted(sub["alpha"].unique(), reverse=True):
        sa = sub[np.isclose(sub["alpha"], alpha)]
        up_a = up_sub[np.isclose(up_sub["alpha"], alpha)].set_index("ticker")

        # 逐学习率汇总
        for m in ["UP-S-log-std"] + tuned_methods:
            sm = sa[sa["method"] == m]
            if sm.empty:
                continue
            rel_gaps = []
            if not up_a.empty and m != "UP-S-log-std":
                merged = up_a[["tick_loss"]].join(
                    sm.set_index("ticker")[["tick_loss"]], lsuffix="_up", rsuffix="_m", how="inner"
                ).dropna()
                if not merged.empty:
                    rel_gaps = ((merged["tick_loss_up"] / merged["tick_loss_m"]) - 1.0) * 100.0
            rows.append(
                {
                    "alpha": float(alpha),
                    "method": m,
                    "n_assets": int(len(sm)),
                    "pass_both": int(sm["pass_both"].sum()),
                    "breach_rate_pct": round(float(sm["breach_rate"].mean()) * 100.0, 3),
                    "tick_loss_bps": round(float(sm["tick_loss"].mean()) * 1e4, 3)
                    if sm["tick_loss"].notna().any()
                    else float("nan"),
                    "up_vs_method_med_gap_pct": round(float(np.median(rel_gaps)), 2) if len(rel_gaps) else float("nan"),
                    "up_vs_method_min_gap_pct": round(float(np.min(rel_gaps)), 2) if len(rel_gaps) else float("nan"),
                    "up_vs_method_max_gap_pct": round(float(np.max(rel_gaps)), 2) if len(rel_gaps) else float("nan"),
                }
            )

        # 事后最佳学习率（Oracle-LR：在 SF-OGD 和 ACI 中按 (ticker, alpha) 选最优）
        for fam in ("SFOGD", "ACI"):
            fam_methods = [m for m in tuned_methods if parse_method(m).base == fam]
            if not fam_methods:
                continue
            sf = sa[sa["method"].isin(fam_methods)]
            if sf.empty:
                continue
            best_rows = []
            for tk, g in sf.groupby("ticker"):
                g_pass = g[g["pass_both"] & g["tick_loss"].notna()]
                cand = g_pass if not g_pass.empty else g[g["tick_loss"].notna()]
                if cand.empty:
                    continue
                best_rows.append(cand.loc[cand["tick_loss"].idxmin()])
            if not best_rows:
                continue
            bdf = pd.DataFrame(best_rows)
            rel_gaps = []
            if not up_a.empty:
                merged = up_a[["tick_loss"]].join(
                    bdf.set_index("ticker")[["tick_loss"]], lsuffix="_up", rsuffix="_best", how="inner"
                ).dropna()
                if not merged.empty:
                    rel_gaps = ((merged["tick_loss_up"] / merged["tick_loss_best"]) - 1.0) * 100.0
            rows.append(
                {
                    "alpha": float(alpha),
                    "method": f"{fam}-OracleLR",
                    "n_assets": int(len(bdf)),
                    "pass_both": int(bdf["pass_both"].sum()),
                    "breach_rate_pct": round(float(bdf["breach_rate"].mean()) * 100.0, 3),
                    "tick_loss_bps": round(float(bdf["tick_loss"].mean()) * 1e4, 3),
                    "up_vs_method_med_gap_pct": round(float(np.median(rel_gaps)), 2) if len(rel_gaps) else float("nan"),
                    "up_vs_method_min_gap_pct": round(float(np.min(rel_gaps)), 2) if len(rel_gaps) else float("nan"),
                    "up_vs_method_max_gap_pct": round(float(np.max(rel_gaps)), 2) if len(rel_gaps) else float("nan"),
                }
            )

    if not rows:
        return []
    df = pd.DataFrame(rows)
    out_files = [_atomic_write_csv(df, tables_dir / "tab5_cost_of_tuning_free.csv")]

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Learning-rate sensitivity and the cost of being tuning-free. Gap reports the relative tick loss increase of UP-VaR over each method (median [min, max] across assets).}",
        r"\label{tab:cost-tuning-free}",
        r"\small",
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"$\alpha$ & Method & Pass & Breach (\%) & Tick Loss (bps) & UP-VaR Gap (\%) \\",
        r"\midrule",
    ]
    prev_a = None
    for _, row in df.iterrows():
        if prev_a is not None and not np.isclose(row["alpha"], prev_a):
            lines.append(r"\midrule")
        prev_a = row["alpha"]
        disp = _tex_escape(_DISPLAY_NAMES.get(row["method"], row["method"]))
        if row["method"] == "UP-S-log-std":
            disp = rf"\textbf{{{disp}}}"
        tl_str = f"{row['tick_loss_bps']:.2f}" if pd.notna(row["tick_loss_bps"]) else "--"
        if pd.notna(row["up_vs_method_med_gap_pct"]):
            gap_str = (
                f"{row['up_vs_method_med_gap_pct']:+.1f} "
                f"[{row['up_vs_method_min_gap_pct']:+.1f}, {row['up_vs_method_max_gap_pct']:+.1f}]"
            )
        else:
            gap_str = "--"
        lines.append(
            f"{row['alpha']*100:.1f}\\% & {disp} & {int(row['pass_both'])}/{int(row['n_assets'])} "
            f"& {row['breach_rate_pct']:.2f} & {tl_str} & {gap_str} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    out_files.append(_atomic_write_text("\n".join(lines), tables_dir / "tab5_cost_of_tuning_free.tex"))
    return out_files


# --------------------------------------------------------------------------- 图 4：滚动突破率
def _make_fig4_rolling_breach(results_dir: Path, out_dir: Path, cfg: dict) -> list[Path]:
    import matplotlib.dates as mdates

    var_dir = results_dir / "var"
    if not var_dir.exists():
        return []

    preferred = [t for t in ("SPY", "BTC-USD", "QQQ", "NVDA") if (var_dir / f"{t}.csv").exists()]
    if not preferred:
        preferred = sorted(p.stem for p in var_dir.glob("*.csv"))
    tickers = preferred[:2]
    if not tickers:
        return []

    target_methods = ["UP-S-log-std", "SFOGD1", "DtACI-cap", "GARCHt", "RM"]
    alpha = 0.01 if 0.01 in cfg.get("alphas", [0.01]) else float(min(cfg.get("alphas", [0.01])))
    test_start = pd.Timestamp(cfg["test_start"])
    window = 250

    fig, axes = plt.subplots(
        1, len(tickers), figsize=(WIDTH_FULL, 2.45), sharey=True, squeeze=False
    )
    plotted_any = False
    ymax_seen = 0.0
    panel_tags = ["(a)", "(b)", "(c)", "(d)"]

    for idx, (ax, tk) in enumerate(zip(axes[0], tickers)):
        vdf = read_csv(var_dir / f"{tk}.csv", "var")
        sub = vdf[(vdf["vol"] == "ewma") & np.isclose(vdf["alpha"], alpha) & (vdf["date"] >= test_start)]
        if sub.empty:
            continue
        present = [m for m in target_methods if m in set(sub["method"])]
        if not present:
            present = sorted(sub["method"].unique(), key=_method_sort_key)[:4]

        # Basel 99% 红绿灯淡色分区背景（<2% 绿灯，2%-4% 黄灯，>=4% 红灯）
        if np.isclose(alpha, 0.01):
            ax.axhspan(0.0, 2.0, color="#2ca02c", alpha=0.045, zorder=0)
            ax.axhspan(2.0, 4.0, color="#f39c12", alpha=0.06, zorder=0)
            ax.axhspan(4.0, 6.5, color="#d62728", alpha=0.06, zorder=0)

        for m in present:
            sm = sub[sub["method"] == m].sort_values("date")
            if len(sm) < window:
                continue
            roll = sm["breach"].rolling(window, min_periods=window).mean() * 100.0
            ymax_seen = max(ymax_seen, float(roll.max(skipna=True)))
            is_ours = m == "UP-S-log-std"
            lw = 1.65 if is_ours else (1.15 if m in ("SFOGD1", "DtACI-cap") else 1.0)
            ls = "-" if is_ours else ("--" if m in ("RM", "GARCHt") else "-.")
            ax.plot(
                sm["date"],
                roll,
                label=_DISPLAY_NAMES.get(m, m),
                color=_COLORS.get(m),
                linewidth=lw,
                linestyle=ls,
                alpha=0.98 if is_ours else 0.85,
                zorder=4 if is_ours else 3,
            )
            plotted_any = True

        ax.axhline(
            alpha * 100.0,
            color="#222222",
            linestyle=":",
            linewidth=1.0,
            label=f"Target ({alpha*100:.1f}%)",
            zorder=2,
        )
        ax.grid(axis="y", color="#cccccc", linestyle="-", linewidth=0.5, alpha=0.6, zorder=1)
        ax.set_title(f"{panel_tags[idx]} {tk}", fontsize=9, fontweight="bold", pad=5)
        ax.xaxis.set_major_locator(mdates.YearLocator(base=1))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.tick_params(axis="x", labelsize=7.5)
        ax.tick_params(axis="y", labelsize=8)

    if not plotted_any:
        plt.close(fig)
        return []

    top_y = max(4.6, np.ceil(ymax_seen * 1.08 * 2.0) / 2.0)
    axes[0, 0].set_ylim(-0.15, top_y)
    axes[0, 0].set_ylabel(f"250-Day Breach Rate (%)\n($\\alpha = {alpha*100:.1f}\\%$)", fontsize=8.5)

    # 在最右侧子图右边缘轻标注 Basel 分区
    if np.isclose(alpha, 0.01):
        ax_r = axes[0, -1]
        for y_pos, txt, col in (
            (0.35, "Green", "#2e7d32"),
            (3.65, "Yellow", "#b9770e"),
            (min(top_y - 0.25, 4.45), "Red", "#b03a2e"),
        ):
            if y_pos < top_y:
                ax_r.text(
                    0.985,
                    y_pos,
                    txt,
                    transform=ax_r.get_yaxis_transform(),
                    ha="right",
                    va="center",
                    fontsize=6.5,
                    color=col,
                    alpha=0.85,
                    bbox=dict(facecolor="white", alpha=0.65, edgecolor="none", pad=0.8),
                )

    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        ncol = 3 if len(labels) == 6 else min(len(labels), 5)
        top_adj = 0.76 if len(labels) > ncol else 0.80
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 1.03),
            ncol=ncol,
            frameon=False,
            fontsize=7.8,
            columnspacing=1.2,
            handlelength=2.0,
        )
    else:
        top_adj = 0.88
    fig.subplots_adjust(top=top_adj, bottom=0.16, left=0.12, right=0.98, wspace=0.10)
    return [savefig(fig, out_dir / "fig4_rolling_breach.pdf")]


# --------------------------------------------------------------------------- 图 5：DtACI 无穷 VaR 比例
def _make_fig5_dtaci_inf(vt: pd.DataFrame, out_dir: Path, cfg: dict | None = None) -> list[Path]:
    sub = vt[(vt["vol"] == "ewma") & (vt["period"] == "test") & (vt["method"] == "DtACI-raw")].copy()
    if sub.empty:
        return []
    sets = _select_sets(sub)
    sub = sub[sub["set"].isin(sets)]
    if sub.empty:
        return []

    # 按 dev -> heldout 逻辑顺序排列资产
    cfg_order = list((cfg or {}).get("dev", [])) + list((cfg or {}).get("heldout", [])) + list((cfg or {}).get("synthetic", []))
    present_tks = list(sub["ticker"].unique())
    tickers = [t for t in cfg_order if t in present_tks] + sorted(t for t in present_tks if t not in cfg_order)
    dev_count = sum(1 for t in tickers if t in set((cfg or {}).get("dev", [])))
    has_split = dev_count > 0 and dev_count < len(tickers) and "heldout" in sets

    alphas = sorted(sub["alpha"].unique(), reverse=True)
    x = np.arange(len(tickers), dtype=float)
    width = 0.72 / max(len(alphas), 1)
    palette = ["#c6dbef", "#6baed6", "#08519c"]

    fig, ax = plt.subplots(figsize=(WIDTH_FULL, 2.35))
    ax.grid(axis="y", color="#cccccc", linestyle="-", linewidth=0.5, alpha=0.65, zorder=0)

    min_alpha = min(alphas)
    vals_min_alpha = []
    for i, a in enumerate(alphas):
        sa = sub[np.isclose(sub["alpha"], a)].set_index("ticker")
        vals = [float(sa.loc[t, "inf_share"]) * 100.0 if t in sa.index else 0.0 for t in tickers]
        if np.isclose(a, min_alpha):
            vals_min_alpha = vals
        offset = (i - (len(alphas) - 1) / 2.0) * width
        bars = ax.bar(
            x + offset,
            vals,
            width=width * 0.90,
            label=f"$\\alpha = {a*100:.1f}\\%$",
            color=palette[i % len(palette)],
            edgecolor="white",
            linewidth=0.5,
            zorder=3,
        )
        for rect, v in zip(bars, vals):
            if np.isclose(a, min_alpha) and v > 0.05:
                ax.text(
                    rect.get_x() + rect.get_width() / 2.0,
                    v + 0.55,
                    f"{v:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    fontweight="bold",
                    color="#08306b",
                )
            elif (not np.isclose(a, min_alpha)) and v >= 0.5:
                ax.text(
                    rect.get_x() + rect.get_width() / 2.0,
                    v + 0.45,
                    f"{v:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=6.2,
                    color="#2b5c8f",
                )

    ymax = float(sub["inf_share"].max()) * 100.0
    top_y = max(5.0, ymax * 1.24)
    ax.set_ylim(0, top_y)

    if vals_min_alpha and np.mean(vals_min_alpha) > 0.5:
        mean_v = float(np.mean(vals_min_alpha))
        ax.axhline(
            mean_v,
            color="#c0392b",
            linestyle="--",
            linewidth=1.0,
            alpha=0.85,
            label=f"Mean ($\\alpha={min_alpha*100:.1f}\\%$): {mean_v:.1f}%",
            zorder=2,
        )

    if has_split:
        ax.axvline(dev_count - 0.5, color="#888888", linestyle=":", linewidth=0.9, zorder=2)
        ax.text((dev_count - 1) / 2.0, top_y * 0.94, "Development", ha="center", va="top", fontsize=7.5, color="#555555")
        ax.text(
            dev_count + (len(tickers) - dev_count - 1) / 2.0,
            top_y * 0.94,
            "Held-out",
            ha="center",
            va="top",
            fontsize=7.5,
            color="#555555",
        )

    ax.set_xticks(x)
    rot = 0 if len(tickers) <= 5 else 22
    ha = "center" if rot == 0 else "right"
    ax.set_xticklabels(tickers, rotation=rot, ha=ha, fontsize=8)
    ax.set_ylabel("Infinite VaR Days (%)", fontsize=8.5)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.18),
        ncol=min(len(alphas) + 1, 4),
        frameon=False,
        fontsize=7.6,
        columnspacing=1.1,
    )
    fig.subplots_adjust(top=0.84, bottom=0.16 if rot == 0 else 0.24, left=0.11, right=0.98)
    return [savefig(fig, out_dir / "fig5_dtaci_inf_share.pdf")]


# --------------------------------------------------------------------------- 图 8：学习率敏感性
def _make_fig8_lr_sensitivity(vt: pd.DataFrame, out_dir: Path) -> list[Path]:
    sub = vt[(vt["vol"] == "ewma") & (vt["period"] == "test")].copy()
    if sub.empty:
        return []
    sets = _select_sets(sub)
    sub = sub[sub["set"].isin(sets)]

    families = []
    for fam in ("SFOGD", "ACI"):
        ms = [m for m in sub["method"].unique() if parse_method(m).base == fam]
        if len(ms) >= 2:
            ms_sorted = sorted(ms, key=lambda m: parse_method(m).lr)
            families.append((fam, ms_sorted))
    if not families:
        return []

    up_sub = sub[sub["method"] == "UP-S-log-std"]
    alpha_focus = 0.01 if np.isclose(sub["alpha"], 0.01).any() else float(sub["alpha"].min())

    fig, axes = plt.subplots(2, len(families), figsize=(WIDTH_FULL, 3.65), squeeze=False)
    fam_titles = {"SFOGD": "SF-OGD", "ACI": "ACI"}
    tags = [["(a)", "(b)"], ["(c)", "(d)"]]

    for col, (fam, ms_sorted) in enumerate(families):
        lrs = [parse_method(m).lr for m in ms_sorted]
        lr_labels = [f"{lr:g}" for lr in lrs]
        pass_rates, tl_vals, inf_vals = [], [], []
        for m in ms_sorted:
            sm_all = sub[sub["method"] == m]
            pass_rates.append(float(sm_all["pass_both"].mean()) * 100.0)
            sm_a = sm_all[np.isclose(sm_all["alpha"], alpha_focus)]
            tl_vals.append(float(sm_a["tick_loss"].mean()) * 1e4 if sm_a["tick_loss"].notna().any() else np.nan)
            inf_vals.append(float(sm_a["inf_share"].mean()) * 100.0 if not sm_a.empty else 0.0)

        # ---- 上排：回测通过率
        ax_top = axes[0, col]
        ax_top.grid(axis="y", color="#cccccc", linestyle="-", linewidth=0.5, alpha=0.6, zorder=0)
        ax_top.plot(
            lrs, pass_rates, marker="o", markersize=5.5, color="#D55E00", linewidth=1.6,
            label="Fixed-$\\gamma$ method", zorder=3,
        )
        for xi, yi in zip(lrs, pass_rates):
            va = "bottom" if yi < 85 else "top"
            dy = 5 if yi < 85 else -8
            ax_top.annotate(
                f"{yi:.0f}%", (xi, yi), xytext=(0, dy), textcoords="offset points",
                ha="center", va=va, fontsize=7.0, color="#8c3b00",
            )
        if not up_sub.empty:
            up_pass = float(up_sub["pass_both"].mean()) * 100.0
            ax_top.axhline(
                up_pass, color=_COLORS["UP-S-log-std"], linestyle="--", linewidth=1.35,
                label="UP-VaR (tuning-free)", zorder=2,
            )
        ax_top.set_xscale("log")
        ax_top.margins(x=0.14)
        ax_top.set_xticks(lrs)
        ax_top.set_xticklabels(lr_labels, fontsize=7.8)
        ax_top.xaxis.set_minor_locator(plt.NullLocator())
        ax_top.set_ylim(-10, 114)
        ax_top.set_yticks([0, 25, 50, 75, 100])
        ax_top.set_title(f"{tags[0][col]} {fam_titles.get(fam, fam)}: Backtest Pass Rate", fontsize=8.8, fontweight="bold", pad=5)
        if col == 0:
            ax_top.set_ylabel("Pass Rate (%)", fontsize=8.5)

        # ---- 下排：99% Tick Loss（若存在无穷 VaR，叠加右副轴清晰揭示！）
        ax_bot = axes[1, col]
        ax_bot.grid(axis="y", color="#cccccc", linestyle="-", linewidth=0.5, alpha=0.6, zorder=0)
        ax_bot.plot(
            lrs, tl_vals, marker="s", markersize=5.2, color="#009E73", linewidth=1.6,
            label="Tick Loss (finite days)", zorder=4,
        )
        if not up_sub.empty:
            up_a = up_sub[np.isclose(up_sub["alpha"], alpha_focus)]
            if up_a["tick_loss"].notna().any():
                ax_bot.axhline(
                    float(up_a["tick_loss"].mean()) * 1e4,
                    color=_COLORS["UP-S-log-std"], linestyle="--", linewidth=1.35,
                    label="UP-VaR (tuning-free)", zorder=3,
                )

        has_inf = any(v > 0.5 for v in inf_vals)
        if has_inf:
            # 统一底部 y 轴尺度以免放大微小的 0.3 bps 波动，同时右轴标出无穷 VaR 比例
            fin_tl = [v for v in tl_vals if np.isfinite(v)]
            lo_y = max(0.0, min(fin_tl) * 0.72) if fin_tl else 0.0
            hi_y = max(fin_tl) * 1.30 if fin_tl else 15.0
            ax_bot.set_ylim(lo_y, hi_y)
            ax2 = ax_bot.twinx()
            ax2.spines["top"].set_visible(False)
            ax2.spines["right"].set_visible(True)
            ax2.spines["right"].set_color("#b03a2e")
            ax2.plot(
                lrs, inf_vals, marker="^", markersize=5.0, color="#c0392b", linestyle=":",
                linewidth=1.35, label="Infinite VaR (%)", zorder=2,
            )
            ax2.fill_between(lrs, 0, inf_vals, color="#c0392b", alpha=0.10, zorder=1)
            ax2.set_ylim(0, max(50.0, max(inf_vals) * 1.22))
            ax2.set_ylabel("Infinite VaR (%)", fontsize=8.0, color="#b03a2e")
            ax2.tick_params(axis="y", labelsize=7.5, colors="#b03a2e")
            for xi, iv in zip(lrs, inf_vals):
                if iv >= 1.0:
                    ax2.annotate(
                        f"{iv:.1f}% inf", (xi, iv), xytext=(-4, 4), textcoords="offset points",
                        ha="right" if xi == lrs[-1] else "center", va="bottom",
                        fontsize=6.8, color="#a93226", fontweight="bold",
                    )
        else:
            fin_tl = [v for v in tl_vals if np.isfinite(v)]
            if fin_tl:
                ax_bot.set_ylim(0, max(fin_tl) * 1.22)
                for xi, yi in zip(lrs, tl_vals):
                    if np.isfinite(yi):
                        ax_bot.annotate(
                            f"{yi:.1f}", (xi, yi), xytext=(0, 5), textcoords="offset points",
                            ha="center", va="bottom", fontsize=7.0, color="#006b4f",
                        )

        ax_bot.set_xscale("log")
        ax_bot.margins(x=0.14)
        ax_bot.set_xticks(lrs)
        ax_bot.set_xticklabels(lr_labels, fontsize=7.8)
        ax_bot.xaxis.set_minor_locator(plt.NullLocator())
        ax_bot.set_xlabel("Learning Rate $\\gamma$ (log scale)", fontsize=8.2)
        ax_bot.set_title(
            f"{tags[1][col]} {fam_titles.get(fam, fam)}: $\\alpha={alpha_focus*100:.1f}\\%$ Loss"
            + (" & Inf. Share" if has_inf else ""),
            fontsize=8.8, fontweight="bold", pad=5,
        )
        if col == 0:
            ax_bot.set_ylabel("Tick Loss (bps)", fontsize=8.5)

    # 顶部共享精简图例（仅在含对比元素时显示）
    handles, labels = [], []
    for ax in (axes[0, 0], axes[1, 0]):
        for h, lb in zip(*ax.get_legend_handles_labels()):
            if lb not in labels:
                handles.append(h)
                labels.append(lb)
    if len(families) >= 2:
        # 补上右副轴红虚线图例
        h_inf = plt.Line2D([0], [0], color="#c0392b", linestyle=":", marker="^", markersize=4.5, label="Infinite VaR (%)")
        handles.append(h_inf)
        labels.append("Infinite VaR (%)")
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.02),
        ncol=min(len(labels), 4), frameon=False, fontsize=7.6, columnspacing=1.0,
    )
    fig.subplots_adjust(top=0.86, bottom=0.13, left=0.11, right=0.90, hspace=0.42, wspace=0.28)
    return [savefig(fig, out_dir / "fig8_lr_sensitivity.pdf")]


def make(results_dir: Path, out_dir: Path, cfg: dict) -> list:
    """生成 P4 负责的全部图表与表格，返回写出的文件路径列表。"""
    apply_style()
    results_dir = Path(results_dir)
    out_dir = Path(out_dir)
    tables_dir = results_dir / "tables"

    vt_path = results_dir / "tests" / "var_tests.csv"
    dm_path = results_dir / "tests" / "dm.csv"
    if not vt_path.exists():
        return []

    vt = read_csv(vt_path, "var_tests")
    dm = read_csv(dm_path, "dm") if dm_path.exists() else None
    # 正文的表 3/3b/5、图 5/8 只用开发集（论文第 6 节的数字都来自开发集）。M3 公布留出集之后，
    # 留出集由 P5 的表 6（开发集 vs 留出集）和附录表 A1 汇报，不混进这里，保证正文数字仍能追溯到这些 CSV。（P5 集成）
    if (vt["set"] == "dev").any():
        vt = vt[vt["set"] == "dev"]

    files: list[Path] = []
    files.extend(_make_table3(vt, dm, tables_dir))
    files.extend(_make_table3b_crisis(vt, tables_dir))
    files.extend(_make_table5(vt, tables_dir))
    files.extend(_make_fig4_rolling_breach(results_dir, out_dir, cfg))
    files.extend(_make_fig5_dtaci_inf(vt, out_dir, cfg))
    files.extend(_make_fig8_lr_sensitivity(vt, out_dir))
    return files
