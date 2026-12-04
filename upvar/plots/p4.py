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
    "UP-S-log-std": "#1b6ca8",
    "DtACI-cap": "#d95f02",
    "DtACI-raw": "#e7298a",
    "SFOGD1": "#1b9e77",
    "GARCHt": "#7570b3",
    "RM": "#a6761d",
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
    var_dir = results_dir / "var"
    if not var_dir.exists():
        return []

    preferred = [t for t in ("SPY", "BTC-USD", "QQQ", "NVDA") if (var_dir / f"{t}.csv").exists()]
    if not preferred:
        preferred = sorted(p.stem for p in var_dir.glob("*.csv"))
    tickers = preferred[:2]
    if not tickers:
        return []

    target_methods = ["UP-S-log-std", "RM", "GARCHt", "DtACI-cap", "SFOGD1"]
    alpha = 0.01 if 0.01 in cfg.get("alphas", [0.01]) else float(min(cfg.get("alphas", [0.01])))
    test_start = pd.Timestamp(cfg["test_start"])
    window = 250

    fig, axes = plt.subplots(1, len(tickers), figsize=(WIDTH_FULL, 2.35), sharey=True, squeeze=False)
    plotted_any = False
    for ax, tk in zip(axes[0], tickers):
        vdf = read_csv(var_dir / f"{tk}.csv", "var")
        sub = vdf[(vdf["vol"] == "ewma") & np.isclose(vdf["alpha"], alpha) & (vdf["date"] >= test_start)]
        if sub.empty:
            continue
        present = [m for m in target_methods if m in set(sub["method"])]
        if not present:
            present = sorted(sub["method"].unique(), key=_method_sort_key)[:4]
        for m in present:
            sm = sub[sub["method"] == m].sort_values("date")
            if len(sm) < window:
                continue
            roll = sm["breach"].rolling(window, min_periods=window).mean() * 100.0
            lw = 1.6 if m == "UP-S-log-std" else 1.0
            ls = "-" if m == "UP-S-log-std" else ("--" if m in ("RM", "GARCHt") else "-.")
            ax.plot(
                sm["date"],
                roll,
                label=_DISPLAY_NAMES.get(m, m),
                color=_COLORS.get(m),
                linewidth=lw,
                linestyle=ls,
                alpha=0.95 if m == "UP-S-log-std" else 0.80,
            )
            plotted_any = True
        ax.axhline(alpha * 100.0, color="black", linestyle=":", linewidth=0.9, label=f"Target ({alpha*100:.1f}%)")
        if np.isclose(alpha, 0.01):
            ax.axhline(5.0 / 250.0 * 100.0, color="#c0392b", linestyle=":", linewidth=0.7, alpha=0.6)
        ax.set_title(f"{tk} (250-day rolling breach, $\\alpha={alpha*100:.1f}\\%$)")
        ax.set_xlabel("Date")
        ax.tick_params(axis="x", rotation=25)
    if not plotted_any:
        plt.close(fig)
        return []

    axes[0, 0].set_ylabel("Rolling Breach Rate (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=min(len(labels), 3), frameon=False)
    fig.tight_layout()
    return [
        savefig(fig, out_dir / "fig4_rolling_breach.pdf"),
    ]


# --------------------------------------------------------------------------- 图 5：DtACI 无穷 VaR 比例
def _make_fig5_dtaci_inf(vt: pd.DataFrame, out_dir: Path) -> list[Path]:
    sub = vt[(vt["vol"] == "ewma") & (vt["period"] == "test") & (vt["method"] == "DtACI-raw")].copy()
    if sub.empty:
        return []
    sets = _select_sets(sub)
    sub = sub[sub["set"].isin(sets)]
    if sub.empty:
        return []

    alphas = sorted(sub["alpha"].unique(), reverse=True)
    tickers = sorted(sub["ticker"].unique())
    x = np.arange(len(tickers))
    width = 0.75 / max(len(alphas), 1)
    palette = ["#9ecae1", "#4292c6", "#084594"]

    fig, ax = plt.subplots(figsize=(WIDTH_FULL, 2.3))
    for i, a in enumerate(alphas):
        sa = sub[np.isclose(sub["alpha"], a)].set_index("ticker")
        vals = [float(sa.loc[t, "inf_share"]) * 100.0 if t in sa.index else 0.0 for t in tickers]
        offset = (i - (len(alphas) - 1) / 2.0) * width
        bars = ax.bar(
            x + offset,
            vals,
            width=width * 0.92,
            label=f"$\\alpha = {a*100:.1f}\\%$",
            color=palette[i % len(palette)],
        )
        if np.isclose(a, min(alphas)):
            for rect, v in zip(bars, vals):
                if v > 0.1:
                    ax.text(
                        rect.get_x() + rect.get_width() / 2.0,
                        v + 0.5,
                        f"{v:.1f}%",
                        ha="center",
                        va="bottom",
                        fontsize=7,
                    )

    ax.set_xticks(x)
    ax.set_xticklabels(tickers, rotation=20, ha="right")
    ax.set_ylabel("Infinite VaR Days (%)")
    ax.set_title("Share of Test Days with Infinite VaR in DtACI (raw)")
    ax.legend(frameon=False, ncol=len(alphas))
    ymax = float(sub["inf_share"].max()) * 100.0
    ax.set_ylim(0, max(5.0, ymax * 1.18))
    fig.tight_layout()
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
    fig, axes = plt.subplots(2, len(families), figsize=(WIDTH_FULL, 3.6), squeeze=False)
    alpha_focus = 0.01 if np.isclose(sub["alpha"], 0.01).any() else float(sub["alpha"].min())

    for col, (fam, ms_sorted) in enumerate(families):
        lrs = [parse_method(m).lr for m in ms_sorted]
        pass_rates = []
        tl_vals = []
        for m in ms_sorted:
            sm_all = sub[sub["method"] == m]
            pass_rates.append(float(sm_all["pass_both"].mean()) * 100.0)
            sm_a = sm_all[np.isclose(sm_all["alpha"], alpha_focus)]
            tl_vals.append(float(sm_a["tick_loss"].mean()) * 1e4 if sm_a["tick_loss"].notna().any() else np.nan)

        ax_top = axes[0, col]
        ax_top.plot(lrs, pass_rates, marker="o", color="#d95f02", linewidth=1.4, label=fam)
        if not up_sub.empty:
            up_pass = float(up_sub["pass_both"].mean()) * 100.0
            ax_top.axhline(up_pass, color=_COLORS["UP-S-log-std"], linestyle="--", linewidth=1.2, label="UP-VaR")
        ax_top.set_xscale("log")
        ax_top.set_ylim(-5, 108)
        ax_top.set_title(f"{fam} Learning-Rate Sensitivity")
        if col == 0:
            ax_top.set_ylabel("Backtest Pass Rate (%)")
        ax_top.legend(frameon=False, loc="lower right")

        ax_bot = axes[1, col]
        ax_bot.plot(lrs, tl_vals, marker="s", color="#1b9e77", linewidth=1.4, label=fam)
        if not up_sub.empty:
            up_a = up_sub[np.isclose(up_sub["alpha"], alpha_focus)]
            if up_a["tick_loss"].notna().any():
                ax_bot.axhline(
                    float(up_a["tick_loss"].mean()) * 1e4,
                    color=_COLORS["UP-S-log-std"],
                    linestyle="--",
                    linewidth=1.2,
                    label="UP-VaR",
                )
        ax_bot.set_xscale("log")
        ax_bot.set_xlabel("Learning Rate $\\gamma$ (log scale)")
        if col == 0:
            ax_bot.set_ylabel(f"Tick Loss (bps, $\\alpha={alpha_focus*100:.1f}\\%$)")
        ax_bot.legend(frameon=False, loc="upper right")

    fig.tight_layout()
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

    files: list[Path] = []
    files.extend(_make_table3(vt, dm, tables_dir))
    files.extend(_make_table3b_crisis(vt, tables_dir))
    files.extend(_make_table5(vt, tables_dir))
    files.extend(_make_fig4_rolling_breach(results_dir, out_dir, cfg))
    files.extend(_make_fig5_dtaci_inf(vt, out_dir))
    files.extend(_make_fig8_lr_sensitivity(vt, out_dir))
    return files
