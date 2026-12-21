"""P2 的图表。表 2（模拟）、图 6（半衰期：理论 vs 实测）、图 7（覆盖偏差随 α 的变化）。

约定见 upvar/plots/style.py：只读 results_dir 下的 CSV，不联网、不重算，用 style.savefig 保存。
对不完整的结果（还没有 S1 模拟或 E5 机制结果）优雅跳过，不抛异常。
"""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from upvar.io import read_csv
from upvar.plots.style import WIDTH_FULL, apply_style, savefig

_CORRECTION_ORDER = ["none", "J", "S"]
_DISPLAY = {"none": "None (raw UP)", "J": "Appendix J", "S": "S (ours)"}
_COLORS = {"none": "#666666", "J": "#d95f02", "S": "#1b6ca8"}
_STYLES = {"none": "--", "J": "-.", "S": "-"}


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


def _sim_path(results_dir: Path) -> Path:
    return results_dir / "sim" / "correction.csv"


def _fmt(x: float, nd: int = 2) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "--"
    return f"{x:.{nd}f}"


# --------------------------------------------------------------------------- 表 2：模拟
def _filter_default_k(sim: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """只保留默认常数的行：none / J 全保留；S 只保留 k_S = cfg 的默认值（敏感性分析的其它 k 剔除）。"""
    if sim.empty:
        return sim
    k_default = float(cfg["correction"]["k_S"])
    keep = (sim["correction"] != "S") | np.isclose(sim["k"], k_default)
    return sim[keep]


def _make_table2(sim: pd.DataFrame, tables_dir: Path, cfg: dict) -> list[Path]:
    """表 2：平均漏掉比例（%），按分布 × T × α × 修正 × 押注域。

    主表取 lin 域（主方法），log 域作为附加列给出，方便直接看出“覆盖率几乎一样”这条自查结论。
    """
    if sim.empty:
        return []
    sub = _filter_default_k(sim, cfg)
    if sub.empty:
        return []

    g = (sub.groupby(["dist", "T", "alpha", "correction", "domain"])["miscoverage"]
         .agg(["mean", "count"]).reset_index())
    g["rel_bias_pct"] = (g["mean"] / g["alpha"] - 1.0) * 100.0
    g["miscoverage_pct"] = g["mean"] * 100.0

    wide = g.pivot_table(index=["dist", "T", "alpha"], columns=["correction", "domain"],
                         values="miscoverage_pct")
    rows = []
    for (dist, T, alpha), r in wide.iterrows():
        row = {"dist": dist, "T": int(T), "alpha": float(alpha)}
        for c in _CORRECTION_ORDER:
            for d in ("lin", "log"):
                key = (c, d)
                v = r.get(key, np.nan) if key in wide.columns else np.nan
                row[f"mis_{c}_{d}"] = round(float(v), 3) if pd.notna(v) else np.nan
        for c in _CORRECTION_ORDER:
            v = r.get((c, "lin"), np.nan) if (c, "lin") in wide.columns else np.nan
            row[f"rel_{c}_lin"] = round(float(v) / (alpha * 100.0) * 100.0 - 100.0, 1) if pd.notna(v) else np.nan
        rows.append(row)
    tab = pd.DataFrame(rows)
    out = [_atomic_write_csv(tab, tables_dir / "tab2_simulation.csv")]

    dist_order = [d for d in ("normal_abs", "t4_abs", "vol_shift", "syn_std") if d in set(tab["dist"])]
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Finite-sample miscoverage (\%) of UP with each $\alpha$ correction, averaged over "
        r"30 random seeds. Evaluation skips the first 100 scores. ``--'' means the corrected "
        r"$\alpha$ is non-positive and UP is undefined (e.g.\ Appendix~J at $\alpha=1\%$, $T=2500$). "
        r"$\log$ and $\mathrm{lin}$ domains give nearly identical coverage, as they must: "
        r"the coverage event is invariant under the monotone transform.}",
        r"\label{tab:simulation}",
        r"\small",
        r"\begin{tabular}{llrrrrrrr}",
        r"\toprule",
        r"Distribution & $T$ & $\alpha$ & None & J & S & None (log) & J (log) & S (log) \\",
        r"\midrule",
    ]
    prev = None
    for _, r in tab.iterrows():
        grp = r["dist"]
        if prev is not None and grp != prev:
            lines.append(r"\midrule")
        prev = grp
        lines.append(
            f"{r['dist'].replace('_', ' ')} & {int(r['T'])} & {r['alpha']*100:.1f}\\% "
            f"& {_fmt(r['mis_none_lin'])} & {_fmt(r['mis_J_lin'])} & {_fmt(r['mis_S_lin'])} "
            f"& {_fmt(r['mis_none_log'])} & {_fmt(r['mis_J_log'])} & {_fmt(r['mis_S_log'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    out.append(_atomic_write_text("\n".join(lines), tables_dir / "tab2_simulation.tex"))
    return out


# --------------------------------------------------------------------------- 图 7：覆盖偏差随 α
def _make_fig7_bias_vs_alpha(sim: pd.DataFrame, out_dir: Path, cfg: dict) -> list[Path]:
    """图 7：|漏掉比例 − α|/α（相对偏差）随 α 的变化。T 取中间值 2500，四个分布平均。"""
    if sim.empty:
        return []
    ts = sorted(sim["T"].unique())
    if not ts:
        return []
    T = 2500 if 2500 in ts else ts[len(ts) // 2]
    sub = _filter_default_k(sim[(sim["T"] == T) & (sim["domain"] == "lin")], cfg)
    if sub.empty:
        return []
    g = sub.groupby(["alpha", "correction"])["miscoverage"].mean().reset_index()
    g["rel"] = (g["miscoverage"] / g["alpha"] - 1.0) * 100.0
    alphas = sorted(g["alpha"].unique())

    fig, ax = plt.subplots(figsize=(WIDTH_FULL * 0.62, 2.1))
    for c in _CORRECTION_ORDER:
        sc = g[g["correction"] == c].set_index("alpha")
        y = [sc.loc[a, "rel"] if a in sc.index else np.nan for a in alphas]
        ax.plot(np.array(alphas) * 100.0, y, marker="o", color=_COLORS[c],
                linestyle=_STYLES[c], linewidth=1.4 if c == "S" else 1.1,
                markersize=4, label=_DISPLAY[c])
    ax.axhline(0.0, color="black", linestyle=":", linewidth=0.9)
    ax.set_xscale("log")
    ax.set_xticks(np.array(alphas) * 100.0)
    ax.set_xticklabels([f"{a*100:g}" for a in alphas])
    ax.minorticks_off()
    ax.set_xlabel(r"Target miscoverage $\alpha$ (%)")
    ax.set_ylabel("Relative bias (%)")
    ax.set_title(f"Coverage bias grows as $\\alpha$ shrinks ($T={T}$, lin domain)")
    ax.legend(frameon=False)
    fig.tight_layout()
    return [savefig(fig, out_dir / "fig7_bias_vs_alpha.pdf")]


# --------------------------------------------------------------------------- 图 6：半衰期
def _make_fig6_halflife(mech: pd.DataFrame | None, out_dir: Path) -> list[Path]:
    """图 6：理论半衰期 vs 实测半衰期（log-log 散点 + 每方法的中位数大点，对角线为 y=x）。"""
    import matplotlib.ticker as mticker

    if mech is None or mech.empty:
        return []
    sub = mech[(mech["halflife_theory"].notna()) & np.isfinite(mech["halflife_theory"])
               & np.isfinite(mech["halflife_empirical"]) & (mech["halflife_theory"] > 0)
               & (mech["halflife_empirical"] > 0)]
    if sub.empty:
        return []

    hi_emp = float(np.quantile(sub["halflife_empirical"], 0.99))
    hi_th = float(sub["halflife_theory"].max())
    x_lo = max(0.5, float(sub["halflife_theory"].min()) * 0.72)
    x_hi = hi_th * 1.25
    y_lo = max(0.8, float(sub["halflife_empirical"].min()) * 0.7) if sub["halflife_empirical"].min() > 1.0 else 0.8
    y_hi = max(hi_emp, hi_th) * 1.25

    known_specs = {
        "UP-S-log-std":    ("UP-VaR (Ours)", "#0072B2", "o"),
        "UP-S-lin-std":    ("UP-S-lin",      "#D55E00", "s"),
        "UP-none-lin-std": ("UP-OCP (raw)",  "#009E73", "^"),
    }
    ordered = [m for m in known_specs if m in set(sub["method"])]
    ordered += [m for m in sorted(sub["method"].unique()) if m not in known_specs]
    cmap = plt.get_cmap("tab10")

    fig, ax = plt.subplots(figsize=(WIDTH_FULL * 0.72, 3.0))
    for i, m in enumerate(ordered):
        sm = sub[sub["method"] == m]
        disp, col, mk = known_specs.get(m, (m, cmap(i % 10), "o"))
        vis = sm[(sm["halflife_empirical"] >= y_lo) & (sm["halflife_empirical"] <= y_hi)]
        ax.scatter(vis["halflife_theory"], vis["halflife_empirical"],
                   s=8, alpha=0.22, color=col, linewidths=0, zorder=2)
        ax.scatter([sm["halflife_theory"].median()], [sm["halflife_empirical"].median()],
                   s=64, marker=mk, color=col, edgecolors="white", linewidths=0.9,
                   label=f"{disp} (median)", zorder=5)

    diag_lo = max(x_lo, y_lo)
    diag_hi = min(x_hi, y_hi)
    if diag_lo < diag_hi:
        ax.plot([diag_lo, diag_hi], [diag_lo, diag_hi], color="#222222", linestyle=":",
                linewidth=1.1, label="$y = x$", zorder=4)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi)
    ticks = [t for t in (40, 60, 100, 200, 300) if x_lo <= t <= x_hi]
    if len(ticks) >= 3:
        ax.set_xticks(ticks)
        ax.xaxis.set_major_formatter(mticker.ScalarFormatter())
        ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.grid(True, which="major", linestyle="-", alpha=0.22, zorder=0)
    ax.set_axisbelow(True)
    ax.set_xlabel(r"Theoretical half-life $\ln 2 / (\alpha_{\mathrm{eff}}\beta_t)$ (days)")
    ax.set_ylabel("Empirical VaR half-life (days)")
    ax.set_title("Post-Breach Decay: Theory vs. Realization", fontweight="bold")
    ax.legend(frameon=True, facecolor="white", framealpha=0.88, edgecolor="none",
              fontsize=7.5, loc="lower right")
    fig.tight_layout()
    return [savefig(fig, out_dir / "fig6_halflife.pdf")]


def make(results_dir: Path, out_dir: Path, cfg: dict) -> list:
    """生成 P2 负责的全部图表，返回写出的文件路径列表。"""
    apply_style()
    results_dir = Path(results_dir)
    out_dir = Path(out_dir)
    tables_dir = results_dir / "tables"

    sim_path = _sim_path(results_dir)
    sim = read_csv(sim_path, "sim_correction") if sim_path.exists() else pd.DataFrame()

    mech_path = results_dir / "mech" / "halflife.csv"
    mech = read_csv(mech_path, "mech_halflife") if mech_path.exists() else None

    files: list[Path] = []
    files.extend(_make_table2(sim, tables_dir, cfg))
    files.extend(_make_fig7_bias_vs_alpha(sim, out_dir, cfg))
    files.extend(_make_fig6_halflife(mech, out_dir))
    return files
