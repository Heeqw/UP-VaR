"""P5 的图表。图 1（流程图）、表 6（开发集 vs 留出集）、表 6b（EWMA vs GARCH，H8）、表 7（仓位控制，可选）。

约定见 upvar/plots/style.py：只读 results_dir 下的 CSV，不联网、不重算，用 style.savefig 保存。

* 表 6 只在 results/tests/var_tests.csv 里同时有 dev 和 heldout 两个集合时生成（即 M3 公布之后）。
  每一行是第 9 节的一个预设比较（H1–H5、H7），分别在两个集合上计算，最后一列给出结论方向是否一致（H6）。
* 表 6b 需要 E6（vol=garch）的结果。
* 表 7 需要 results/strategy/{ticker}.csv（E7，config 中 strategy.enabled=true）。
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from upvar.io import read_csv
from upvar.plots.style import WIDTH_FULL, savefig

UP = "UP-S-log-std"
_SETS = ("dev", "heldout")
_SET_LABEL = {"dev": "Dev", "heldout": "Held-out"}

_NAMES = {
    "UP-S-log-std": "UP-VaR", "UP-S-lin-std": "UP-S-lin", "UP-J-lin-std": "UP-J-lin",
    "UP-none-lin-std": "UP-OCP", "UP-none-log-std": "UP-none-log", "UP-J-log-std": "UP-J-log",
    "UP-S-log-ret": "UP-S-log (ret)", "DtACI-raw": "DtACI (raw)", "DtACI-cap": "DtACI (cap)",
    "SFOGD0.01": "SF-OGD 0.01", "SFOGD0.1": "SF-OGD 0.1", "SFOGD1": "SF-OGD 1", "SFOGD10": "SF-OGD 10",
    "ACI0.001": "ACI 0.001", "ACI0.01": "ACI 0.01", "ACI0.05": "ACI 0.05",
    "GARCHt": "GARCH-t", "RM": "RiskMetrics", "HS250": "HS-250", "KT": "KT", "KT-S-log": "KT-S-log",
    "BH": "Buy \\& hold",
}


# --------------------------------------------------------------------------- 写文件（与 p4 同样的原子写，LF 行尾）
def _write_text(text: str, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)
    return path


def _write_csv(df: pd.DataFrame, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False, lineterminator="\n", float_format="%.6g")
    os.replace(tmp, path)
    return path


def _pct(x: float, nd: int = 1) -> str:
    return "--" if not np.isfinite(x) else f"{100 * x:.{nd}f}\\%"


# --------------------------------------------------------------------------- 图 1：流程图
def _make_fig1(out_dir: Path) -> list[Path]:
    """图 1：UP-VaR 流程。论文风格：Times 字体 + STIX 数学、白底细线框、只有我们的两处修改用强调色。

    坐标单位就是英寸（axes 铺满整张图），所以圆形标记不会变形。
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

    W, H = WIDTH_FULL, 1.55
    ink, mute, accent, tint = "#1A1A1A", "#5A5A5A", "#1F5FA8", "#EEF3FA"
    rc = {"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
          "mathtext.fontset": "stix", "font.size": 9, "axes.linewidth": 0}
    with plt.rc_context(rc):
        fig = plt.figure(figsize=(W, H))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, W)
        ax.set_ylim(0, H)
        ax.axis("off")

        def box(x0, x1, yc, h, text, edge=ink, size=9, lw=0.6):
            ax.add_patch(FancyBboxPatch((x0, yc - h / 2), x1 - x0, h, boxstyle="round,pad=0,rounding_size=0.03",
                                        lw=lw, ec=edge, fc="white", zorder=2))
            ax.text((x0 + x1) / 2, yc, text, ha="center", va="center", fontsize=size, color=ink, zorder=3)

        def label(x, y, text, color=mute, size=8, style="normal"):
            ax.text(x, y, text, ha="center", va="bottom", fontsize=size, color=color, style=style)

        def arrow(p, q, color=ink):
            ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=6.5, lw=0.6, color=color,
                                         shrinkA=0, shrinkB=0, zorder=4))

        def mark(x, y, n):
            ax.add_patch(Circle((x, y), 0.064, fc="white", ec=accent, lw=0.6, zorder=5))
            ax.text(x, y - 0.004, str(n), ha="center", va="center", fontsize=6.5, color=accent, zorder=6)

        yc, h = 0.98, 0.40          # 主行中线与框高
        top = yc + h / 2 + 0.05      # 框上方的阶段名

        # 输入 → 因果预测 → 标准化分数
        ax.text(0.17, yc, r"$r_t$", ha="center", va="center", fontsize=10)
        label(0.17, top, "returns")
        arrow((0.30, yc), (0.46, yc))
        box(0.46, 1.30, yc, h, r"$\hat\mu_t,\ \hat\sigma_t$")
        label(0.88, top, "causal forecast")
        arrow((1.30, yc), (1.46, yc))
        box(1.46, 2.42, yc, h, r"$S_t=\dfrac{\hat\mu_t-r_t}{\hat\sigma_t}$")
        label(1.94, top, "standardized score")
        arrow((2.42, yc), (2.72, yc))

        # UP-VaR 校准层（虚线框）：e^(.) → UP-OCP(α_eff) → ln(.)
        bx0, bx1, by0, by1 = 2.60, 4.50, yc - 0.33, yc + 0.33
        ax.add_patch(FancyBboxPatch((bx0, by0), bx1 - bx0, by1 - by0, boxstyle="round,pad=0,rounding_size=0.05",
                                    lw=0.7, ec=accent, fc=tint, ls=(0, (3, 2)), zorder=1))
        label((bx0 + bx1) / 2, by1 + 0.04, "UP-VaR calibration (parameter-free)", color=accent, size=8, style="italic")
        hi = 0.30
        box(2.72, 3.08, yc, hi, r"$e^{(\cdot)}$", edge=accent, lw=0.8)
        arrow((3.08, yc), (3.20, yc))
        box(3.20, 4.02, yc, hi, r"UP-OCP$(\alpha_{\mathrm{eff}})$", edge=accent, lw=0.8, size=8.5)
        arrow((4.02, yc), (4.14, yc))
        box(4.14, 4.40, yc, hi, r"$\ln$", edge=accent, lw=0.8)
        mark(3.08, yc + hi / 2, 2)
        mark(4.02, yc + hi / 2, 1)
        mark(4.40, yc + hi / 2, 2)

        # 输出 VaR
        arrow((4.40, yc), (4.66, yc))
        ax.text(4.79, yc - 0.004, r"$s_t$", ha="center", va="center", fontsize=9)
        arrow((4.90, yc), (5.02, yc))
        ax.text(5.26, yc, r"$\mathrm{VaR}_t$", ha="center", va="center", fontsize=10)
        label(5.26, top, "VaR quote")

        # 突破反馈：VaR → UP-OCP（框下方折线）
        yb = by0 - 0.17
        ax.plot([5.26, 5.26, 3.61], [yc - 0.12, yb, yb], color=mute, lw=0.6, solid_capstyle="butt", zorder=4)
        arrow((3.61, yb), (3.61, yc - hi / 2), color=mute)
        ax.text(4.44, yb - 0.035, r"breach $\mathbf{1}\{r_t<-\mathrm{VaR}_t\}$ updates the bet",
                ha="center", va="top", fontsize=7.5, color=mute)

        # 两处修改的图例
        yl = 0.12
        mark(0.10, yl, 1)
        ax.text(0.20, yl, r"$\alpha$-scaled correction: $\alpha_{\mathrm{eff}}=\alpha-k_S\sqrt{\alpha(1-\alpha)/T}$",
                ha="left", va="center", fontsize=8, color=ink)
        mark(3.06, yl, 2)
        ax.text(3.16, yl, r"log-domain betting: bet on $e^{S_t}$, quote $s_t=\ln\hat t_t$",
                ha="left", va="center", fontsize=8, color=ink)
        return [savefig(fig, out_dir / "fig1_pipeline.pdf")]


# --------------------------------------------------------------------------- 表 6：开发集 vs 留出集（H1–H5、H7 → H6）
def _test_rows(vt: pd.DataFrame, vol: str = "ewma") -> pd.DataFrame:
    return vt[(vt["vol"] == vol) & (vt["period"] == "test")]


def _passes(sub: pd.DataFrame, method: str, alphas=None) -> tuple[int, int]:
    s = sub[sub["method"] == method]
    if alphas is not None:
        s = s[np.isclose(s["alpha"].to_numpy()[:, None], np.asarray(alphas)[None, :]).any(axis=1)]
    return int(s["pass_both"].sum()), int(len(s))


def _frac(p: tuple[int, int]) -> float:
    return p[0] / p[1] if p[1] else float("nan")


def _paired(sub: pd.DataFrame, a: str, b: str, col: str, alpha=None) -> pd.DataFrame:
    s = sub if alpha is None else sub[np.isclose(sub["alpha"], alpha)]
    x = s[s["method"] == a].set_index(["ticker", "alpha"])[col]
    y = s[s["method"] == b].set_index(["ticker", "alpha"])[col]
    return pd.concat([x, y], axis=1, keys=["a", "b"]).dropna()


def _oracle_gap(sub: pd.DataFrame, fam_methods: list) -> pd.Series:
    """UP-VaR 相对事后最佳学习率的 tick loss 差距（与 P4 表 5 的 Oracle-LR 同口径：优先在通过两项检验的学习率里选）。"""
    gaps = []
    for (tk, a), g in sub[sub["method"].isin(fam_methods)].groupby(["ticker", "alpha"]):
        g = g[g["tick_loss"].notna()]
        cand = g[g["pass_both"].astype(bool)] if g["pass_both"].astype(bool).any() else g
        if cand.empty:
            continue
        up = sub[(sub["method"] == UP) & (sub["ticker"] == tk) & np.isclose(sub["alpha"], a)]["tick_loss"]
        if up.empty:
            continue
        gaps.append(float(up.iloc[0]) / float(cand["tick_loss"].min()) - 1.0)
    return pd.Series(gaps, dtype=float)


def _set_stats(sub: pd.DataFrame, dm: pd.DataFrame | None) -> list[dict]:
    """一个集合上的全部预设比较。每项返回 (hyp, label, 显示文本, 结论是否成立)。"""
    rows = []
    tail = [0.025, 0.01]

    def add(h, label, text, holds):
        rows.append({"hyp": h, "label": label, "text": text, "holds": bool(holds) if holds is not None else None})

    # H1：尾部覆盖不足与 α 缩放修正
    p_none, p_j, p_s = (_passes(sub, m, tail) for m in ("UP-none-lin-std", "UP-J-lin-std", "UP-S-lin-std"))
    add("H1", r"Pass both at $\alpha\in\{2.5,1\}\%$: UP-OCP / UP-J-lin / UP-S-lin",
        f"{p_none[0]}/{p_none[1]} / {p_j[0]}/{p_j[1]} / {p_s[0]}/{p_s[1]}",
        _frac(p_s) > max(_frac(p_none), _frac(p_j)))
    s1 = sub[np.isclose(sub["alpha"], 0.01)]
    dev_rel = {m: float(((s1[s1["method"] == m]["breach_rate"] - 0.01).abs() / 0.01).mean())
               for m in ("UP-none-lin-std", "UP-S-lin-std")}
    add("H1", r"Mean $|\hat p-\alpha|/\alpha$ at $\alpha=1\%$: UP-OCP $\to$ UP-S-lin",
        f"{dev_rel['UP-none-lin-std']:.2f} $\\to$ {dev_rel['UP-S-lin-std']:.2f}",
        dev_rel["UP-S-lin-std"] < dev_rel["UP-none-lin-std"])

    # H2：DtACI 输出无穷大
    inf = s1[s1["method"] == "DtACI-raw"]["inf_share"]
    add("H2", r"DtACI (raw) days with $\mathrm{VaR}=+\infty$ at $\alpha=1\%$: mean [min, max]",
        f"{_pct(inf.mean())} [{_pct(inf.min())}, {_pct(inf.max())}]" if len(inf) else "--",
        len(inf) > 0 and inf.mean() > 0.01)

    # H3：对数域
    tl = _paired(sub, UP, "UP-S-lin-std", "tick_loss", 0.01)
    p95 = _paired(sub, UP, "UP-S-lin-std", "p95_var", 0.01)
    add("H3", r"UP-VaR vs UP-S-lin at $\alpha=1\%$: lower tick loss (assets)",
        f"{int((tl['a'] < tl['b']).sum())}/{len(tl)}", len(tl) > 0 and (tl["a"] < tl["b"]).mean() > 0.5)
    add("H3", r"Mean p95 VaR at $\alpha=1\%$: UP-S-lin $\to$ UP-VaR",
        f"{_pct(p95['b'].mean())} $\\to$ {_pct(p95['a'].mean())}" if len(p95) else "--",
        len(p95) > 0 and p95["a"].mean() < p95["b"].mean())

    # H4：主结论
    rivals = ["DtACI-cap", "DtACI-raw", "KT", "GARCHt", "RM", "HS250"]
    p_up = _passes(sub, UP)
    p_r = {m: _passes(sub, m) for m in rivals}
    add("H4", "Pass both (all $\\alpha$): UP-VaR", f"{p_up[0]}/{p_up[1]}", None)
    add("H4", "Pass both: DtACI-cap / DtACI-raw / KT",
        " / ".join(f"{p_r[m][0]}/{p_r[m][1]}" for m in rivals[:3]), None)
    add("H4", "Pass both: GARCH-t / RiskMetrics / HS-250",
        " / ".join(f"{p_r[m][0]}/{p_r[m][1]}" for m in rivals[3:]), None)
    finite_rivals = [m for m in rivals if m != "DtACI-raw"]
    add("H4", "UP-VaR passes at least as often as every finite-VaR rival",
        "yes" if all(_frac(p_up) >= _frac(p_r[m]) for m in finite_rivals) else "no",
        all(_frac(p_up) >= _frac(p_r[m]) for m in finite_rivals))
    cap = _paired(sub, UP, "DtACI-cap", "tick_loss", 0.01)
    n_sig = "--"
    if dm is not None and len(dm):
        d = dm[(dm["method_a"] == UP) & (dm["method_b"] == "DtACI-cap") & np.isclose(dm["alpha"], 0.01)
               & dm["ticker"].isin(sub["ticker"].unique())]
        n_sig = f"{int(((d['dm_p'] < 0.05) & (d['dm_stat'] < 0)).sum())}/{len(d)}"
    add("H4", r"UP-VaR vs DtACI-cap at $\alpha=1\%$: lower tick loss; DM-significant",
        f"{int((cap['a'] < cap['b']).sum())}/{len(cap)}; {n_sig}",
        len(cap) > 0 and (cap["a"] < cap["b"]).mean() > 0.5)

    # H5：学习率敏感性与免调参的代价
    sf = [m for m in ("SFOGD0.01", "SFOGD0.1", "SFOGD1", "SFOGD10") if (sub["method"] == m).any()]
    p_sf = {m: _passes(sub, m) for m in sf}
    add("H5", "Pass both: SF-OGD " + " / ".join(m.replace("SFOGD", "") for m in sf),
        " / ".join(f"{p_sf[m][0]}/{p_sf[m][1]}" for m in sf),
        min(_frac(p) for p in p_sf.values()) < 0.5 if p_sf else None)
    gap = _oracle_gap(sub, sf)
    add("H5", "UP-VaR tick-loss gap vs oracle-LR SF-OGD: median [min, max]",
        f"{100 * gap.median():+.1f}\\% [{100 * gap.min():+.1f}, {100 * gap.max():+.1f}]" if len(gap) else "--",
        len(gap) > 0 and gap.median() > 0)

    # H7：KT 加两处修改
    p_kt, p_kts = _passes(sub, "KT"), _passes(sub, "KT-S-log")
    add("H7", "Pass both: KT $\\to$ KT-S-log", f"{p_kt[0]}/{p_kt[1]} $\\to$ {p_kts[0]}/{p_kts[1]}",
        _frac(p_kts) > _frac(p_kt))
    return rows


def _make_tab6(vt: pd.DataFrame, dm: pd.DataFrame | None, tables_dir: Path) -> list[Path]:
    sub = _test_rows(vt)
    if not all((sub["set"] == s).any() for s in _SETS):
        print("p5/tab6 skip: results/tests/var_tests.csv 里还没有 heldout（M3 公布之后才生成）")
        return []
    stats = {s: _set_stats(sub[sub["set"] == s], dm) for s in _SETS}
    n_assets = {s: sub[sub["set"] == s]["ticker"].nunique() for s in _SETS}
    recs = []
    for a, b in zip(stats["dev"], stats["heldout"]):
        same = None if a["holds"] is None else (a["holds"] == b["holds"])
        recs.append({"hyp": a["hyp"], "comparison": a["label"], "dev": a["text"], "heldout": b["text"],
                     "dev_holds": a["holds"], "heldout_holds": b["holds"], "consistent": same})
    df = pd.DataFrame(recs)
    out = [_write_csv(df, tables_dir / "tab6_dev_vs_heldout.csv")]

    def mark(r):
        if r["consistent"] is None or pd.isna(r["consistent"]):
            return ""
        if r["consistent"]:
            return r"\checkmark" if r["dev_holds"] else r"\checkmark\,(both fail)"
        return r"$\times$"

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Comparisons H1--H7, fixed in the study protocol before the formal runs, on the development set "
        rf"({n_assets['dev']} assets) and the held-out set ({n_assets['heldout']} assets), "
        r"test period 2020--2026, EWMA volatility. The held-out set was evaluated once, with the code and constants frozen. "
        r"The last column reports whether the conclusion points the same way on both sets (H6).}",
        r"\label{tab:dev-vs-heldout}",
        r"\small",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{cllll}",
        r"\toprule",
        r" & Comparison & Dev & Held-out & Same direction \\",
        r"\midrule",
    ]
    prev = None
    for _, r in df.iterrows():
        if prev is not None and r["hyp"] != prev:
            lines.append(r"\midrule")
        h = r["hyp"] if r["hyp"] != prev else ""
        prev = r["hyp"]
        lines.append(f"{h} & {r['comparison']} & {r['dev']} & {r['heldout']} & {mark(r)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    out.append(_write_text("\n".join(lines), tables_dir / "tab6_dev_vs_heldout.tex"))
    return out


# --------------------------------------------------------------------------- 附录表 A1：留出集逐方法结果
_A1 = ["UP-S-log-std", "UP-S-lin-std", "UP-J-lin-std", "UP-none-lin-std", "UP-none-log-std", "UP-J-log-std",
       "UP-S-log-ret", "KT", "KT-S-log", "DtACI-raw", "DtACI-cap", "SFOGD0.01", "SFOGD0.1", "SFOGD1", "SFOGD10",
       "ACI0.001", "ACI0.01", "ACI0.05", "GARCHt", "RM", "HS250"]


def _make_taba1(vt: pd.DataFrame, tables_dir: Path) -> list[Path]:
    """留出集上每个方法的结果（正文表 3 只含开发集）。"""
    sub = _test_rows(vt)
    sub = sub[sub["set"] == "heldout"]
    if sub.empty:
        return []
    alphas = sorted(sub["alpha"].unique(), reverse=True)
    n_assets = sub["ticker"].nunique()
    recs = []
    for m in [m for m in _A1 if (sub["method"] == m).any()]:
        rec = {"method": m}
        for a in alphas:
            s = sub[(sub["method"] == m) & np.isclose(sub["alpha"], a)]
            k = f"{a:g}"
            rec[f"pass_{k}"] = int(s["pass_both"].sum())
            rec[f"n_{k}"] = int(len(s))
            rec[f"breach_pct_{k}"] = float(s["breach_rate"].mean() * 100)
            rec[f"tick_bps_{k}"] = float(s["tick_loss"].mean() * 1e4)
            rec[f"p95_pct_{k}"] = float(s["p95_var"].mean() * 100)
            rec[f"inf_pct_{k}"] = float(s["inf_share"].mean() * 100)
        recs.append(rec)
    df = pd.DataFrame(recs)
    out = [_write_csv(df, tables_dir / "tabA1_heldout_results.csv")]
    ks = [f"{a:g}" for a in alphas]
    a_lbl = [f"{100 * a:g}\\%" for a in alphas]
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{Held-out set ({n_assets} assets: " + ", ".join(rf"\texttt{{{t}}}" for t in sorted(sub["ticker"].unique()))
        + r"; EWMA volatility, test period 2020--2026), run once after the method freeze. "
        r"Pass = Kupiec and Christoffersen independence both pass at 5\%; tick loss in bps and p95 VaR are means over assets "
        r"(finite-VaR days); Inf = share of days with $\mathrm{VaR}=+\infty$.}",
        r"\label{tab:heldout-results}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\begin{tabular}{l" + "c" * len(ks) + "r" * len(ks) + "rr}",
        r"\toprule",
        rf" & \multicolumn{{{len(ks)}}}{{c}}{{Pass (/{n_assets})}} & \multicolumn{{{len(ks)}}}{{c}}{{Tick loss (bps)}} "
        rf"& \multicolumn{{2}}{{c}}{{$\alpha={a_lbl[-1]}$}} \\",
        rf"\cmidrule(lr){{2-{1 + len(ks)}}}\cmidrule(lr){{{2 + len(ks)}-{1 + 2 * len(ks)}}}"
        rf"\cmidrule(lr){{{2 + 2 * len(ks)}-{3 + 2 * len(ks)}}}",
        "Method & " + " & ".join(a_lbl) + " & " + " & ".join(a_lbl) + r" & p95 VaR (\%) & Inf (\%) \\",
        r"\midrule",
    ]
    last = ks[-1]
    for _, r in df.iterrows():
        name = _NAMES.get(r["method"], r["method"])
        if r["method"] == UP:
            name = rf"\textbf{{{name}}}"
        cells = [f"{int(r[f'pass_{k}'])}" for k in ks] + [f"{r[f'tick_bps_{k}']:.2f}" for k in ks]
        cells += [f"{r[f'p95_pct_{last}']:.2f}" if np.isfinite(r[f"p95_pct_{last}"]) else "--",
                  f"{r[f'inf_pct_{last}']:.1f}"]
        lines.append(f"{name} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    out.append(_write_text("\n".join(lines), tables_dir / "tabA1_heldout_results.tex"))
    return out


# --------------------------------------------------------------------------- 表 6b：EWMA vs GARCH（H8）
_ROBUST = ["UP-S-log-std", "UP-S-lin-std", "UP-none-lin-std", "KT", "KT-S-log", "DtACI-raw", "DtACI-cap",
           "SFOGD0.1", "SFOGD1", "ACI0.01", "GARCHt", "RM", "HS250"]


def _make_tab6b(vt: pd.DataFrame, tables_dir: Path) -> list[Path]:
    t = vt[vt["period"] == "test"]
    if not ((t["vol"] == "garch").any() and (t["vol"] == "ewma").any()):
        print("p5/tab6b skip: 还没有 E6（vol=garch）的结果")
        return []
    sets = [s for s in _SETS if (t["set"] == s).any()]
    t = t[t["set"].isin(sets)]
    recs = []
    for m in _ROBUST:
        rec = {"method": m}
        for vol in ("ewma", "garch"):
            s = t[(t["vol"] == vol) & (t["method"] == m)]
            p = (int(s["pass_both"].sum()), int(len(s)))
            s1 = s[np.isclose(s["alpha"], 0.01)]
            rec[f"pass_{vol}"], rec[f"n_{vol}"] = p
            rec[f"tick_bps_a1_{vol}"] = float(s1["tick_loss"].mean() * 1e4) if len(s1) else np.nan
            rec[f"p95_a1_{vol}"] = float(s1["p95_var"].mean()) if len(s1) else np.nan
            rec[f"inf_a1_{vol}"] = float(s1["inf_share"].mean()) if len(s1) else np.nan
        if rec["n_ewma"] or rec["n_garch"]:
            recs.append(rec)
    df = pd.DataFrame(recs)
    out = [_write_csv(df, tables_dir / "tab6b_vol_robustness.csv")]
    set_txt = " and ".join(_SET_LABEL[s].lower() for s in sets)
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Robustness to the base volatility model (E6, H8): EWMA vs.\ rolling GARCH(1,1)-$t$ "
        rf"$\hat\sigma_t$, {set_txt} assets, test period. Pass = both Kupiec and Christoffersen independence "
        r"tests pass at 5\%; tick loss and p95 VaR are means at $\alpha=1\%$. Classical baselines do not use "
        r"$\hat\sigma_t$ and are repeated for reference.}",
        r"\label{tab:vol-robustness}",
        r"\small",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r" & \multicolumn{2}{c}{Pass both} & \multicolumn{2}{c}{Tick loss (bps), $\alpha$=1\%} "
        r"& \multicolumn{2}{c}{p95 VaR, $\alpha$=1\%} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
        r"Method & EWMA & GARCH & EWMA & GARCH & EWMA & GARCH \\",
        r"\midrule",
    ]
    for _, r in df.iterrows():
        name = _NAMES.get(r["method"], r["method"])
        if r["method"] == UP:
            name = rf"\textbf{{{name}}}"
        cells = [f"{int(r['pass_ewma'])}/{int(r['n_ewma'])}", f"{int(r['pass_garch'])}/{int(r['n_garch'])}",
                 f"{r['tick_bps_a1_ewma']:.2f}", f"{r['tick_bps_a1_garch']:.2f}",
                 _pct(r["p95_a1_ewma"]), _pct(r["p95_a1_garch"])]
        if r["method"] == "DtACI-raw":       # 无穷大 VaR 时 p95 没有意义
            cells[4] = cells[4] if np.isfinite(r["p95_a1_ewma"]) else r"$\infty$"
            cells[5] = cells[5] if np.isfinite(r["p95_a1_garch"]) else r"$\infty$"
        lines.append(f"{name} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    out.append(_write_text("\n".join(lines), tables_dir / "tab6b_vol_robustness.tex"))
    return out


# --------------------------------------------------------------------------- 表 7：仓位控制（E7，可选）
def _make_tab7(results_dir: Path, tables_dir: Path, cfg: dict) -> list[Path]:
    from upvar.strategy import perf

    sdir = results_dir / "strategy"
    files = sorted(sdir.glob("*.csv")) if sdir.exists() else []
    if not files:
        print("p5/tab7 skip: 没有 results/strategy/*.csv（E7 未运行）")
        return []
    lo, hi = pd.Timestamp(cfg["test_start"]), pd.Timestamp(cfg["end"])
    sets_of = {t: s for s in _SETS for t in cfg[s]}
    recs = []
    for f in files:                                    # 每个文件一个标的：results/strategy/{ticker}.csv
        tk = f.stem
        st = read_csv(f, "strategy")
        st = st[(st["date"] >= lo) & (st["date"] <= hi)]
        for (a, m, c), g in st.groupby(["alpha", "method", "cost_bps"], sort=True):
            recs.append({"set": sets_of.get(tk, "syn"), "ticker": tk, "alpha": a, "method": m, "cost_bps": c,
                         **perf(g[["w", "net"]].reset_index(drop=True))})
        # 满仓持有：w ≡ 1，不换仓、无成本（与 α、成本无关，按同样的 α×成本 网格重复一行，方便筛选）
        bh_net = st.drop_duplicates("date")["R"].to_numpy(float)
        bh = perf(pd.DataFrame({"w": np.ones_like(bh_net), "net": bh_net}))
        for a in sorted(st["alpha"].unique()):
            for c in sorted(st["cost_bps"].unique()):
                recs.append({"set": sets_of.get(tk, "syn"), "ticker": tk, "alpha": a, "method": "BH",
                             "cost_bps": c, **bh})
    full = pd.DataFrame(recs).sort_values(["set", "ticker", "alpha", "cost_bps", "method"], kind="mergesort")
    out = [_write_csv(full, tables_dir / "tab7_position_sizing_full.csv")]

    order = ["BH", "RM", "SFOGD1", "DtACI-cap", UP]
    alpha, cost = 0.01, 10.0
    sel = full[np.isclose(full["alpha"], alpha) & np.isclose(full["cost_bps"], cost) & full["method"].isin(order)]
    sets = [s for s in _SETS if (sel["set"] == s).any()]
    agg = (sel.groupby(["set", "method"])[["ann_return", "ann_vol", "sharpe", "max_drawdown", "turnover", "avg_w"]]
           .mean().reset_index())
    out.append(_write_csv(agg, tables_dir / "tab7_position_sizing.csv"))

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{VaR-based position sizing (E7, optional): $w_t=\min(1,\kappa/\mathrm{VaR}_t)$ with "
        r"$\kappa=z_{1-\alpha}\sigma_{\rm target}$ and $\sigma_{\rm target}$ the warm-up median of $\hat\sigma_t$, "
        rf"$\alpha={alpha * 100:g}\%$, {cost:g}\,bps per unit turnover, test period 2020--2026. "
        r"Means over assets; sizing by the RiskMetrics VaR is exactly volatility targeting. "
        r"Infinite VaR means a zero position.}",
        r"\label{tab:position-sizing}",
        r"\small",
        r"\begin{tabular}{llrrrrr}",
        r"\toprule",
        r"Set & Method & Ann.\ return & Ann.\ vol & Sharpe & Max DD & Turnover \\",
        r"\midrule",
    ]
    for i, s in enumerate(sets):
        if i:
            lines.append(r"\midrule")
        for j, m in enumerate(order):
            r = agg[(agg["set"] == s) & (agg["method"] == m)]
            if r.empty:
                continue
            r = r.iloc[0]
            name = _NAMES.get(m, m)
            if m == UP:
                name = rf"\textbf{{{name}}}"
            lab = _SET_LABEL[s] if j == 0 else ""
            lines.append(f"{lab} & {name} & {_pct(r['ann_return'])} & {_pct(r['ann_vol'])} & "
                         f"{r['sharpe']:.2f} & {_pct(r['max_drawdown'])} & {r['turnover']:.1f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    out.append(_write_text("\n".join(lines), tables_dir / "tab7_position_sizing.tex"))
    return out


# --------------------------------------------------------------------------- 入口
def make(results_dir: Path, out_dir: Path, cfg: dict) -> list:
    """生成 P5 负责的全部图表，返回写出的文件路径列表。"""
    results_dir, out_dir = Path(results_dir), Path(out_dir)
    tables_dir = results_dir / "tables"
    files = list(_make_fig1(out_dir))
    vt_path = results_dir / "tests" / "var_tests.csv"
    if vt_path.exists():
        vt = read_csv(vt_path, "var_tests")
        dm_path = results_dir / "tests" / "dm.csv"
        dm = read_csv(dm_path, "dm") if dm_path.exists() else None
        files += _make_tab6(vt, dm, tables_dir)
        files += _make_taba1(vt, tables_dir)
        files += _make_tab6b(vt, tables_dir)
    else:
        print("p5/tab6 skip: 缺少 results/tests/var_tests.csv")
    files += _make_tab7(results_dir, tables_dir, cfg)
    return files
