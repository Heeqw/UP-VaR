"""S1 模拟：修正方式 × 押注域 × α × T × 分布 × 30 个种子（P2）。

输出 results/sim/correction.csv（格式 sim_correction，用 upvar.io.write_csv 写出）。

    python scripts/simulate_correction.py                  # 完整矩阵
    python scripts/simulate_correction.py --seeds 3        # 快速自查
    python scripts/simulate_correction.py --k-sensitivity  # S 修正再跑 k_S ∈ {2, 3.44, 5}

**方法。** 直接用原仓库 third_party/up_for_ocp 的 UniversalPortfolio，只把它的
``self.alpha`` 换成修正后的 α_eff 并据此重算 ``self.beta``——这与 P1 的 ``UPWithAlpha``
语义相同，但此处不依赖 P1 的模块，所以能在 P1 合并前独立跑出表 2。等 P1 合并后，
``tests/test_p2_theory.py`` 里有一条交叉校验（两者输出逐位相同）。

**押注域。** ``lin``：分数 S_t 直接喂给 UP，门槛输出 s_t。``log``：喂 exp(min(S_t, 50))，
门槛取 ln(UP 的输出)。这里只做模拟、不做 VaR 换算，所以不涉及“输出 ≤ 0”的边界。
两个域下 ``true_quantile`` 都是 S 的 (1−α) 经验分位数：对数域的门槛单位就是 ln，
而 ln(exp(S) 的分位数) 恰好等于 S 的分位数，因此与 ``median_radius`` 可直接比较。

**覆盖事件。** 两个域统一用 ``S_t <= s_t`` 判定（对数域是同一次比较的换元，
因为 exp 单调），log 域门槛为 NaN（UP 输出 ≤ 0）时记为未覆盖。

**分布。** 每个种子生成 T 个分数：

* ``normal_abs``：|N(0,1)|。
* ``t4_abs``：|t(4)| 标准化到单位方差，重尾。
* ``vol_shift``：正态绝对值，后 40% 的日子波动率放大到 3 倍（分布突变）。
* ``syn_std``：``SYN-garch`` 上的标准化分数 −r_t/σ̂_t。这是确定性的单一序列，
  只跑 seed=0（生成一次后复用，不随种子变化）。

**指标。** 对每种组合记录

* ``miscoverage``：评估期内 S_t > s_t 的比例。评估期跳过前 WARMUP=100 条分数；
  之前照常更新但不计数（任务卡要求不用原仓库的 run_conformal_inference，它前 100 步完全不更新）。
* ``median_radius``：s_t 在评估期的中位数。
* ``true_quantile``：S 的 (1−α) 经验分位数，供对照。

``correction='none'`` 的行与 k 无关，只跑一次、k 记 NaN；J 的 k 记 cfg 的 k_J；
S 的 k 记 cfg 的 k_S，敏感性分析时改记 2 / 3.44 / 5。

**α_eff ≤ 0 的组合不写行。** 例如 J 修正、α=1%、T=2500 时 α_eff = −0.005：UP 在该
参数下没有定义（初始押注比例 β = 0.5(1/α − 1/(1−α)) 在 α ≤ 0 时无意义）。这类组合在
``sim_correction`` 格式里没有合法取值（``miscoverage`` 不允许 NaN），因此直接跳过，
由 ``--report-skipped`` 打印明细；论文与表 2 里以“—”标注，正是 C1① 的失效证据。
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

THIRD_PARTY = ROOT / "third_party" / "up_for_ocp"
if str(THIRD_PARTY) not in sys.path:
    sys.path.insert(0, str(THIRD_PARTY))

from core.methods import UniversalPortfolio  # noqa: E402  原仓库（MIT）
from upvar import utf8_console  # noqa: E402
from upvar.corrections import alpha_eff  # noqa: E402
from upvar.io import load_config, write_csv  # noqa: E402

DISTS = ("normal_abs", "t4_abs", "vol_shift", "syn_std")
TS = (1000, 2500, 5000)
ALPHAS = (0.01, 0.025, 0.05)
CORRECTIONS = ("none", "J", "S")
DOMAINS = ("lin", "log")
WARMUP = 100
"""评估期从第 WARMUP 条分数开始计数；之前照常更新，只是不计入 miscoverage。"""

BURN_IN = 300
"""syn_std 多生成的天数，用来抵消 EWMA/GARCH 预热期的 NaN，保证最终长度精确为 T。"""


class _UPWithAlpha(UniversalPortfolio):
    """原版 UP，但直接接收修正后的 α（等价于 P1 的 UPWithAlpha）。"""

    def __init__(self, a_eff, initial_wealth=1.0, mixture="dirichlet"):
        super().__init__(alpha=float(a_eff), initial_wealth=initial_wealth, mixture=mixture)
        self.alpha = float(a_eff)                     # 覆盖父类的 “alpha -= 0.015”
        self.beta = 0.5 * (1.0 / self.alpha - 1.0 / (1.0 - self.alpha))


class _LogDomain:
    """在 exp(S) 上运行 UP，对外输出 ln(s)。"""

    def __init__(self, inner, clip):
        self.inner = inner
        self.clip = float(clip)

    def update(self, S_new):
        self.inner.update(float(np.exp(min(float(S_new), self.clip))))

    def predict(self):
        s = self.inner.s
        return float(np.log(s)) if s > 0 else float("nan")


def make_scores(dist: str, T: int, seed: int, syn_cache: dict, cfg: dict) -> np.ndarray:
    """生成恰好 T 个分数。syn_std 是确定性序列，只跑一次（seed 不影响）。"""
    if dist == "syn_std":
        if T not in syn_cache:
            from upvar.synthetic import garch_t_panel

            # 多生成 BURN_IN 天，再丢掉 σ̂ 还没有值的前段，保证长度精确为 T
            panel = garch_t_panel(T=T + BURN_IN, seed=int(cfg["seed"]))
            s = (-panel["r"] / panel["sig_ewma"]).to_numpy(float)
            syn_cache[T] = s[np.isfinite(s)][-T:]
        return syn_cache[T]

    rng = np.random.default_rng(seed)
    if dist == "normal_abs":
        return np.abs(rng.standard_normal(T))
    if dist == "t4_abs":
        return np.abs(rng.standard_t(df=4, size=T) * np.sqrt(2.0 / 4.0))
    if dist == "vol_shift":
        base = np.abs(rng.standard_normal(T))
        cut = int(0.6 * T)
        return np.concatenate([base[:cut], base[cut:] * 3.0])
    raise ValueError(f"未知分布 {dist!r}")


def _run(S: np.ndarray, alpha: float, correction: str, domain: str, cfg: dict) -> tuple | None:
    """返回 (miscoverage, median_radius)；修正后 α 非正时返回 None（该组合下 UP 无定义）。"""
    T = len(S)
    a_eff = alpha_eff(alpha, correction, T, cfg)
    if not (0.0 < a_eff < 1.0):
        return None

    pred = _UPWithAlpha(a_eff)
    if domain == "log":
        pred = _LogDomain(pred, clip=float(cfg["log_domain"]["score_clip"]))

    thr = np.empty(T)
    for i in range(T):
        thr[i] = pred.predict()
        pred.update(S[i])

    ev = slice(min(WARMUP, T), T)
    s_ev, thr_ev = S[ev], thr[ev]
    if s_ev.size == 0:
        return None
    covered = s_ev <= thr_ev                          # NaN 门槛 → False → 未覆盖
    mis = 1.0 - float(np.count_nonzero(covered)) / s_ev.size
    fin = thr_ev[np.isfinite(thr_ev)]
    med = float(np.median(fin)) if fin.size else float("nan")
    return mis, med


def build_rows(cfg, seeds: int, ks: list, skipped: list | None = None) -> list:
    rows = []
    syn_cache: dict = {}
    k_none, k_j = float("nan"), float(cfg["correction"]["k_J"])
    k_s_default = float(cfg["correction"]["k_S"])
    for dist, T, alpha, correction, domain in itertools.product(DISTS, TS, ALPHAS, CORRECTIONS, DOMAINS):
        if correction == "none":
            k_list = [k_none]
        elif correction == "J":
            k_list = [k_j]
        else:
            k_list = [float(k) for k in ks] if ks else [k_s_default]
        for k in k_list:
            cfg_local = cfg
            if correction == "S" and np.isfinite(k):
                cfg_local = {**cfg, "correction": {**cfg["correction"], "k_S": k}}
            n_seeds = 1 if dist == "syn_std" else seeds
            n_ok = 0
            for seed in range(n_seeds):
                S = make_scores(dist, T, seed, syn_cache, cfg_local)
                out = _run(S, alpha, correction, domain, cfg_local)
                if out is None:
                    continue
                mis, med = out
                n_ok += 1
                rows.append({
                    "dist": dist, "T": int(len(S)), "alpha": float(alpha),
                    "correction": correction, "domain": domain, "k": float(k),
                    "seed": int(seed), "miscoverage": mis, "median_radius": med,
                    "true_quantile": float(np.quantile(S, 1.0 - alpha)),
                })
            if n_ok == 0 and skipped is not None:
                a_eff = alpha_eff(alpha, correction, T, cfg_local)
                skipped.append({"dist": dist, "T": T, "alpha": alpha,
                                "correction": correction, "domain": domain, "alpha_eff": a_eff})
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="S1：修正方式 × 押注域 × α × T × 分布（P2）")
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--k-sensitivity", action="store_true", help="S 修正再跑 k_S ∈ {2, 3.44, 5}")
    ap.add_argument("--report-skipped", action="store_true", help="打印 α_eff ≤ 0 因而跳过的组合")
    ap.add_argument("--config")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    ks = [2.0, float(cfg["correction"]["k_S"]), 5.0] if args.k_sensitivity else []
    skipped: list = []
    rows = build_rows(cfg, args.seeds, ks, skipped)
    df = pd.DataFrame(rows)
    out = Path(args.out) if args.out else ROOT / "results" / "sim" / "correction.csv"
    write_csv(df, out, "sim_correction")

    print(f"写出 {len(df)} 行 → {out}")
    if skipped:
        uniq = pd.DataFrame(skipped).drop_duplicates(["T", "alpha", "correction", "alpha_eff"])
        print(f"跳过 {len(skipped)} 个组合（α_eff ≤ 0，UP 无定义）：")
        if args.report_skipped:
            print(uniq.to_string(index=False))
        else:
            print(uniq[["T", "alpha", "correction", "alpha_eff"]].to_string(index=False))

    tab = (df.groupby(["T", "alpha", "correction", "domain"])["miscoverage"]
           .mean().unstack(["correction", "domain"]))
    print(f"\n平均漏掉比例（前 {WARMUP} 天不计）：")
    print(tab.round(4).to_string())
    return 0


if __name__ == "__main__":
    utf8_console()
    sys.exit(main())
