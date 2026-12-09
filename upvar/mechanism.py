"""半衰期机制分析（P2，E5）。执行方案 2.3、6 节。

输出 results/mech/halflife.csv，列：
``ticker, alpha, method, event_date, jump, halflife_theory, halflife_empirical``。
其中 ticker/alpha/method 由 run_experiments 填，本模块只负责后四列。

## 理论：阈值每天按 (1−αβ) 衰减

原仓库 ``UniversalPortfolio`` 的资金与押注比例（记 α = 实际使用的 α_eff，c_t = 累计覆盖次数）：

* 覆盖：``W ← W(1−αβ)``；
* 突破：``W ← W(1+(1−α)β)``；
* ``s = βW``，且 ``β = −1/(1−α) + x·(1/α + 1/(1−α))``，其中 ``x = (t−c+0.5)/(t+1)``。

把 β 的表达式化简，得到一个**精确恒等式**：

    β = (x − α) / (α(1−α))          ⇔          αβ = (x − α)/(1−α)

这里 ``x`` 是 UP 自己维护的累计突破率（带 +0.5 的 Laplace 修正）。于是

* 覆盖日的衰减因子是 ``1 − αβ_t``，覆盖日 s 的相对变化 ≈ ``−αβ_t``；
* 半衰期 ``ln2/(αβ_t) = ln2·(1−α)/(x_t − α)``。

两条可以直接写进论文的推论：

1. **半衰期由“超额突破率” x_t − α 决定，不由目标 α 本身决定。** 校准得越好（x_t 越接近 α），
   β 越小、衰减越慢：x_t → α 时半衰期 → ∞。这正是原版 UP 在尾部“突破后成倍跳高、
   之后回落极慢”的原因——α=1% 时 x−α 只有千分之几，半衰期可达一年。
2. **β₀ = 0.5(1/α_eff − 1/(1−α_eff)) 不是合适的理论值。** 它对应 x = 1/2（每天都突破）
   的状态，任何 α 下都给出 ≈ 2ln2 ≈ 1.4 天，与实测无关。E5 必须用**事件当时的**押注比例，
   即 ``betting_fraction(alpha_eff, x)``，x 取该 (ticker, α, 方法) 的实测突破率。

### ln2/(αβ) 是阈值衰减的一个分量，不是全部

``s = βW``，所以 ``d log s = d log W + d log β``。上面只算了第一项。第二项不可忽略：
覆盖日 c 增 1、t 增 1，于是 ``x_{t+1}/x_t = (t+1)/(t+2)``，而 ``β`` 与 ``x`` 是线性的，故

    d log β ≈ −x / ((t+2)(x − α))

把两项合起来，覆盖日的完整对数衰减率是

    λ = αβ + x / ((t+2)(x − α)) = (x−α)/(1−α) + x/((t+2)(x−α))

**实测（E5，真实数据）与理论的关系**（SPY、UP-S-lin-std）：

| α | ln2/(αβ) | 阈值 s 的实测 | VaR = s·σ̂ 的实测 |
|---|---|---|---|
| 5% | 49.7 | 30.6 | 20.5 |
| 2.5% | 75.5 | 47.3 | 23.4 |
| 1% | 169.7 | 79.1 | 28.3 |

即：只算 αβ 会比实测慢 1.6–2.1 倍（β 漂移项所致），再叠加 σ̂ 自身的均值回归后会慢
2.4–5.9 倍。这两项都不是错误，而是 ``halflife_theory`` 的**有意简化**——签名冻结为
``(alpha_eff, beta)``，拿不到 t，也拿不到 σ̂。论文里必须写成“数量级一致”，
并说明差距由 (i) β 的漂移项、(ii) VaR = s·σ̂ 中波动率的均值回归这两项解释。
自查清单的口径也正是“数量级一致”（比值在 0.12–0.62 之间，同一数量级内）。

**结论只应这样用：** 半衰期由超额突破率 x−α 决定（得出“尾部回落以月/年计”这个定性结论），
精确值不要拿去和实测逐点对比。

在 log 域，s_t = ln(UP 的输出)，而 VaR = s_t·σ̂_t。UP 的输出仍在 exp 空间按 (1−αβ) 衰减，
所以**相对**衰减速率与 lin 域相同，半衰期公式 ln2/(αβ) 依然成立——它描述的是速率，不是幅度。
真正改变的是**跳变幅度**：lin 域每次突破把阈值乘以 1+(1−α)β，这个倍数作用在阈值当前的水平上，
水平越高绝对跳变越大（2500 天标准正态、α_eff=0.0032 时中位绝对跳变 7.3、最大 17.2、
峰值/中位数 4.5 倍）；log 域则是给 log 阈值加一个**固定增量** ln(1+(1−α)β)，
中位跳变 1.56 个对数单位（约合 VaR 放大 e^1.56 ≈ 4.8 倍），峰值/中位数降到 1.7 倍。
log 域控制的是“VaR 被放大多少倍”这个比率，而那正是风控报告里被读的量。

**两域轨迹本来就不相同，这是设计使然，不是 bug。** UP 看到的是 exp(S_t) 而不是 S_t，
它的阈值收敛到 exp(S) 的 (1−α) 分位数；有限样本下经验分位数不随单调变换等变，
所以 log 域会把阈值放在分数尺度上略有不同的位置（模拟中 96 个格子的覆盖率差
0.02–0.62 个百分点，方向一致，log 域略高）。**恒等成立的是域内关系**：
exp(S) ≤ t̂ ⇔ S ≤ ln(t̂)，log 域覆盖的事件与它报告的完全一致，覆盖率由单调性继承自原问题。
执行方案里 P1 的自查项要的正是这个域内等价，而不是两域突破序列相同。

## 实测：事件后前 K 个覆盖日的 log 斜率

对每次突破事件（第 t 日 S_t > s_t），记峰值 p = VaR_{t+1}，然后取其后连续覆盖的
前 ``FIT_WINDOW`` 天，用 ``log VaR`` 对天数做最小二乘，斜率 λ̂ 即局部衰减速率，
``halflife_empirical = ln2/λ̂``。这样定义与理论值可直接比较（理论同样是局部速率），
也不会因为“永远回不到一半”而得到一堆 inf。样本结束前不足 2 个覆盖日的事件记为 NaN。

``jump`` 列记相对跳变 ``p/VaR_t − 1``（即事件当天的超出幅度，lin 域里是成倍的）。

注意实测是在 **VaR** 上做的（run_experiments 传进来的是 var），而 VaR = s·σ̂_t 含 σ̂ 的
逐日变化；σ̂ 本身有波动，所以实测速率是“阈值衰减 + 波动率变化”的合成结果，
与理论只在数量级上一致，这也是自查清单的口径。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["EMPIRICAL_COLS", "halflife_theory", "halflife_empirical", "betting_fraction"]

EMPIRICAL_COLS = ["event_date", "jump", "halflife_empirical"]

FIT_WINDOW = 5
"""事件后取多少个连续覆盖日拟合局部衰减速率。取 5 是为了贴近“局部速率”而避开长窗口的弯曲。"""


def betting_fraction(alpha_eff, breach_rate) -> float:
    """UP 在累计突破率 = breach_rate 时的押注比例：β = (x − α)/(α(1−α))。

    这是原仓库 ``UniversalPortfolio.update`` 里 β = −1/(1−α) + x(1/α + 1/(1−α)) 的化简形式，
    可与 ``third_party/up_for_ocp/core/methods.py`` 逐位核对（见 tests/test_p2_theory.py）。

    breach_rate 取该 (ticker, α, 方法) 在测试期内的实测突破率；x = 0.5（即每天都突破）时
    退化为初始值 0.5(1/α − 1/(1−α))。
    """
    a = float(alpha_eff)
    x = float(breach_rate)
    if not (0.0 < a < 1.0):
        raise ValueError(f"alpha_eff 必须在 (0, 1) 内，收到 {a}")
    if not (0.0 <= x <= 1.0):
        raise ValueError(f"breach_rate 必须在 [0, 1] 内，收到 {x}")
    return (x - a) / (a * (1.0 - a))


def halflife_theory(alpha_eff, beta) -> float:
    """理论半衰期 ln2 / (alpha_eff · beta)。

    **beta 取的是事件当时 UP 的押注比例 β_t**，不是初始值 β₀：
    β_t = (x_t − α_eff)/(α_eff(1−α_eff))，x_t 是该序列的累计突破率，
    用 ``betting_fraction(alpha_eff, breach_rate)`` 计算。
    理由见模块 docstring：β₀ 对应“每天都突破”的状态，任何 α 下都给 ≈1.4 天，与实测无关。

    返回值单位是天。α_eff ≤ 0 或 β ≤ 0（即突破率不高于目标，阈值不会衰减）时返回 inf。
    """
    a = float(alpha_eff)
    b = float(beta)
    if not (0.0 < a < 1.0):
        if a <= 0.0:
            return float("inf")
        raise ValueError(f"alpha_eff 必须在 (0, 1) 内，收到 {a}")
    if b <= 0.0:
        return float("inf")
    return float(np.log(2.0) / (a * b))


def _local_decay_halflife(v: np.ndarray, t: int, breach: np.ndarray) -> tuple:
    """事件 t 的 (jump, halflife)。峰值取 v[t+1]，其后连续覆盖日拟合 log 斜率。"""
    peak = v[t + 1]
    prev = v[t]
    if not (np.isfinite(peak) and peak > 0 and np.isfinite(prev) and prev > 0):
        return np.nan, np.nan
    jump = peak / prev - 1.0

    xs, ys = [], []
    for k in range(1, FIT_WINDOW + 1):
        j = t + 1 + k
        if j >= len(v):
            break
        if breach[j]:
            break
        if not (np.isfinite(v[j]) and v[j] > 0):
            break
        xs.append(k)
        ys.append(np.log(v[j]))
    if len(xs) < 2:
        return jump, np.nan

    slope = float(np.polyfit(np.asarray(xs, float), np.asarray(ys, float), 1)[0])
    if not np.isfinite(slope) or slope >= 0.0:
        return jump, float("inf")
    return jump, float(np.log(2.0) / -slope)


def halflife_empirical(var_series, breach_series) -> pd.DataFrame:
    """每次突破后，VaR 的局部衰减半衰期。

    输入：同一 (ticker, alpha, method) 的 var 与 breach，index 为日期（DatetimeIndex）。
    输出：每次突破一行，列为 EMPIRICAL_COLS = [event_date, jump, halflife_empirical]；
    样本结束前不足 2 个覆盖日的记为 NaN，衰减速率非负（没在回落）的记为 inf。
    """
    v = pd.Series(var_series).astype(float)
    b = pd.Series(breach_series).astype(float).to_numpy() != 0.0
    if len(v) != len(b):
        raise ValueError(f"var 与 breach 长度不一致：{len(v)} vs {len(b)}")
    vv = v.to_numpy(float)
    idx = v.index if isinstance(v.index, pd.DatetimeIndex) else pd.RangeIndex(len(v))

    rows = []
    events = np.flatnonzero(b)
    events = events[events + 1 < len(vv)]
    for t in events:
        jump, hl = _local_decay_halflife(vv, int(t), b)
        if np.isnan(jump):
            continue
        rows.append({"event_date": idx[t], "jump": float(jump), "halflife_empirical": float(hl)})

    if not rows:
        return pd.DataFrame({
            "event_date": pd.Series(dtype="datetime64[ns]"),
            "jump": pd.Series(dtype=float),
            "halflife_empirical": pd.Series(dtype=float),
        })[EMPIRICAL_COLS]
    return pd.DataFrame(rows)[EMPIRICAL_COLS]
