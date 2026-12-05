"""批量实验（P5）。执行方案第 7 节；实验定义见 config.yaml 的 experiments。

    python scripts/run_experiments.py --exp all --set syn                # M0 检查：合成数据跑通
    python scripts/run_experiments.py --exp all --set syn --tickers SYN-garch,SYN-crisis,SPY   # 冒烟测试
    python scripts/run_experiments.py --exp E1 --set dev -j 4
    python scripts/run_experiments.py --exp E1 --set heldout --unlock-heldout   # 只有 P5，M3 之前

流程：
1. 读 panel（data/panel/{ticker}.csv；合成数据缺文件时调用 synthetic.garch_t_panel 现场生成，不落盘）；
2. VaR：每个 (标的, α, 方法, 波动率) 单独算、单独缓存在 {results}/cache/var/ 下。
   缓存带指纹（panel 内容 + 相关配置 + 相关源码），任何一项变了就重算，所以占位实现的结果不会残留；
3. 汇总成 {results}/var/{ticker}.csv；
4. 按实验要求的区间调用 var_tests.evaluate → {results}/tests/var_tests.csv（按唯一键合并更新）；
   E1 额外做 DM 检验 → dm.csv；E5 做半衰期 → mech/halflife.csv；E7（可选）做仓位控制 → strategy/。
所有写出都经过 upvar.io 的格式检查。留出集在 M3 之前写到 results_heldout/（不进 git）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from upvar import io as uio  # noqa: E402
from upvar import utf8_console  # noqa: E402
from upvar._stub import StubWarning, called, reset_called  # noqa: E402
from upvar.naming import methods_for, parse_method  # noqa: E402

EXPS = ["E1", "E2", "E3", "E3b", "E4", "E5", "E6", "E7"]
SET_NAMES = ["dev", "heldout", "syn"]
CFG_KEYS_FOR_VAR = ("forecast", "correction", "log_domain", "online", "seed")
CODE_FILES = {
    "online": ["upvar/online_var.py", "upvar/corrections.py", "upvar/naming.py",
               "third_party/up_for_ocp/core/methods.py", "third_party/up_for_ocp/core/functional.py"],
    "baseline": ["upvar/baselines.py"],
    "oracle": [],
}

warnings.simplefilter("ignore", StubWarning)   # 占位调用统一在结尾汇总


@dataclass(frozen=True)
class VarTask:
    ticker: str
    set_name: str
    alpha: float
    method: str
    vol: str


# --------------------------------------------------------------------------- 工具
def _log(msg: str) -> None:
    print(msg, flush=True)


def _cache_paths(root: Path, t: VarTask) -> tuple:
    d = root / "cache" / "var" / t.ticker / t.vol / f"a{t.alpha:g}"
    return d / f"{t.method}.csv", d / f"{t.method}.json"


def _fingerprint(panel: pd.DataFrame, t: VarTask, cfg: dict) -> str:
    h = hashlib.sha256()
    h.update(pd.util.hash_pandas_object(panel, index=True).to_numpy().tobytes())
    h.update(json.dumps({k: cfg.get(k) for k in CFG_KEYS_FOR_VAR}, sort_keys=True).encode())
    h.update(f"{t.ticker}|{t.alpha!r}|{t.method}|{t.vol}".encode())
    for f in CODE_FILES[parse_method(t.method).family]:
        h.update((ROOT / f).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def _period_bounds(period: str, cfg: dict):
    if period == "test":
        return pd.Timestamp(cfg["test_start"]), pd.Timestamp(cfg["end"])
    lo, hi = cfg["periods"][period]
    if lo is None or hi is None:
        return None
    return pd.Timestamp(lo), pd.Timestamp(hi)


# --------------------------------------------------------------------------- panel
def get_panel(ticker: str, cfg: dict) -> pd.DataFrame:
    path = uio.panel_path(ticker, cfg)
    if path.exists():
        return uio.load_panel(ticker, cfg)
    if uio.ticker_set(ticker, cfg) != "syn":
        raise FileNotFoundError(f"缺少 {path.relative_to(uio.ROOT) if path.is_relative_to(uio.ROOT) else path}（P3 产出）")
    from upvar.synthetic import garch_t_panel
    k = cfg["synthetic"].index(ticker)
    panel = garch_t_panel(T=cfg["syn"]["T"], seed=cfg["seed"] + k, crisis=(ticker == "SYN-crisis"))
    uio.validate(panel, "panel_syn", test_start=cfg["test_start"])
    return uio.canonicalize(panel, "panel_syn")


# --------------------------------------------------------------------------- VaR（可在子进程里跑）
def compute_var_frame(panel: pd.DataFrame, t: VarTask, cfg: dict) -> pd.DataFrame:
    spec = parse_method(t.method)
    if spec.family == "online":
        from upvar.online_var import online_var
        out = online_var(panel, t.alpha, t.method, cfg, vol=t.vol)
        if not isinstance(out, pd.DataFrame) or not {"var", "var_is_inf"} <= set(out.columns):
            raise TypeError("online_var 必须返回含 var、var_is_inf 两列的 DataFrame")
        var = out["var"]
        if not out.index.equals(panel.index):
            raise ValueError("online_var 的 index 必须与 panel 相同")
        if (np.isinf(var.to_numpy(float)) != out["var_is_inf"].to_numpy(bool)).any():
            raise ValueError("online_var 的 var_is_inf 与 isinf(var) 不一致")
    elif spec.family == "baseline":
        from upvar import baselines as B
        if spec.base == "HS":
            var = B.var_hs(panel, t.alpha, window=spec.window)
        elif spec.base == "RM":
            var = B.var_riskmetrics(panel, t.alpha)
        else:
            var = B.var_garch_t(panel, t.alpha)
        if not isinstance(var, pd.Series) or not var.index.equals(panel.index):
            raise ValueError(f"{t.method}: 基线必须返回与 panel 同 index 的 Series")
    else:  # oracle
        col = uio.var_true_col(t.alpha)
        if col not in panel:
            raise ValueError("ORACLE 只能用在合成数据上")
        var = panel[col]
    v = var.to_numpy(float)
    r = panel["r"].to_numpy(float)
    keep = ~np.isnan(r)
    with np.errstate(invalid="ignore"):
        breach = (r < -v).astype(int)
    return pd.DataFrame({
        "date": panel["date"].to_numpy()[keep], "ticker": t.ticker, "alpha": t.alpha,
        "method": t.method, "vol": t.vol, "var": v[keep], "r": r[keep],
        "breach": breach[keep], "var_is_inf": np.isinf(v)[keep],
    })


def run_var_task(args) -> dict:
    """子进程入口：算一个 VaR 任务并写缓存。异常不外抛，记在返回值里。"""
    t, panel, cfg, root, fp = args
    warnings.simplefilter("ignore", StubWarning)
    reset_called()
    csv, meta = _cache_paths(Path(root), t)
    t0 = time.perf_counter()
    try:
        df = compute_var_frame(panel, t, cfg)
        uio.write_csv(df, csv, "var")
        sec = time.perf_counter() - t0
        meta.write_text(json.dumps({"fingerprint": fp, "seconds": round(sec, 3), "stubs": called()}, indent=1))
        return {"task": t, "ok": True, "seconds": sec, "stubs": called()}
    except Exception:
        return {"task": t, "ok": False, "seconds": time.perf_counter() - t0,
                "stubs": called(), "error": traceback.format_exc()}


def cache_hit(root: Path, t: VarTask, fp: str) -> bool:
    csv, meta = _cache_paths(root, t)
    if not (csv.exists() and meta.exists()):
        return False
    try:
        return json.loads(meta.read_text())["fingerprint"] == fp
    except (ValueError, KeyError):
        return False


# --------------------------------------------------------------------------- 评估
def eval_rows(var_df: pd.DataFrame, tasks: list, periods: list, cfg: dict) -> list:
    from upvar.var_tests import EVAL_KEYS, evaluate
    rows = []
    for t in tasks:
        sub = var_df[(var_df["alpha"] == t.alpha) & (var_df["method"] == t.method) & (var_df["vol"] == t.vol)]
        for period in periods:
            if period != "test" and t.set_name == "syn":
                continue                                    # 危机区间只对真实数据有意义
            b = _period_bounds(period, cfg)
            if b is None:
                continue                                    # 区间还没定（如 stress2526）
            s = sub[(sub["date"] >= b[0]) & (sub["date"] <= b[1])]
            res = evaluate(s["r"].to_numpy(), s["var"].to_numpy(), s["var_is_inf"].to_numpy(), t.alpha)
            if set(res) != set(EVAL_KEYS):
                raise KeyError(f"evaluate 返回的键不对：多 {set(res) - set(EVAL_KEYS)}，少 {set(EVAL_KEYS) - set(res)}")
            rows.append({"ticker": t.ticker, "set": t.set_name, "alpha": t.alpha, "method": t.method,
                         "vol": t.vol, "period": period, **{k: res[k] for k in EVAL_KEYS}})
    return rows


def dm_rows(var_df: pd.DataFrame, ticker: str, alphas: list, methods: list, cfg: dict) -> list:
    from upvar.var_tests import dm_test, tick_loss_series
    lo, hi = _period_bounds("test", cfg)
    v = var_df[(var_df["vol"] == "ewma") & (var_df["date"] >= lo) & (var_df["date"] <= hi)]
    rows = []
    for alpha in alphas:
        for a, b in cfg["dm_pairs"]:
            if a not in methods or b not in methods:
                continue
            loss = {}
            for m in (a, b):
                s = v[(v["alpha"] == alpha) & (v["method"] == m)].set_index("date")
                loss[m] = tick_loss_series(s["r"], s["var"], alpha)
            both = pd.concat([loss[a], loss[b]], axis=1, keys=["a", "b"]).dropna()
            stat, p = dm_test(both["a"], both["b"], hac_lags=cfg["tests"]["dm_hac_lags"])
            rows.append({"ticker": ticker, "alpha": alpha, "method_a": a, "method_b": b,
                         "dm_stat": float(stat), "dm_p": float(p)})
    return rows


def mech_rows(var_df: pd.DataFrame, ticker: str, alphas: list, methods: list, cfg: dict) -> list:
    from upvar.corrections import alpha_eff
    from upvar.mechanism import EMPIRICAL_COLS, betting_fraction, halflife_empirical, halflife_theory
    rows = []
    for alpha in alphas:
        for m in methods:
            s = var_df[(var_df["alpha"] == alpha) & (var_df["method"] == m) & (var_df["vol"] == "ewma")]
            s = s.set_index("date")
            if s.empty:
                continue
            emp = halflife_empirical(s["var"], s["breach"])
            if list(emp.columns) != EMPIRICAL_COLS:
                raise KeyError(f"halflife_empirical 必须返回列 {EMPIRICAL_COLS}")
            # β 的取法（P2 已确认）：用该序列的实测突破率反推事件当时的押注比例
            # β = (x − α)/(α(1−α))，而不是初始值 β₀。β₀ 对应“每天都突破”，任何 α 下都给 ≈1.4 天。
            # 突破率取测试期（与 E5 的 periods=[test] 一致），预热期的突破不计入。
            a_eff = alpha_eff(alpha, parse_method(m).correction, int(s["var"].notna().sum()), cfg)
            lo, hi = _period_bounds("test", cfg)
            s_test = s[(s.index >= lo) & (s.index <= hi)]
            breach_rate = float(s_test["breach"].astype(float).mean()) if len(s_test) else 0.0
            beta = betting_fraction(a_eff, breach_rate) if 0.0 < breach_rate < 1.0 else 0.0
            theory = halflife_theory(a_eff, beta)
            for _, e in emp.iterrows():
                rows.append({"ticker": ticker, "alpha": alpha, "method": m, "event_date": e["event_date"],
                             "jump": float(e["jump"]), "halflife_theory": float(theory),
                             "halflife_empirical": float(e["halflife_empirical"])})
    return rows


def strategy_frames(panel, var_df, ticker, alphas, methods, cfg) -> list:
    from upvar.strategy import backtest
    out = []
    for alpha in alphas:
        for m in methods:
            s = var_df[(var_df["alpha"] == alpha) & (var_df["method"] == m) & (var_df["vol"] == "ewma")]
            var = panel[["date"]].merge(s[["date", "var"]], on="date", how="left")["var"]
            for c in cfg["strategy"]["cost_bps"]:
                bt = backtest(panel, var, alpha, cfg, cost_bps=c)
                bt.insert(1, "ticker", ticker)
                bt.insert(2, "alpha", alpha)
                bt.insert(3, "method", m)
                bt.insert(4, "vol", "ewma")
                bt.insert(5, "cost_bps", float(c))
                out.append(bt)
    return out


# --------------------------------------------------------------------------- 主流程
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="UP-VaR 批量实验（P5）")
    ap.add_argument("--exp", default="all", help="E1,E2,E3,E3b,E4,E5,E6,E7 或 all，可逗号分隔多个")
    ap.add_argument("--set", default="syn", help="dev,heldout,syn 或 all，可逗号分隔多个")
    ap.add_argument("--tickers", help="额外指定标的（逗号分隔），例如冒烟测试加上 SPY；所属集合按 config 判断")
    ap.add_argument("--alphas", help="只跑这些 α（逗号分隔）")
    ap.add_argument("--methods", help="只跑这些方法（逗号分隔）")
    ap.add_argument("-j", "--jobs", type=int, default=1, help="并行进程数")
    ap.add_argument("--force", action="store_true", help="忽略缓存全部重算")
    ap.add_argument("--config", help="配置文件路径（默认仓库根目录的 config.yaml）")
    ap.add_argument("--results-dir", help="把结果写到别处（留出集写到 <dir>_heldout），用于复现性检查")
    ap.add_argument("--unlock-heldout", action="store_true", help="允许运行留出集（M3 之前只有 P5 使用）")
    ap.add_argument("--dry-run", action="store_true", help="只列出任务，不计算")
    return ap.parse_args(argv)


def _split(s):
    return [x.strip() for x in s.split(",") if x.strip()] if s else []


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = uio.load_config(args.config)
    if args.results_dir:
        cfg["paths"]["results"] = str(Path(args.results_dir).resolve())
        cfg["paths"]["heldout_results"] = str(Path(args.results_dir).resolve()) + "_heldout"

    exps = EXPS if args.exp == "all" else _split(args.exp)
    bad = [e for e in exps if e not in EXPS]
    if bad:
        raise SystemExit(f"未知实验 {bad}，可选 {EXPS}")
    sets = SET_NAMES if args.set == "all" else _split(args.set)
    if any(s not in SET_NAMES for s in sets):
        raise SystemExit(f"--set 只能取 {SET_NAMES} 或 all")
    key = {"dev": "dev", "heldout": "heldout", "syn": "synthetic"}
    tickers = [t for s in sets for t in cfg[key[s]]]
    tickers += [t for t in _split(args.tickers) if t not in tickers]
    alphas = [float(a) for a in _split(args.alphas)] or list(cfg["alphas"])
    only_methods = set(_split(args.methods))

    heldout_ok = args.unlock_heldout or cfg.get("heldout_released", False)
    skipped = {}
    if not heldout_ok:
        for t in [t for t in tickers if uio.ticker_set(t, cfg) == "heldout"]:
            skipped[t] = "留出集：需要 --unlock-heldout（M3 之前只由 P5 运行）"
        tickers = [t for t in tickers if t not in skipped]

    # ---- 每个实验需要哪些 VaR 任务
    exp_tasks: dict = {}
    for e in exps:
        spec = cfg["experiments"][e]
        methods = [m for m in methods_for(spec["groups"], cfg) if not only_methods or m in only_methods]
        exp_tasks[e] = [VarTask(tk, uio.ticker_set(tk, cfg), a, m, v)
                        for tk in tickers for v in spec["vols"] for a in alphas for m in methods
                        if not (m == "ORACLE" and uio.ticker_set(tk, cfg) != "syn")]
    all_tasks = list(dict.fromkeys(t for e in exps for t in exp_tasks[e]))

    _log(f"实验 {exps} | 集合 {sets} | 标的 {tickers} | α {alphas} | VaR 任务 {len(all_tasks)} 个")
    for t, why in skipped.items():
        _log(f"  跳过 {t}：{why}")
    if args.dry_run:
        for t in all_tasks:
            _log(f"  {t.ticker:10s} {t.vol:5s} a={t.alpha:<6g} {t.method}")
        return 0

    # ---- panel
    panels = {}
    for tk in tickers:
        try:
            panels[tk] = get_panel(tk, cfg)
        except FileNotFoundError as e:
            skipped[tk] = str(e)
            _log(f"  跳过 {tk}：{e}")
    all_tasks = [t for t in all_tasks if t.ticker in panels]

    # ---- VaR（带缓存）
    todo, n_cached = [], 0
    for t in all_tasks:
        root = uio.results_root(t.set_name, cfg)
        fp = _fingerprint(panels[t.ticker], t, cfg)
        if not args.force and cache_hit(root, t, fp):
            n_cached += 1
        else:
            todo.append((t, panels[t.ticker], cfg, str(root), fp))
    _log(f"VaR：缓存命中 {n_cached}，需要计算 {len(todo)}")
    results = []
    if args.jobs > 1 and len(todo) > 1:
        with ProcessPoolExecutor(max_workers=args.jobs) as ex:
            for i, res in enumerate(ex.map(run_var_task, todo), 1):
                results.append(res)
                _report(i, len(todo), res)
    else:
        for i, item in enumerate(todo, 1):
            res = run_var_task(item)
            results.append(res)
            _report(i, len(todo), res)
    failed = [r for r in results if not r["ok"]]
    stubs = {s for r in results for s in r["stubs"]}

    # ---- 汇总 var/{ticker}.csv（只收指纹与当前一致的缓存）
    var_by_ticker, nan_warn = {}, []
    for tk in panels:
        root = uio.results_root(uio.ticker_set(tk, cfg), cfg)
        frames = []
        for csv in sorted((root / "cache" / "var" / tk).rglob("*.csv")):
            vol, a, m = csv.parts[-3], float(csv.parts[-2][1:]), csv.stem
            t = VarTask(tk, uio.ticker_set(tk, cfg), a, m, vol)
            if cache_hit(root, t, _fingerprint(panels[tk], t, cfg)):
                frames.append(uio.read_csv(csv, "var"))
        if not frames:
            continue
        df = pd.concat(frames, ignore_index=True).sort_values(
            ["ticker", "alpha", "method", "vol", "date"], kind="mergesort").reset_index(drop=True)
        uio.write_csv(df, root / "var" / f"{tk}.csv", "var")
        var_by_ticker[tk] = df
        in_test = df["date"] >= pd.Timestamp(cfg["test_start"])
        for (a, m, v), n in df[in_test & df["var"].isna()].groupby(["alpha", "method", "vol"]).size().items():
            nan_warn.append(f"{tk} a={a:g} {m} {v}: 测试期内 {n} 天 VaR 为 NaN")

    # ---- 各实验的评估
    reset_called()
    eval_errors = []
    for e in exps:
        spec = cfg["experiments"][e]
        tasks = [t for t in exp_tasks[e] if t.ticker in var_by_ticker]
        if e == "E7" and not cfg["strategy"]["enabled"]:
            _log("E7：config 中 strategy.enabled=false，跳过")
            continue
        try:
            for tk in dict.fromkeys(t.ticker for t in tasks):
                vdf = var_by_ticker[tk]
                root = uio.results_root(uio.ticker_set(tk, cfg), cfg)
                tk_tasks = [t for t in tasks if t.ticker == tk]
                rows = eval_rows(vdf, tk_tasks, spec["periods"], cfg)
                if rows:
                    uio.upsert_csv(pd.DataFrame(rows), root / "tests" / "var_tests.csv", "var_tests")
                methods = list(dict.fromkeys(t.method for t in tk_tasks))
                if spec.get("dm"):
                    rows = dm_rows(vdf, tk, alphas, methods, cfg)
                    if rows:
                        uio.upsert_csv(pd.DataFrame(rows), root / "tests" / "dm.csv", "dm")
                if spec.get("mech_methods"):
                    rows = mech_rows(vdf, tk, alphas, [m for m in spec["mech_methods"] if m in methods], cfg)
                    if rows:
                        uio.upsert_csv(pd.DataFrame(rows), root / "mech" / "halflife.csv", "mech_halflife")
                if spec.get("strategy_methods"):
                    frames = strategy_frames(panels[tk], vdf, tk, alphas,
                                             [m for m in spec["strategy_methods"] if m in methods], cfg)
                    if frames:
                        uio.upsert_csv(pd.concat(frames, ignore_index=True),
                                       root / "strategy" / f"{tk}.csv", "strategy")
            _log(f"{e}：完成")
        except Exception:
            eval_errors.append((e, traceback.format_exc()))
            _log(f"{e}：出错\n{traceback.format_exc()}")
    stubs |= set(called())

    # ---- 日志与总结
    log = {
        "argv": sys.argv[1:] if argv is None else list(argv), "exps": exps, "tickers": list(panels),
        "skipped": skipped, "n_cached": n_cached,
        "computed": [{"task": vars(r["task"]), "seconds": round(r["seconds"], 3), "ok": r["ok"]} for r in results],
        "failed": [{"task": vars(r["task"]), "error": r["error"]} for r in failed],
        "eval_errors": [{"exp": e, "error": tb} for e, tb in eval_errors],
        "nan_var_in_test": nan_warn, "stubs_used": sorted(stubs),
    }
    for root in {uio.results_root(uio.ticker_set(tk, cfg), cfg) for tk in panels}:
        (root / "logs").mkdir(parents=True, exist_ok=True)
        (root / "logs" / f"run_{'-'.join(exps)}_{'-'.join(sets)}.json").write_text(
            json.dumps(log, indent=1, ensure_ascii=False, default=str), encoding="utf-8")

    _log("\n==== 总结 ====")
    slow = sorted((r for r in results if r["ok"]), key=lambda r: -r["seconds"])[:3]
    if slow:
        _log("最慢的任务：" + "；".join(f"{r['task'].ticker} {r['task'].method} a={r['task'].alpha:g} "
                                      f"{r['seconds']:.1f}s" for r in slow))
    for w in nan_warn:
        _log(f"注意：{w}")
    if stubs:
        _log(f"本次用到 {len(stubs)} 个占位实现，结果不能用于论文（python -m upvar.stubs 查看）")
    for r in failed:
        t = r["task"]
        _log(f"\n失败：{t.ticker} {t.method} a={t.alpha:g} {t.vol}\n{r['error']}")
    n_bad = len(failed) + len(eval_errors)
    _log(f"VaR 任务失败 {len(failed)} 个，评估出错 {len(eval_errors)} 个" if n_bad else "全部完成，输出均通过格式检查。")
    return 1 if n_bad else 0


def _report(i: int, n: int, res: dict) -> None:
    t = res["task"]
    status = "ok" if res["ok"] else "失败"
    _log(f"  [{i}/{n}] {t.ticker:10s} {t.vol:5s} a={t.alpha:<6g} {t.method:16s} {res['seconds']:6.2f}s {status}")


if __name__ == "__main__":
    utf8_console()
    sys.exit(main())
