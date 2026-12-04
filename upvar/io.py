"""结果格式检查与读写（P5）。对应执行方案 4.5 节。

全组规则：**写出任何结果文件前，都必须先过 ``validate()``**。直接用 ``write_csv``
就会自动检查，并且以固定格式写出（日期 YYYY-MM-DD、``\\n`` 换行、浮点数原样往返），
保证“完整跑两次哈希一致”。

用法::

    from upvar.io import validate, write_csv, read_csv, load_config, load_panel
    validate(df, "var")                       # 不合格时抛 SchemaError，列出全部问题
    write_csv(df, "results/var/SPY.csv", "var")
    panel = load_panel("SPY", cfg)            # 读 data/panel/SPY.csv 并检查

已登记的格式：panel、panel_syn、var、var_tests、dm、sim_correction、mech_halflife、strategy（暂定）。
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Union

import numpy as np
import pandas as pd
import yaml

from upvar.naming import is_valid_method

__all__ = [
    "ROOT", "SchemaError", "Col", "Schema", "SCHEMAS", "validate", "canonicalize",
    "write_csv", "read_csv", "upsert_csv", "load_config", "load_panel", "panel_path",
    "results_root", "ticker_set", "var_true_col", "hash_tree",
]

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ALPHAS = (0.05, 0.025, 0.01)
SETS = ("dev", "heldout", "syn")
VOLS = ("ewma", "garch")


class SchemaError(ValueError):
    """数据不符合 4.5 节的格式。"""


# --------------------------------------------------------------------------- schema 定义
@dataclass(frozen=True)
class Col:
    name: str
    kind: str                         # date / float / int / bool / str
    nullable: bool = False            # 允许 NaN
    allow_inf: bool = False           # 允许 ±inf（只有 VaR 类的列）
    lo: Optional[float] = None        # 闭区间下界
    hi: Optional[float] = None        # 闭区间上界
    positive: bool = False            # 严格大于 0
    choices: Optional[tuple] = None


Check = Callable[[pd.DataFrame, dict], list]


@dataclass(frozen=True)
class Schema:
    name: str
    columns: tuple                    # 必须列，顺序固定
    key: tuple = ()                   # 唯一键
    time_col: Optional[str] = None    # 在 key 去掉 time_col 后的每组内严格升序
    checks: tuple = ()                # 额外的一致性检查

    @property
    def names(self) -> list:
        return [c.name for c in self.columns]


def var_true_col(alpha: float) -> str:
    """合成数据中真实 VaR 列名：var_true_col(0.025) == 'var_true_0.025'。"""
    return f"var_true_{alpha:g}"


def _f(name, **kw):
    return Col(name, "float", **kw)


_PROB = dict(nullable=True, lo=0.0, hi=1.0)
_ALPHA = _f("alpha", lo=1e-6, hi=0.5)


# ---- 一致性检查（返回问题列表） ------------------------------------------------------------
def _chk_panel(df: pd.DataFrame, ctx: dict) -> list:
    errs = []
    r = df["r"].to_numpy(float)
    if np.isnan(r[1:]).any():
        errs.append(f"r 只允许第一行为 NaN，另有 {int(np.isnan(r[1:]).sum())} 行 NaN")
    p = df["price"].to_numpy(float)
    if len(p) > 1:
        r_from_p = np.log(p[1:] / p[:-1])
        bad = ~np.isclose(r[1:], r_from_p, rtol=1e-6, atol=1e-9) & ~np.isnan(r[1:])
        if bad.any():
            errs.append(f"r 与 ln(P_t/P_(t-1)) 不一致的行数 {int(bad.sum())}，首个在第 {int(np.argmax(bad)) + 1} 行")
    R = df["R"].to_numpy(float)
    bad = ~np.isclose(R, np.expm1(r), rtol=1e-6, atol=1e-9) & ~np.isnan(r)
    if bad.any():
        errs.append(f"R 与 exp(r)-1 不一致的行数 {int(bad.sum())}（是不是把对数收益和简单收益弄反了？）")
    mz = df["mu_zero"].to_numpy(float)
    if (np.abs(mz[~np.isnan(mz)]) > 0).any():
        errs.append("mu_zero 必须全为 0")
    ts = ctx.get("test_start")
    if ts is not None:
        in_test = pd.to_datetime(df["date"]) >= pd.Timestamp(ts)
        for c in ("r", "R", "mu_zero", "mu_ar1", "sig_ewma", "sig_garch", "nu_garch"):
            n = int(df.loc[in_test, c].isna().sum())
            if n:
                errs.append(f"测试期（{ts} 起）内 {c} 有 {n} 个 NaN")
    return errs


def _chk_var(df: pd.DataFrame, ctx: dict) -> list:
    errs = []
    v = df["var"].to_numpy(float)
    r = df["r"].to_numpy(float)
    with np.errstate(invalid="ignore"):
        expect = (r < -v).astype(int)
    got = df["breach"].astype(int).to_numpy()
    if (expect != got).any():
        errs.append(f"breach 与 r < -var 不一致的行数 {int((expect != got).sum())}")
    if (np.isinf(v) != df["var_is_inf"].astype(bool).to_numpy()).any():
        errs.append("var_is_inf 必须等于 isinf(var)")
    bad = [m for m in pd.unique(df["method"]) if not is_valid_method(m)]
    if bad:
        errs.append(f"方法名不符合 4.3 节：{bad}")
    ts = ctx.get("test_start")
    if ts is not None:
        in_test = pd.to_datetime(df["date"]) >= pd.Timestamp(ts)
        nan_methods = sorted(pd.unique(df.loc[in_test & np.isnan(v), "method"]))
        if nan_methods:
            errs.append(f"测试期内出现 NaN 的 VaR：{nan_methods}")
    return errs


def _chk_tests(df: pd.DataFrame, ctx: dict) -> list:
    errs = []
    if (df["n_breach"] > df["n"]).any():
        errs.append("n_breach 不能大于 n")
    pos = df["n"] > 0
    br = df["n_breach"][pos] / df["n"][pos]
    if not np.allclose(df["breach_rate"][pos].to_numpy(float), br.to_numpy(float), equal_nan=True):
        errs.append("breach_rate 必须等于 n_breach / n")
    bad = [m for m in pd.unique(df["method"]) if not is_valid_method(m)]
    if bad:
        errs.append(f"方法名不符合 4.3 节：{bad}")
    return errs


def _chk_dm(df: pd.DataFrame, ctx: dict) -> list:
    bad = [m for m in pd.unique(pd.concat([df["method_a"], df["method_b"]])) if not is_valid_method(m)]
    return [f"方法名不符合 4.3 节：{bad}"] if bad else []


_PANEL_COLS = (
    Col("date", "date"),
    _f("price", positive=True),
    _f("r", nullable=True),
    _f("R", nullable=True),
    _f("mu_zero", nullable=True),
    _f("mu_ar1", nullable=True),
    _f("sig_ewma", nullable=True, positive=True),
    _f("sig_garch", nullable=True, positive=True),
    _f("nu_garch", nullable=True, lo=2.0),
)

SCHEMAS: dict = {
    "panel": Schema("panel", _PANEL_COLS, key=("date",), time_col="date", checks=(_chk_panel,)),
    "panel_syn": Schema(
        "panel_syn",
        _PANEL_COLS + (_f("sig_true", positive=True),)
        + tuple(_f(var_true_col(a), positive=True) for a in DEFAULT_ALPHAS),
        key=("date",), time_col="date", checks=(_chk_panel,)),
    "var": Schema("var", (
        Col("date", "date"), Col("ticker", "str"), _ALPHA, Col("method", "str"),
        Col("vol", "str", choices=VOLS), _f("var", nullable=True, allow_inf=True), _f("r"),
        Col("breach", "int", choices=(0, 1)), Col("var_is_inf", "bool"),
    ), key=("ticker", "alpha", "method", "vol", "date"), time_col="date", checks=(_chk_var,)),
    "var_tests": Schema("var_tests", (
        Col("ticker", "str"), Col("set", "str", choices=SETS), _ALPHA, Col("method", "str"),
        Col("vol", "str", choices=VOLS), Col("period", "str"),
        Col("n", "int", lo=0), Col("n_breach", "int", lo=0), _f("breach_rate", **_PROB),
        _f("kupiec_p", **_PROB), _f("christ_ind_p", **_PROB), _f("christ_cc_p", **_PROB),
        Col("pass_both", "bool"),
        _f("avg_var", nullable=True), _f("med_var", nullable=True), _f("p95_var", nullable=True),
        _f("inf_share", lo=0.0, hi=1.0), _f("tick_loss", nullable=True), Col("max_consec", "int", lo=0),
        Col("tl_green", "int", lo=0), Col("tl_yellow", "int", lo=0), Col("tl_red", "int", lo=0),
    ), key=("ticker", "set", "alpha", "method", "vol", "period"), checks=(_chk_tests,)),
    "dm": Schema("dm", (
        Col("ticker", "str"), _ALPHA, Col("method_a", "str"), Col("method_b", "str"),
        _f("dm_stat", nullable=True), _f("dm_p", **_PROB),
    ), key=("ticker", "alpha", "method_a", "method_b"), checks=(_chk_dm,)),
    "sim_correction": Schema("sim_correction", (
        Col("dist", "str"), Col("T", "int", lo=1), _ALPHA,
        Col("correction", "str", choices=("none", "J", "S")), Col("domain", "str", choices=("lin", "log")),
        _f("k", nullable=True), Col("seed", "int", lo=0), _f("miscoverage", lo=0.0, hi=1.0),
        _f("median_radius", nullable=True, allow_inf=True), _f("true_quantile", nullable=True),
    ), key=("dist", "T", "alpha", "correction", "domain", "k", "seed")),
    "mech_halflife": Schema("mech_halflife", (
        Col("ticker", "str"), _ALPHA, Col("method", "str"), Col("event_date", "date"),
        _f("jump"), _f("halflife_theory", nullable=True, allow_inf=True),
        _f("halflife_empirical", nullable=True, allow_inf=True),
    ), key=("ticker", "alpha", "method", "event_date")),
    # E7 仓位控制（可选）。执行方案没有规定列，这里是 P5 的暂定格式。
    "strategy": Schema("strategy", (
        Col("date", "date"), Col("ticker", "str"), _ALPHA, Col("method", "str"),
        Col("vol", "str", choices=VOLS), _f("cost_bps", lo=0.0), _f("w", nullable=True),
        _f("R"), _f("cost", nullable=True), _f("net", nullable=True),
    ), key=("ticker", "alpha", "method", "vol", "cost_bps", "date"), time_col="date"),
}


# --------------------------------------------------------------------------- validate
def _get_schema(schema: Union[str, Schema]) -> Schema:
    if isinstance(schema, Schema):
        return schema
    if schema not in SCHEMAS:
        raise KeyError(f"未知格式 {schema!r}，可选：{sorted(SCHEMAS)}")
    return SCHEMAS[schema]


def _check_col(s: pd.Series, c: Col) -> list:
    errs = []
    if c.kind == "date":
        d = pd.to_datetime(s, errors="coerce", format="mixed") if not pd.api.types.is_datetime64_any_dtype(s) else s
        if d.isna().any():
            errs.append(f"{c.name}: {int(d.isna().sum())} 个值不是合法日期")
        return errs
    if c.kind == "str":
        if not (pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)):
            return [f"{c.name}: 应为字符串，实际 dtype={s.dtype}"]
        if not c.nullable and (s.isna().any() or (s.astype(str) == "").any()):
            errs.append(f"{c.name}: 有空值")
        if c.choices is not None:
            bad = sorted(set(s.dropna()) - set(c.choices))
            if bad:
                errs.append(f"{c.name}: 取值 {bad} 不在 {list(c.choices)} 中")
        return errs
    if c.kind == "bool":
        if pd.api.types.is_bool_dtype(s):
            return errs
        if pd.api.types.is_numeric_dtype(s) and s.isin([0, 1]).all():
            return errs
        return [f"{c.name}: 应为布尔值（True/False 或 0/1），实际 dtype={s.dtype}"]
    # 数值列
    if pd.api.types.is_bool_dtype(s) and c.kind == "int":
        v = s.astype(int).to_numpy(float)
    elif not pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
        return [f"{c.name}: 应为数值，实际 dtype={s.dtype}"]
    else:
        v = s.to_numpy(float)
    nan, inf = np.isnan(v), np.isinf(v)
    if nan.any() and not c.nullable:
        errs.append(f"{c.name}: 不允许 NaN，却有 {int(nan.sum())} 个")
    if inf.any() and not c.allow_inf:
        errs.append(f"{c.name}: 不允许无穷大，却有 {int(inf.sum())} 个")
    fin = v[np.isfinite(v)]
    if c.kind == "int" and (fin != np.round(fin)).any():
        errs.append(f"{c.name}: 应为整数")
    if c.lo is not None and (fin < c.lo).any():
        errs.append(f"{c.name}: 有 {int((fin < c.lo).sum())} 个值小于 {c.lo}")
    if c.hi is not None and (fin > c.hi).any():
        errs.append(f"{c.name}: 有 {int((fin > c.hi).sum())} 个值大于 {c.hi}")
    if c.positive and (fin <= 0).any():
        errs.append(f"{c.name}: 有 {int((fin <= 0).sum())} 个值不为正")
    if c.choices is not None:
        bad = sorted(set(fin.tolist()) - set(c.choices))
        if bad:
            errs.append(f"{c.name}: 取值 {bad[:5]} 不在 {list(c.choices)} 中")
    return errs


def validate(df: pd.DataFrame, schema: Union[str, Schema], *, test_start=None) -> pd.DataFrame:
    """检查 df 是否符合指定格式；不符合时抛 SchemaError（列出全部问题），符合时原样返回 df。

    检查内容：列名与顺序完全一致；每列类型、NaN/inf、取值范围；唯一键不重复；
    时间列在组内严格升序；以及各格式自己的一致性检查（如 breach 与 r < -var 一致）。
    test_start：给出时额外检查测试期内不能有 NaN（panel 的预测列、var 的 VaR）。
    """
    sc = _get_schema(schema)
    if not isinstance(df, pd.DataFrame):
        raise SchemaError(f"[{sc.name}] 需要 DataFrame，收到 {type(df).__name__}")
    cols = list(df.columns)
    if cols != sc.names:
        missing = [c for c in sc.names if c not in cols]
        extra = [c for c in cols if c not in sc.names]
        msg = f"[{sc.name}] 列不一致。\n  期望: {sc.names}\n  实际: {cols}"
        if missing:
            msg += f"\n  缺少: {missing}"
        if extra:
            msg += f"\n  多出: {extra}"
        if not missing and not extra:
            msg += "\n  （列都在，但顺序不对）"
        raise SchemaError(msg)
    errs: list = []
    for c in sc.columns:
        errs += _check_col(df[c.name], c)
    if not errs and sc.key:
        dup = df.duplicated(list(sc.key))
        if dup.any():
            errs.append(f"唯一键 {list(sc.key)} 有 {int(dup.sum())} 行重复")
    if not errs and sc.time_col:
        groups = [k for k in sc.key if k != sc.time_col]
        t = pd.to_datetime(df[sc.time_col], format="mixed")
        ok = (t.groupby([df[g] for g in groups], sort=False).apply(lambda x: x.is_monotonic_increasing).all()
              if groups else t.is_monotonic_increasing)
        if not ok:
            errs.append(f"{sc.time_col} 在组内没有按升序排列")
    if not errs:
        ctx = {"test_start": test_start}
        for chk in sc.checks:
            errs += chk(df, ctx)
    if errs:
        raise SchemaError(f"[{sc.name}] {len(errs)} 处问题：\n  - " + "\n  - ".join(errs))
    return df


def canonicalize(df: pd.DataFrame, schema: Union[str, Schema]) -> pd.DataFrame:
    """把各列转成标准 dtype（date→datetime64, int→int64, bool→bool, float→float64）。"""
    sc = _get_schema(schema)
    out = df.copy()
    for c in sc.columns:
        s = out[c.name]
        if c.kind == "date":
            out[c.name] = pd.to_datetime(s, format="mixed")
        elif c.kind == "int":
            out[c.name] = s.astype("int64")
        elif c.kind == "bool":
            out[c.name] = s.astype(bool)
        elif c.kind == "float":
            out[c.name] = s.astype("float64")
        else:
            out[c.name] = s.astype(str)
    return out


# --------------------------------------------------------------------------- 读写
def write_csv(df: pd.DataFrame, path, schema: Union[str, Schema], *, test_start=None) -> Path:
    """先 validate 再写出；格式固定，保证可复现的哈希。写入是原子的（先写临时文件再替换）。"""
    sc = _get_schema(schema)
    validate(df, sc, test_start=test_start)
    out = canonicalize(df, sc)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    out.to_csv(tmp, index=False, lineterminator="\n", date_format="%Y-%m-%d")
    os.replace(tmp, path)
    return path


def read_csv(path, schema: Union[str, Schema], *, test_start=None) -> pd.DataFrame:
    """读入并检查。空字符串读成 NaN，'inf' 读成无穷大，其他字符串（如 'none'）原样保留。"""
    sc = _get_schema(schema)
    df = pd.read_csv(path, keep_default_na=False, na_values=[""], float_precision="round_trip")
    for c in sc.columns:
        if c.kind == "date" and c.name in df:
            df[c.name] = pd.to_datetime(df[c.name], format="%Y-%m-%d")
    validate(df, sc, test_start=test_start)
    return canonicalize(df, sc)


def upsert_csv(new: pd.DataFrame, path, schema: Union[str, Schema]) -> Path:
    """把 new 合并进已有文件：唯一键相同的行用新值覆盖，其余保留；按唯一键排序后写出。"""
    sc = _get_schema(schema)
    validate(new, sc)
    new = canonicalize(new, sc)
    path = Path(path)
    if path.exists():
        old = read_csv(path, sc)
        merged = pd.concat([old, new], ignore_index=True)
        merged = merged.drop_duplicates(list(sc.key), keep="last")
    else:
        merged = new
    merged = merged.sort_values(list(sc.key), kind="mergesort").reset_index(drop=True)
    return write_csv(merged, path, sc)


# --------------------------------------------------------------------------- 配置与路径
def load_config(path=None) -> dict:
    """读 config.yaml（默认是仓库根目录下的那份）。"""
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _abs(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def ticker_set(ticker: str, cfg: dict) -> str:
    """标的属于哪个集合：'dev' / 'heldout' / 'syn'。"""
    for s, key in (("dev", "dev"), ("heldout", "heldout"), ("syn", "synthetic")):
        if ticker in cfg[key]:
            return s
    raise KeyError(f"{ticker} 不在 config.yaml 的 dev / heldout / synthetic 中")


def results_root(set_name: str, cfg: dict) -> Path:
    """结果目录。留出集在 M3（heldout_released: true）之前写到单独目录，不进 git。"""
    if set_name == "heldout" and not cfg.get("heldout_released", False):
        return _abs(cfg["paths"]["heldout_results"])
    return _abs(cfg["paths"]["results"])


def panel_path(ticker: str, cfg: dict) -> Path:
    return _abs(cfg["paths"]["panel"]) / f"{ticker}.csv"


def load_panel(ticker: str, cfg: dict) -> pd.DataFrame:
    """读 data/panel/{ticker}.csv 并检查（合成数据用 panel_syn 格式）。index 是 0..n-1，date 是普通列。"""
    path = panel_path(ticker, cfg)
    if not path.exists():
        raise FileNotFoundError(f"找不到 {path}（真实数据由 P3 产出，合成数据由 P2 产出）")
    schema = "panel_syn" if ticker_set(ticker, cfg) == "syn" else "panel"
    return read_csv(path, schema, test_start=cfg["test_start"])


def hash_tree(root, exclude=("logs", "cache")) -> dict:
    """root 下所有文件的 sha256（相对路径 → 哈希），用于“完整跑两次哈希一致”的检查。"""
    root = Path(root)
    out = {}
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if p.is_file() and rel.parts[0] not in exclude and p.name != ".gitkeep":
            out[rel.as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out
