"""方法命名约定（4.3 节）的唯一解析入口（P5）。

UP 类：``UP-{修正}-{域}-{分数}``，修正 ∈ {none, J, S}，域 ∈ {lin, log}，分数 ∈ {std, ret}。
其他：``KT``、``KT-S-log``、``SFOGD{lr}``、``ACI{lr}``、``DtACI-raw``、``DtACI-cap``、
``HS{窗口}``、``RM``、``GARCHt``、``ORACLE``。

P1 的 ``make_predictor`` 可以直接用 ``parse_method`` 拆名字，保证全组解析一致。
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

__all__ = ["MethodSpec", "parse_method", "is_valid_method", "methods_for", "lr_name"]


@dataclass(frozen=True)
class MethodSpec:
    name: str
    family: str                       # 'online'（P1）/ 'baseline'（P4）/ 'oracle'（P2，只在合成数据上）
    base: str                         # UP / KT / SFOGD / ACI / DtACI / HS / RM / GARCHt / ORACLE
    correction: str = "none"          # none / J / S
    domain: str = "lin"               # lin / log
    score: str = "std"                # std / ret
    lr: Optional[float] = None        # SFOGD、ACI 的学习率
    variant: Optional[str] = None     # DtACI: raw / cap
    window: Optional[int] = None      # HS 的窗口


_UP = re.compile(r"^UP-(none|J|S)-(lin|log)-(std|ret)$")
_LR = re.compile(r"^(SFOGD|ACI)(\d+(?:\.\d+)?)$")
_HS = re.compile(r"^HS(\d+)$")


def parse_method(name: str) -> MethodSpec:
    """把方法名拆成结构化描述；名字不合法时抛 ValueError。"""
    if m := _UP.match(name):
        return MethodSpec(name, "online", "UP", m[1], m[2], m[3])
    if name == "KT":
        return MethodSpec(name, "online", "KT")
    if name == "KT-S-log":
        return MethodSpec(name, "online", "KT", "S", "log")
    if m := _LR.match(name):
        return MethodSpec(name, "online", m[1], lr=float(m[2]))
    if name in ("DtACI-raw", "DtACI-cap"):
        return MethodSpec(name, "online", "DtACI", variant=name.split("-")[1])
    if m := _HS.match(name):
        return MethodSpec(name, "baseline", "HS", window=int(m[1]))
    if name in ("RM", "GARCHt"):
        return MethodSpec(name, "baseline", name)
    if name == "ORACLE":
        return MethodSpec(name, "oracle", "ORACLE")
    raise ValueError(f"方法名 {name!r} 不符合 4.3 节的命名约定")


def is_valid_method(name: str) -> bool:
    try:
        parse_method(name)
        return True
    except ValueError:
        return False


def lr_name(prefix: str, lr: float) -> str:
    """SFOGD/ACI 的学习率 → 方法名：lr_name('SFOGD', 1.0) == 'SFOGD1'。"""
    return f"{prefix}{lr:g}"


def methods_for(groups, cfg) -> list[str]:
    """把 config.yaml 里的方法组展开成去重后的方法名列表（保持顺序）。"""
    out: list[str] = []
    for g in groups:
        if g not in cfg["methods"]:
            raise KeyError(f"config.yaml 的 methods 里没有组 {g!r}")
        for name in cfg["methods"][g]:
            parse_method(name)
            if name not in out:
                out.append(name)
    return out
