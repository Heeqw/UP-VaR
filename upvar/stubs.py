"""列出仍是占位实现的接口：``python -m upvar.stubs [--strict]``（P5）。

--strict：还有占位时退出码为 1。M2（首次端到端）之前应当清零。
"""
from __future__ import annotations

import argparse
import importlib
import sys
from collections import defaultdict

from upvar import utf8_console
from upvar._stub import registered

MODULES = [
    "upvar.corrections", "upvar.synthetic", "upvar.leakage", "upvar.mechanism",   # P2
    "upvar.data", "upvar.forecasters",                                            # P3
    "upvar.online_var",                                                           # P1
    "upvar.baselines", "upvar.var_tests",                                         # P4
    "upvar.strategy",                                                             # P5
    "upvar.plots.p1", "upvar.plots.p2", "upvar.plots.p3", "upvar.plots.p4", "upvar.plots.p5",
]


def collect() -> dict[str, list[str]]:
    for m in MODULES:
        importlib.import_module(m)
    by_owner: dict[str, list[str]] = defaultdict(list)
    for key, owner in sorted(registered().items()):
        by_owner[owner].append(key)
    return dict(sorted(by_owner.items()))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--strict", action="store_true")
    args = ap.parse_args(argv)
    by_owner = collect()
    total = sum(len(v) for v in by_owner.values())
    if not total:
        print("没有占位实现了。")
        return 0
    print(f"仍是占位实现的接口：{total} 个")
    for owner, keys in by_owner.items():
        print(f"\n[{owner}] {len(keys)} 个")
        for k in keys:
            print(f"  - {k}")
    return 1 if args.strict else 0


if __name__ == "__main__":
    utf8_console()
    sys.exit(main())
