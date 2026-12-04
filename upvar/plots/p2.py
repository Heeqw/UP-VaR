"""P2 的图表。表 2（模拟）、图 6（半衰期：理论 vs 实测）、图 7（覆盖偏差随 α 的变化）。

约定见 upvar/plots/style.py：只读 results_dir 下的 CSV，不联网、不重算，用 style.savefig 保存。
"""
from __future__ import annotations

from pathlib import Path

from upvar._stub import stub


@stub("P2")
def make(results_dir: Path, out_dir: Path, cfg: dict) -> list:
    """生成 P2 负责的全部图表，返回写出的文件路径列表。TODO(P2)。"""
    return []
