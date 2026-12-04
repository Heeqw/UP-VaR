"""P1 的图表。图 2（E0 复现）、图 3（VaR 路径）、表 4（UP 消融，含 E3b）。

约定见 upvar/plots/style.py：只读 results_dir 下的 CSV，不联网、不重算，用 style.savefig 保存。
"""
from __future__ import annotations

from pathlib import Path

from upvar._stub import stub


@stub("P1")
def make(results_dir: Path, out_dir: Path, cfg: dict) -> list:
    """生成 P1 负责的全部图表，返回写出的文件路径列表。TODO(P1)。"""
    return []
