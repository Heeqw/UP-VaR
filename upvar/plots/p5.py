"""P5 的图表。图 1（流程图）、表 6（开发集 vs 留出集）、可选表 7（仓位控制）。

约定见 upvar/plots/style.py：只读 results_dir 下的 CSV，不联网、不重算，用 style.savefig 保存。
"""
from __future__ import annotations

from pathlib import Path

from upvar._stub import stub


@stub("P5")
def make(results_dir: Path, out_dir: Path, cfg: dict) -> list:
    """生成 P5 负责的全部图表，返回写出的文件路径列表。TODO(P5)。"""
    return []
