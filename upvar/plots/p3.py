"""P3 的图表。表 1（数据概况，分开发集和留出集）。

约定见 upvar/plots/style.py：只读 results_dir 下的 CSV，不联网、不重算，用 style.savefig 保存。
"""
from __future__ import annotations

from pathlib import Path

from upvar._stub import stub


@stub("P3")
def make(results_dir: Path, out_dir: Path, cfg: dict) -> list:
    """生成 P3 负责的全部图表，返回写出的文件路径列表。TODO(P3)。"""
    return []
