"""P4 的图表。表 3（主结果）、表 5（免调参的代价）、图 4（滚动突破率）、图 5（DtACI 无穷 VaR 比例）、图 8（学习率敏感性）。

约定见 upvar/plots/style.py：只读 results_dir 下的 CSV，不联网、不重算，用 style.savefig 保存。
"""
from __future__ import annotations

from pathlib import Path

from upvar._stub import stub


@stub("P4")
def make(results_dir: Path, out_dir: Path, cfg: dict) -> list:
    """生成 P4 负责的全部图表，返回写出的文件路径列表。TODO(P4)。"""
    return []
