"""全组统一的画图约定（P5）。

每个人的 ``upvar/plots/pN.py`` 提供一个函数::

    def make(results_dir: Path, out_dir: Path, cfg: dict) -> list[Path]:
        '''只读 results_dir 下的 CSV（用 upvar.io.read_csv），把图写到 out_dir，返回写出的文件列表。'''

规则（4.8 节）：只从 results/ 下的 CSV 画图；不联网、不重算（make_figures.py 会禁用网络）。
保存一律用 ``savefig``，它去掉了文件里的时间戳，保证“完整跑两次哈希一致”。
文件名用图表编号开头，如 ``fig3_var_paths.pdf``、``tab4_ablation.tex``。
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RC = {
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "svg.hashsalt": "upvar",
}

# 论文单栏/双栏宽度（英寸），NeurIPS 模板正文宽约 5.5in
WIDTH_FULL = 5.5
WIDTH_HALF = 2.7


def apply_style() -> None:
    plt.rcParams.update(RC)


def savefig(fig, path) -> Path:
    """以可复现的方式保存（不写创建时间等元数据），并关闭 fig。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {"pdf": {"CreationDate": None, "ModDate": None, "Producer": None, "Creator": None},
            "png": {"Software": None},
            "svg": {"Date": None, "Creator": None}}.get(path.suffix.lstrip("."), None)
    fig.savefig(path, metadata=meta)
    plt.close(fig)
    return path
