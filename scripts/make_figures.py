"""只靠 results/ 下的 CSV 生成全部图表（P5）。

    python scripts/make_figures.py                 # 全部
    python scripts/make_figures.py --only p1,p4    # 只跑某几个人的

各人的画图模块是 upvar/plots/pN.py，接口 make(results_dir, out_dir, cfg) -> list[Path]（见 upvar/plots/style.py）。
运行期间禁用网络；图写到 results/figures/，表写到 results/tables/（由各模块按文件名区分）。
"""
from __future__ import annotations

import argparse
import importlib
import socket
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from upvar import io as uio  # noqa: E402
from upvar import utf8_console  # noqa: E402
from upvar.plots.style import apply_style  # noqa: E402

OWNERS = ["p1", "p2", "p3", "p4", "p5"]


class _NoNetwork(socket.socket):
    def __init__(self, *a, **kw):
        raise RuntimeError("make_figures.py 不允许联网：画图只能读 results/ 下的 CSV")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", help="只运行这些模块，如 p1,p4")
    ap.add_argument("--results-dir", help="结果目录（默认 config 的 paths.results）")
    ap.add_argument("--config")
    args = ap.parse_args(argv)

    cfg = uio.load_config(args.config)
    results = Path(args.results_dir) if args.results_dir else uio.results_root("dev", cfg)
    out = results / "figures"
    out.mkdir(parents=True, exist_ok=True)
    socket.socket = _NoNetwork
    apply_style()

    owners = [o.strip() for o in args.only.split(",")] if args.only else OWNERS
    n_err = 0
    for o in owners:
        try:
            mod = importlib.import_module(f"upvar.plots.{o}")
            files = mod.make(results, out, cfg) or []
            print(f"{o}: {len(files)} 个文件" + "".join(f"\n  {f}" for f in files))
        except Exception:
            n_err += 1
            print(f"{o}: 出错\n{traceback.format_exc()}")
    return 1 if n_err else 0


if __name__ == "__main__":
    utf8_console()
    sys.exit(main())
