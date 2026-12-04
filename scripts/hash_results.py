"""复现性检查（P5）：列出结果目录下所有文件的 sha256，或比较两个目录。

    python scripts/hash_results.py results                    # 打印哈希清单
    python scripts/hash_results.py runA runB                  # 比较两次完整运行，不一致时退出码为 1

logs/ 与 cache/ 不参与比较（里面有耗时等每次都会变的内容）。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from upvar import utf8_console  # noqa: E402
from upvar.io import hash_tree  # noqa: E402


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) == 1:
        for k, h in hash_tree(argv[0]).items():
            print(h, k)
        return 0
    if len(argv) != 2:
        print(__doc__)
        return 2
    a, b = hash_tree(argv[0]), hash_tree(argv[1])
    diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
    for k in diff:
        print(f"不一致：{k}  ({'缺失' if k not in a else a[k][:12]} vs {'缺失' if k not in b else b[k][:12]})")
    print(f"共 {len(set(a) | set(b))} 个文件，{len(diff)} 个不一致")
    return 1 if diff else 0


if __name__ == "__main__":
    utf8_console()
    sys.exit(main())
