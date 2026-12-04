"""E0：复现原论文 AAPL、AMZN、GOOGL 的覆盖率（P1）。

目标（原论文附录表 3–5）：UP 0.932 / 0.931 / 0.932，DtACI 0.958 / 0.962 / 0.952，误差 ±0.005。
做法：在 third_party/up_for_ocp/tests/ 下运行 `python base_test.py configs/AAPL.yaml`
（需要 darts，或者把 core/model_scores.py 开头的 darts 导入挪进函数里）。
TODO(P1)：实现，并把结果写成 CSV 供图 2 使用。
"""
import sys

if __name__ == "__main__":
    sys.exit("reproduce_e0.py 尚未实现（P1）")
