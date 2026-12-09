# UP-VaR

在 Basel 99% 水平上，让不用调参的在线共形 VaR 真正可用。完整计划见 [docs/UP-VaR_项目执行方案.md](docs/UP-VaR_项目执行方案.md)，与本文件冲突时以执行方案为准。

## 快速开始

```bash
conda create -n upvar python=3.11 -y && conda activate upvar
pip install -r requirements.txt

pytest                                                   # 全部测试（含端到端冒烟测试）
python scripts/run_experiments.py --exp all --set syn    # M0 检查：合成数据从头跑到尾
python -m upvar.stubs                                    # 还有哪些接口是占位实现
```

## 目录与归属

| 路径 | 负责 | 内容 |
|---|---|---|
| `config.yaml` | P5 | 全局配置（4.6 节原文 + 方法分组、实验定义） |
| `upvar/corrections.py` `synthetic.py` `leakage.py` `mechanism.py` | P2 | α 修正、合成数据、防偷看工具、半衰期 |
| `upvar/data.py` `forecasters.py` | P3 | 行情、收益、EWMA/GARCH |
| `upvar/online_var.py` | P1 | UP-VaR 与全部在线方法 |
| `upvar/baselines.py` `var_tests.py` | P4 | 经典基线、回测检验、DM 检验 |
| `upvar/io.py` `naming.py` `strategy.py` `_stub.py` `stubs.py` | P5 | 格式检查、命名解析、仓位控制（可选）、占位登记 |
| `upvar/plots/pN.py` | 各人 | 各自的图表，接口见 `upvar/plots/style.py` |
| `scripts/run_experiments.py` `make_figures.py` `hash_results.py` | P5 | 批量实验、出图、复现性检查 |
| `scripts/reproduce_e0.py` / `simulate_correction.py` | P1 / P2 | E0 复现 / S1 模拟 |
| `tests/test_pN_*.py` | 各人 | 自查清单已写成跳过的测试，实现后补断言 |
| `tests/test_interfaces.py` `test_io.py` `test_naming.py` `test_pipeline_smoke.py` | P5 | 接口冻结、格式、命名、端到端 |
| `third_party/up_for_ocp/` | P1 | 原仓库代码与 MIT 许可证（原样保留，不要改） |
| `data/panel/` | P3（合成数据 P2） | `{ticker}.csv` |
| `results/` | 自动生成 | 只从这里的 CSV 画图 |

## 开发流程

1. **分支**：每人从 `main` 拉自己的分支（如 `p1/online-var`），通过 PR 合并；PR 需要 CI（pytest）通过，并有 1 人审阅（P1↔P2、P3↔P4，涉及集成的 PR 由 P5 审）。
2. **占位实现**：骨架里每个接口都已经能运行，但挂着 `@stub("Px")`，返回的是形状正确的假结果。**实现完自己的函数后，删掉装饰器**；`python -m upvar.stubs` 会少一项。M2 之前全部清零。
3. **签名不要改**：`tests/test_interfaces.py` 逐字锁定了执行方案第 6 节的签名。确实要改：先在群里说，再在同一个 PR 里改这个测试。
4. **写结果一律用 `upvar.io.write_csv(df, path, schema)`**：它先调用 `validate`，再按固定格式写出（保证两次运行哈希一致）。读用 `read_csv`。
5. **自查**：先在合成数据上自查（`tests/conftest.py` 提供 `cfg`、`syn_panel` fixture），产出时间序列的函数都要过 `leakage.check_no_lookahead`。
6. **方法名**：只认 4.3 节的名字，解析统一用 `upvar.naming.parse_method`。

## 批量实验

```bash
python scripts/run_experiments.py --exp E1 --set dev -j 4          # 并行
python scripts/run_experiments.py --exp all --set syn --tickers SPY # 冒烟测试：合成数据 + SPY
python scripts/run_experiments.py --exp E3 --set dev --methods UP-S-log-std,UP-S-lin-std
python scripts/run_experiments.py --exp E1 --set dev --dry-run      # 只列任务
python scripts/make_figures.py
python scripts/hash_results.py runA runB                            # 比较两次完整运行
```

- 实验与方法分组定义在 `config.yaml` 的 `experiments` / `methods` 中。
- **断点续跑**：每个（标的, α, 方法, 波动率）单独缓存在 `results/cache/var/`，缓存带指纹（panel 内容 + 相关配置 + 相关源码）。改了代码或数据会自动重算，占位实现的旧结果不会残留；`--force` 全部重算。
- 合成数据：`data/panel/SYN-*.csv` 不存在时，现场调用 `synthetic.garch_t_panel` 生成（不落盘）。
- `results/var/`、`cache/`、`logs/` 体积大或每次会变，不进 git，一条命令即可重新生成。

## 留出集纪律

留出集（AAPL、GLD、TLT、ETH-USD、CSI300）的结果在 M3 之前**只由 P5 运行和保管**：

- 不加 `--unlock-heldout` 时，`run_experiments.py` 会跳过留出集；
- 留出集结果写到 `results_heldout/`，已在 `.gitignore` 中，不会被提交；
- M3 时 P5 把 `config.yaml` 的 `heldout_released` 改成 `true` 并一次性公布。

**2026-12-09 已公布（M3）。** 留出集用冻结后的代码只跑了一次（`--unlock-heldout`，结果先写在 `results_heldout/`），
公布时把缓存原样移进 `results/` 再汇总（630 个任务全部命中缓存，数字与锁定时完全一致）。
开发集 vs 留出集的对照见 `results/tables/tab6_dev_vs_heldout.csv`（第 9 节 H1–H7，方向全部一致），
留出集逐方法结果见 `tabA1_heldout_results.csv`。正文的表 3/3b/5、图 5/8 仍只用开发集（`upvar/plots/p4.py` 里已按 set 过滤）。

## M0 前请确认的约定

执行方案没写死、骨架里先这样定的地方。有异议请在 M0 之前提出：

| # | 约定 | 涉及 |
|---|---|---|
| 1 | panel 的 `date` 是普通列，index 为 0..n−1；第一行 `r`、`R` 为 NaN；预热期内预测列可以为 NaN，测试期内不行 | P2 P3 |
| 2 | `vol_forecast` 返回两列 `sig`、`nu`（EWMA 时 `nu` 为 NaN） | P3 |
| 3 | 分数为 NaN 的行（σ̂ 还没有值）在线方法不 predict、不 update，VaR 记 NaN；`T` = 有分数的天数 | P1 P2 |
| 4 | `results/var/{ticker}.csv` 包含预热期在内的所有行（`r` 非空的行），评估时再按区间筛选 | P1 P4 |
| 5 | `var_is_inf = isinf(var)`（正负无穷都算）；`breach = r < −var`，NaN 和 +inf 都记为没有突破 | P1 P4 |
| 6 | `tl_green/yellow/red` 是整数（各区的 250 天 block 数）；`pass_both` 的口径由 P4 定（小试验用的是 Kupiec + Christoffersen 独立性） | P4 |
| 7 | `dm.csv` 没有 `vol` 列，所以 DM 检验只对 EWMA 做（E1）。E6 若也要 DM，需要给 `dm.csv` 加 `vol` 列 | P4 |
| 8 | 基线不依赖 σ̂ 的选择；E6 时照样计算，`vol` 列标成 `garch`，方便按 vol 切片对比 | P4 |
| 9 | E5 中理论半衰期的 β **已由 P2 定为 `(x − α_eff)/(α_eff(1−α_eff))`**，x 取测试期实测突破率（`mechanism.betting_fraction`）。原定的初始押注比例 β₀ 对应 x=1/2（每天都突破），任何 α 下都给 ≈1.4 天，与实测无关，已弃用 | P2 |
| 10 | 仓位控制（E7，已实现）：`results/strategy/{ticker}.csv` 的列见 `io.SCHEMAS['strategy']`，体积大不进 git；汇总在 `results/tables/tab7_*.csv`。σ_target 取预热期 `sig_ewma` 中位数；VaR=+inf 时空仓，NaN 时不交易 | P5 |

## P2 侧的约定与发现（写论文和实现时请按这些来）

1. **`correction.floor = 0.25`**（P2 由模拟确定）。只作用于 S 修正：修正后 α 抬到不低于 `0.25α`。
   **J 保持原论文的保真行为，尾部可以为负**（α=1%、T=2500 时 α_eff = −0.005），这是 C1① 的证据，
   不做修补。主实验里 αT ≈ 25 远高于阈值 αT ≳ 12，floor 实际不触发。
2. **log 域与 lin 域的轨迹本来就不相同，这不是 bug。** UP 看到的是 `exp(S)`，其阈值收敛到
   `exp(S)` 的分位数；有限样本下经验分位数不等变于单调变换，所以两域会停在分数尺度的不同位置
   （模拟中覆盖率差 0.02–0.62 个百分点，方向一致，log 域略高，且随 T 收敛）。
   **恒等成立的是域内关系**：`exp(S) ≤ t̂ ⇔ S ≤ ln(t̂)`。P1 自查清单第 2 项要的是这个域内等价，
   不要写成“两域突破序列相同”，那个命题是假的。
3. **S1 模拟的覆盖率数值**已复现附录 A.1：T=2500、正态绝对值、lin 域、30 seeds 下
   none/J/S = 6.58/4.85/4.85（α=5%）、3.68/1.79/2.35（2.5%）、1.79/—/0.80（1%）。
   J 在 α=1% 时 α_eff<0，UP 无定义，结果里直接跳过该组合、表里标 “—”。
4. **`alpha_eff` 不做“α_eff ≤ 0 就退化为 none”的兜底**：那会掩盖失效。调用方（P1 的
   `make_predictor`）应当把非正的 α_eff 当成该方法的失效证据上报。

## 许可证

`third_party/up_for_ocp/` 来自 UP-OCP 原仓库，MIT 许可证，版权声明见该目录下的 `LICENSE`。
