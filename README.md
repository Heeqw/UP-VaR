# UP-VaR: Tuning-Free Online Conformal VaR at the Basel 99% Level

**UP-VaR** makes tuning-free online conformal Value-at-Risk (VaR) reliable at regulatory tail levels ($\alpha \in \{1\%, 2.5\%, 5\%\}$).

Existing tuning-free online conformal methods break down at the Basel 99% level in two distinct ways:
- **UP-OCP** under-covers as $\alpha$ shrinks, and its unscaled reference correction turns the effective target negative at $\alpha = 1\%$.
- **DtACI** outputs $\mathrm{VaR}_t = +\infty$ on 12.7%–34.5% of trading days at $\alpha = 1\%$.

**UP-VaR** introduces two parameter-free modifications to UP-OCP on standardized scores $S_t = (\hat\mu_t - r_t)/\hat\sigma_t$:
1. **$\alpha$-scaled finite-sample correction:** $\alpha_{\mathrm{eff}} = \max\!\bigl(\alpha - k_S\sqrt{\alpha(1-\alpha)/T},\, 0.25\,\alpha\bigr)$ with $k_S = 3.44$ pinned to the UP-OCP reference operating point $(\alpha = 5\%, T = 2500)$.
2. **Log-domain betting:** run the universal portfolio on $\exp(\min(S_t, 50))$ and map back via $s_t = \ln(\tilde s_t)$, turning multiplicative post-breach jumps into bounded additive steps.

## Key Results (2020–2026, 9 Assets × 3 Levels = 27 Cases, EWMA Volatility)

| Method | Tuning-Free | Pass Both Backtests (27) | Inf. VaR Days ($\alpha=1\%$) | Mean Tick Loss ($\alpha=1\%$, bps) | Mean p95 VaR ($\alpha=1\%$) |
|---|:---:|---:|---:|---:|---:|
| **UP-VaR (Ours)** | Yes | **27 / 27** | **0.0%** | 8.29 | **14.2%** |
| UP-S-lin | Yes | 24 / 27 | 0.0% | 11.33 | 25.4% |
| UP-OCP (raw) | Yes | 0 / 27 | 0.0% | 9.19 | 16.4% |
| DtACI (raw) | Yes | 26 / 27 | 21.7% (12.7%–34.5%) | 7.84 | 12.0% |
| DtACI (cap) | Yes | 26 / 27 | 0.0% | 10.34 | 24.1% |
| SF-OGD ($\gamma=1.0$) | No | 25 / 27 | 0.0% | 7.53 | 10.2% |
| SF-OGD ($\gamma=0.1$) | No | 0 / 27 | 0.0% | 9.95 | 5.7% |
| GARCH(1,1)-$t$ | — | 19 / 27 | 0.0% | 7.23 | 8.6% |
| RiskMetrics (EWMA) | — | 8 / 27 | 0.0% | 7.77 | 7.7% |
| Historical Sim (250d) | — | 9 / 27 | 0.0% | 8.36 | 8.0% |

> **Efficiency trade-off:** The price of eliminating learning-rate tuning is a **+6.3%** median tick-loss gap relative to a well-tuned SF-OGD ($\gamma = 1.0$) across all 27 cases (+12.6% at $\alpha = 1\%$).

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Requires Python 3.11+.

## Quick Start & Reproduction

All price panels (`data/panel/`) and summary outputs (`results/`) are included so every test, table, and figure can be reproduced offline.

```bash
# 1. Run the full test suite (including strict no-lookahead causality checks)
pytest

# 2. Regenerate all figures and LaTeX tables from results/ (offline, seconds)
python scripts/make_figures.py

# 3. Reproduce the full benchmark from price panels (~25 min on 16 CPU workers)
python scripts/run_experiments.py --exp all --set all -j 8

# 4. Run individual diagnostic experiments
python scripts/reproduce_e0.py                 # UP-OCP reference replication (AAPL/AMZN/GOOGL)
python scripts/simulate_correction.py          # Finite-sample alpha-correction simulation
python scripts/hash_results.py runA runB       # Byte-level reproducibility verification
```

### Asset Splits
- **Development set (4 assets):** `SPY`, `QQQ`, `NVDA`, `BTC-USD`
- **Held-out set (5 assets):** `AAPL`, `GLD`, `TLT`, `ETH-USD`, `CSI300`
- **Sample period:** 2018-01-01 to 2026-11-30 (2018–2019 warm-up; 2020–2026 test evaluation)

## Repository Structure

```text
.
├── config.yaml                  # Experiment, asset, volatility, and method configuration
├── upvar/                       # Core Python package
│   ├── online_var.py            # UP-VaR and all online conformal baselines
│   ├── corrections.py           # Uncorrected, Appendix-J, and alpha-scaled corrections
│   ├── forecasters.py           # Causal EWMA, GARCH(1,1)-t, and mean forecasters
│   ├── baselines.py             # Historical Simulation, RiskMetrics, GARCH-t VaR
│   ├── var_tests.py             # Kupiec POF, Christoffersen, Basel zones, Diebold–Mariano
│   ├── mechanism.py             # Post-breach jump and half-life analysis
│   ├── strategy.py              # VaR-based position sizing evaluation
│   ├── leakage.py               # Automated no-lookahead perturbation tests
│   ├── data.py                  # Price download and panel builder
│   ├── synthetic.py             # Synthetic GARCH-t return generator
│   └── plots/                   # Reproducible figure and table generators
├── scripts/                     # CLI entrypoints for experiments, simulation, and figures
├── tests/                       # Unit, interface, causality, and smoke tests
├── data/panel/                  # Prebuilt daily price/return/volatility panels (9 assets)
├── results/                     # Cached summary CSVs, LaTeX tables, and PDF figures
└── third_party/up_for_ocp/      # UP-OCP reference implementation (MIT license retained)
```

> The LaTeX manuscript source and presentation deck live on the [`report`](../../tree/report) branch.

## License & Acknowledgments

- This repository is released under the [MIT License](LICENSE).
- Our implementation builds on the MIT-licensed [UP-OCP](third_party/up_for_ocp/) reference implementation by Liu, Dobriban, and Orabona (ICML 2026); its original `LICENSE` is retained in `third_party/up_for_ocp/LICENSE`.
- Market price data were retrieved from Yahoo Finance and AkShare.
