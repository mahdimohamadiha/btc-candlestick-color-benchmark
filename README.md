# Bitcoin Candlestick Color Benchmark

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg)](https://pytorch.org/)
[![Dataset DOI](https://img.shields.io/badge/Mendeley%20Data-10.17632%2Fghhxnkk8bt.1-0A66C2.svg)](https://data.mendeley.com/datasets/ghhxnkk8bt/1)

A reproducible, strictly causal machine learning, PyTorch deep learning, and economic evaluation benchmark for daily cryptocurrency candlestick color prediction across **8 frozen feature subsets** (`BFS`, `EFS1`, `EFS2`, `FSS1`–`FSS5`) on **Bitcoin (BTC)** and cross-asset validation on **Ethereum (ETH-USD)**.

## Key Features
- **Strictly Causal Data Pipeline:** Daily Bitcoin OHLCV records (`4,177` clean observations; `46.06%` Red, `53.94%` Green) are sorted chronologically. All 28 engineered features (spot OHLCV, candlestick streaks, Ichimoku Cloud lines, scale-invariant cloud polarity states, and trailing color averages) use only past and current observations (≤ *t*) to predict next-day candle color *y*<sub>t</sub> = I(Close<sub>t+1</sub> &lt; Open<sub>t+1</sub>). Causality is verified via an automated future-perturbation invariance test (`code/test_causality.py`, `max |Δx| = 0.0`) on both BTC and ETH.
- **Chronological Walk-Forward Evaluation:** Expanding-window 5-fold walk-forward validation (*n*<sub>eval</sub> = 2,298 out-of-sample days on BTC; *n*<sub>eval</sub> = 1,121 on ETH) and chronological 70/15/15 hold-out (*n*<sub>test</sub> = 628) with fold-internal standardization (`StandardScaler` fitted strictly on each training fold), plus nested fold-internal feature-selection verification.
- **Cost-Sensitive Learning & Full 5-Architecture Loss Ablation:** Evaluates fold-internal inverse class-frequency weighting (`class_weight='balanced'` / `scale_pos_weight` for ML) and compares Unweighted BCE, Weighted BCE, and Focal Loss (γ ∈ {1.5, 2.0}) across **all 5 PyTorch DL architectures** (`LSTM`, `1D-CNN`, `Hybrid LSTM–CNN`, `Transformer`, `TCN`) on `EFS2`, `FSS1`, `FSS2`, and `FSS3`.
- **Economic Backtesting & Financial Baselines:** Evaluates Long-Short and Long-Only daily open-to-close trading rules net of realistic transaction costs (`0`, `5`, and `10 bps` per trade), benchmarked against `Buy-and-Hold`, `TSMOM (30d / 365d)`, and `Short-Term Reversal (1d / 5d)`, alongside sub-period (Pre-2020 vs. Post-2020), market-regime (Bull / Bear / Consolidation), and ATR volatility-thresholded label sensitivity analyses.
- **Statistical Validation & Sanity Checks:** Reports both fold-mean ± std and pooled metrics, 1,000-run Monte Carlo and analytical Coin-Flip baselines, 95% Wilson and moving-block bootstrap CIs, Holm–Bonferroni corrected Binomial and pairwise McNemar tests, and shuffled-label leakage checks.

## Repository Structure
```text
btc-candlestick-color-benchmark/
├── code/
│   ├── utils.py                 # Deterministic seeding, env.json provenance, metrics, Wilson & block-bootstrap CIs
│   ├── build_datasets.py        # Strictly causal reconstruction of all 8 datasets + metadata JSONs
│   ├── test_causality.py        # Future-perturbation invariance unit test (zero look-ahead verification)
│   ├── splits.py                # Chronological hold-out, 5-fold walk-forward, fold-internal scaling
│   ├── run_ml.py                # 6 ML models (4-CPU parallel), naive baselines, and ML sanity checks
│   ├── models_dl.py             # 5 PyTorch DL architectures + Weighted BCE & Focal Loss
│   ├── run_dl.py                # PyTorch walk-forward training (2x T4 GPU parallel), DL sanity check
│   ├── run_stats.py             # Statistical tests, formatted Tables A–D, and summary bundle
│   ├── run_rev2_analysis.py     # Economic backtest (0/5/10 bps), financial baselines, regimes, ATR, MC, audit
│   ├── run_full_dl_ablation.py  # Full 5-architecture DL cost-sensitive loss ablation (2x T4 GPU parallel)
│   └── run_eth_cross_asset.py   # Cross-asset validation on daily Ethereum (ETH-USD)
├── notebooks/
│   ├── 01_rev2_btc_economic_regimes_audit.ipynb  # Kaggle Run 01: BTC ML/DL + economic/regime/ATR/audit
│   └── 02_rev2_ablation_and_eth_cross_asset.ipynb # Kaggle Run 02: 5-arch DL loss ablation + ETH cross-asset
├── data/
│   ├── raw/                     # Mendeley V1 BTC raw CSV + metadata PDF + ETH-USD daily CSV
│   └── processed/               # Frozen causal datasets (dataset_BFS.csv .. dataset_FSS5.csv) + metadata JSONs
├── results/
│   ├── *.csv                    # Core 88-config walk-forward summaries, folds, and statistical tests
│   └── rev2/                    # Economic backtest, regimes, ATR, nested FS, full 5-arch ablation, ETH results
├── env.json                     # Hardware, library versions, and dataset SHA-256 provenance
├── requirements.txt             # Pinned Python dependencies
└── LICENSE                      # MIT License
```

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Verify zero look-ahead bias (max |Δx| = 0.0)
python3 code/test_causality.py

# 3. Core 88-configuration ML & DL benchmark (2x T4 GPU recommended for DL)
python3 code/run_ml.py --seed 42 --num-workers 4
python3 code/run_dl.py --seed 42 --seq-len 30 --max-epochs 200 --batch-size 64
python3 code/run_stats.py

# 4. Economic backtest (0/5/10 bps), financial baselines, regimes, ATR sensitivity & audit
python3 code/run_rev2_analysis.py --seed 42

# 5. Full 5-architecture DL loss ablation & Ethereum (ETH-USD) cross-asset validation
python3 code/run_full_dl_ablation.py --seed 42
python3 code/run_eth_cross_asset.py --seed 42
```

## Verified Benchmark Results (5-Fold Walk-Forward)

### 1. Reference Baselines (BTC, *n*<sub>eval</sub> = 2,298)
| Baseline | Accuracy (Mean ± Std) | Pooled Accuracy | Balanced Accuracy | MCC |
| :--- | :---: | :---: | :---: | :---: |
| Coin-Flip (Analytical) | 0.5000 ± 0.0104 | 0.5000 | 0.5000 | 0.0000 |
| Coin-Flip (1,000× Monte Carlo) | 0.5001 ± 0.0108 | 0.5001 | 0.5001 | +0.0002 |
| Majority Class (Fold-Specific) | 0.5101 ± 0.0371 | 0.5100 | 0.5000 | 0.0000 |
| Persistence (ŷ<sub>t</sub> = y<sub>t−1</sub>) | 0.4582 ± 0.0243 | 0.4582 | 0.4555 | -0.0889 |

### 2. Economic Backtesting & Financial Baselines (BTC, Net of 5 bps per Trade)
| Strategy | Accuracy | Bal. Acc. | Long-Short Cum. PnL | Long-Short Sharpe | Long-Short Max DD | Long-Only Cum. PnL | Long-Only Sharpe |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Buy-and-Hold** | 0.5100 | 0.5000 | +1,068.53% | 0.899 | -83.26% | +1,068.53% | 0.899 |
| **TSMOM (30d)** | 0.5139 | 0.5133 | **+1,210.45%** | **0.917** | -82.30% | **+3,088.81%** | **1.317** |
| **TSMOM (365d)** | 0.5122 | 0.5087 | +476.18% | 0.750 | -87.61% | +1,119.21% | 0.934 |
| **Short-Term Reversal (1d)** | **0.5418** | **0.5420** | -82.19% | 0.011 | -95.79% | +261.79% | 0.650 |
| **DL: LSTM (FSS2)** | 0.5244 | 0.5260 | +1,098.94% | 0.898 | -73.51% | +2,981.10% | 1.312 |
| **DL: Hybrid LSTM–CNN (FSS2)** | 0.5161 | 0.5185 | +392.34% | 0.710 | **-69.86%** | +2,020.57% | 1.228 |
| **DL: TCN (FSS2)** | 0.5205 | 0.5203 | +667.88% | 0.802 | -81.74% | +2,057.89% | 1.154 |
| **ML: XGBoost (FSS5)** | 0.5226 | 0.5242 | +138.93% | 0.557 | -82.77% | +1,386.76% | 1.115 |
| **ML: QDA (FSS1)** | 0.5244 | 0.5271 | -32.11% | 0.293 | -93.74% | +894.48% | 1.088 |

### 3. Full 5-Architecture DL Cost-Sensitive Loss Ablation (Averaged Across EFS2, FSS1, FSS2, FSS3)
- Across **all 5 DL architectures** (`LSTM`, `CNN`, `Hybrid LSTM–CNN`, `Transformer`, `TCN`), fold-internal **Weighted BCE** consistently achieves the highest minority-class F1 (`0.5592`–`0.6279`) with the lowest cross-fold variance (`σ = 0.059`–`0.156`), whereas Focal Loss (γ ∈ {1.5, 2.0}) collapses minority-class F1 (`0.010`–`0.356`, `σ = 0.045`–`0.316`).

### 4. Cross-Asset Validation on Ethereum (ETH-USD, *N* = 2,038, *n*<sub>eval</sub> = 1,121)
- Future-perturbation causality check passed (`max |Δx| = 0.0`).
- Top ML balanced accuracy: `NearestCentroid (FSS1)` `0.5234` and `RandomForest (BFS)` `0.5231`; top DL accuracy: `LSTM (EFS2)` `0.5370` and `TCN (FSS2)` `0.5361`.
- Net of 5 bps, `TSMOM (365d)` (`+469.63%`, Sharpe `1.089` Long-Short) and `TSMOM (30d)` (`+581.89%`, Sharpe `1.274` Long-Only) again outperform all ML and DL classifiers as well as Buy-and-Hold (`+279.94%`, Sharpe `0.937`).

## Dataset Source
Bahaghighat, M., & Qorbani, M. (2025). *Bitcoin-Color 4200: Candlestick color prediction dataset using Ichimoku signals and additional features (Version 1)* [Data set]. Mendeley Data. https://doi.org/10.17632/ghhxnkk8bt.1

## License
This project is released under the [MIT License](LICENSE).
