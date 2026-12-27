# Bitcoin Candlestick Color Benchmark

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg)](https://pytorch.org/)
[![Dataset DOI](https://img.shields.io/badge/Mendeley%20Data-10.17632%2Fghhxnkk8bt.1-0A66C2.svg)](https://data.mendeley.com/datasets/ghhxnkk8bt/1)

A reproducible, strictly causal machine learning and PyTorch deep learning benchmark for daily Bitcoin candlestick color prediction across **8 frozen feature subsets** (`BFS`, `EFS1`, `EFS2`, `FSS1`–`FSS5`) derived from **Bitcoin-Color 4200 (Version 1)**.

## Key Features
- **Strictly Causal Data Pipeline:** Daily Bitcoin OHLCV records (`4,177` clean observations from April 13, 2012 to July 4, 2023; `46.06%` Red, `53.94%` Green) are sorted chronologically. All 28 engineered features (spot OHLCV, candlestick streaks, Ichimoku Cloud lines, scale-invariant cloud polarity states, and trailing color averages) use only past and current observations ($\le t$) to predict next-day candle color $y_t = \mathbb{I}(\text{Close}_{t+1} < \text{Open}_{t+1})$. Causality is verified via an automated future-perturbation invariance test (`code/test_causality.py`, $\max |\Delta x| = 0.0$).
- **Chronological Walk-Forward Evaluation:** Expanding-window 5-fold walk-forward validation ($n_{\text{eval}} = 2,298$ out-of-sample days) and chronological 70/15/15 hold-out ($n_{\text{test}} = 628$) with fold-internal standardization (`StandardScaler` fitted strictly on each training fold).
- **Cost-Sensitive Learning:** Preserves chronological structure and feature interpretability via fold-internal inverse class-frequency weighting (`class_weight='balanced'` / `scale_pos_weight` for ML; controlled comparison of Unweighted BCE, Weighted BCE, and Focal Loss $\gamma \in \{1.5, 2.0\}$ for PyTorch DL).
- **88 Model–Dataset Configurations:** Benchmarks 6 classical ML classifiers (`SVM`, `RandomForest`, `LGBMClassifier`, `XGBClassifier`, `NearestCentroid`, `QDA`) and 5 PyTorch sequence models (`LSTM`, `1D-CNN`, `Hybrid LSTM–CNN`, `Transformer`, `TCN`, window length $L=30$) across all 8 frozen datasets.
- **Statistical Validation & Sanity Checks:** Computes Accuracy, Balanced Accuracy, ROC-AUC, PR-AUC, MCC, and F1 (`mean ± std`), 95% Wilson and moving-block bootstrap CIs, Holm–Bonferroni corrected Binomial and pairwise McNemar tests, and shuffled-label leakage checks.

## Repository Structure
```text
btc-candlestick-color-benchmark/
├── code/
│   ├── utils.py            # Deterministic seeding, env.json provenance, metrics, Wilson & block-bootstrap CIs
│   ├── build_datasets.py   # Strictly causal reconstruction of all 8 datasets + metadata JSONs
│   ├── test_causality.py   # Future-perturbation invariance unit test (zero look-ahead verification)
│   ├── splits.py           # Chronological hold-out, 5-fold walk-forward, fold-internal scaling
│   ├── run_ml.py           # 6 ML models (4-CPU parallel), naive baselines, and ML sanity checks
│   ├── models_dl.py        # 5 PyTorch DL architectures + Weighted BCE & Focal Loss
│   ├── run_dl.py           # PyTorch walk-forward training (2x T4 GPU parallel), loss ablation, DL sanity check
│   └── run_stats.py        # Statistical tests, formatted Tables A–D, and summary bundle
├── data/
│   ├── raw/                # Unmodified Mendeley V1 raw CSV + metadata PDF
│   └── processed/          # Frozen causal datasets (dataset_BFS.csv .. dataset_FSS5.csv) + metadata JSONs
├── results/                # Verified fold-level CSV logs, summary tables, and statistical test outputs
├── env.json                # Hardware, library versions, and dataset SHA-256 provenance
├── requirements.txt        # Pinned Python dependencies
└── LICENSE                 # MIT License
```

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Reconstruct all 8 strictly causal datasets (pre-built in data/processed/)
python3 code/build_datasets.py

# 3. Verify zero look-ahead bias (max |Δx| = 0.0)
python3 code/test_causality.py

# 4. Run 6 ML models across all 8 datasets + baselines + sanity checks
python3 code/run_ml.py

# 5. Run 5 PyTorch DL models across all 8 datasets + Loss Ablation (2x T4 GPU recommended)
python3 code/run_dl.py --seq-len 30 --max-epochs 200 --batch-size 64

# 6. Run statistical tests, CIs, and formatted summary tables
python3 code/run_stats.py
```

## Verified Benchmark Results (5-Fold Walk-Forward, $n_{\text{eval}} = 2,298$)

Executed on dual NVIDIA Tesla T4 GPUs (CUDA 13.0, PyTorch 2.11.0, scikit-learn 1.6.1, XGBoost 3.4.1, LightGBM 4.6.0, commit `cf231059`).

### Reference Baselines
| Baseline | Accuracy | Balanced Accuracy | ROC-AUC | MCC |
| :--- | :---: | :---: | :---: | :---: |
| Coin-Flip (Random 0.50) | 0.5087 ± 0.0203 | 0.5090 ± 0.0204 | 0.5165 ± 0.0171 | +0.0179 ± 0.0406 |
| Majority Class | 0.5101 ± 0.0371 | 0.5000 ± 0.0000 | 0.5000 ± 0.0000 | 0.0000 ± 0.0000 |
| Persistence ($\hat{y}_t = y_{t-1}$) | 0.4582 ± 0.0243 | 0.4555 ± 0.0272 | 0.4555 ± 0.0272 | -0.0889 ± 0.0544 |

### Top Performing Models & Statistical Validation
| Family & Model (Dataset) | Accuracy | Balanced Accuracy | ROC-AUC | 95% Wilson CI (Acc) | $p_{\text{Holm}}$ vs. 0.50 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **ML: QDA (FSS1)** | 0.5243 ± 0.0551 | **0.5332 ± 0.0390** | 0.5243 ± 0.0503 | [0.5039, 0.5447] | 0.4936 |
| **DL: LSTM (FSS2)** | **0.5244 ± 0.0243** | 0.5129 ± 0.0262 | 0.5088 ± 0.0255 | [0.5039, 0.5447] | 0.4113 |
| **DL: Hybrid LSTM–CNN (FSS2)** | 0.5161 ± 0.0187 | **0.5139 ± 0.0222** | 0.5237 ± 0.0205 | [0.4957, 0.5365] | 1.0000 |
| **DL: TCN (FSS1)** | 0.5013 ± 0.0469 | 0.5133 ± 0.0370 | **0.5343 ± 0.0291** | [0.4809, 0.5217] | 1.0000 |
| **ML: RandomForest (EFS2)** | 0.5061 ± 0.0517 | 0.5220 ± 0.0339 | 0.5222 ± 0.0457 | [0.4857, 0.5265] | 1.0000 |
| **ML: SVM (FSS3)** | 0.5165 ± 0.0503 | 0.5203 ± 0.0366 | 0.5281 ± 0.0414 | [0.4961, 0.5369] | 1.0000 |

- **Loss Ablation (Transformer on FSS1, EFS2, FSS3):** Fold-internal **Weighted BCE** consistently achieves the highest Balanced Accuracy (`0.5039`, `0.5079`, `0.5013`) and stable minority-class F1 (`0.6219`–`0.6514`), whereas Focal Loss ($\gamma \in \{1.5, 2.0\}$) reduces minority-class F1 (`0.1485`–`0.2555`) with higher cross-fold variance.
- **Multiple-Testing & Leakage Sanity Checks:** After Holm–Bonferroni correction, observed gains over the 50% and majority-class baselines do not reach statistical significance (all pairwise McNemar $p_{\text{Holm}} = 1.0000$). Shuffled-label checks bring QDA (`FSS1`) to `0.5087` and Hybrid LSTM–CNN (`FSS2`) to `0.4932` balanced accuracy.

## Dataset Source
Bahaghighat, M., & Qorbani, M. (2025). *Bitcoin-Color 4200: Candlestick color prediction dataset using Ichimoku signals and additional features (Version 1)* [Data set]. Mendeley Data. https://doi.org/10.17632/ghhxnkk8bt.1

## License
This project is released under the [MIT License](LICENSE).
