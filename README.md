# Bitcoin Candlestick Color Benchmark (Leakage-Free, Cost-Sensitive)

Reproducible, strictly causal benchmarking pipeline across all eight frozen feature subsets (`BFS`, `EFS1`, `EFS2`, `FSS1`–`FSS5`) derived from **Bitcoin-Color 4200 (Version 1)** ([Mendeley Data DOI: 10.17632/ghhxnkk8bt.1](https://data.mendeley.com/datasets/ghhxnkk8bt/1)).

## Key Methodological Guarantees
- **Strictly Causal Feature & Target Pipeline:** Raw OHLCV data (4,177 clean daily observations from April 13, 2012 to July 4, 2023; 46.06% Red / 53.94% Green) is sorted chronologically (oldest to newest). All 28 features are computed strictly from data $\le t$, and the binary target is $y_t = \mathbb{I}(\text{Close}_{t+1} < \text{Open}_{t+1})$ (`1 = Red`, `0 = Green`). Verified via automated future-perturbation invariance test (`code/test_causality.py`, $\max |\Delta x| = 0.0$).
- **Zero Data Leakage:** Strictly chronological 70/15/15 hold-out ($n_{\text{test}} = 628$) and 5-fold expanding-window walk-forward validation ($n_{\text{eval}} = 2,298$ out-of-sample days) with `StandardScaler` fit exclusively inside each training fold (`code/splits.py`).
- **No SVMSMOTE / No PCA in Main Pipeline:** Replaced with fold-internal cost-sensitive learning (`class_weight='balanced'` / `scale_pos_weight` for ML; Unweighted BCE, Weighted BCE, and Focal Loss $\gamma \in \{1.5, 2.0\}$ ablation for PyTorch DL).
- **Full Coverage:** 6 classical ML models (`SVM`, `RandomForest`, `LGBMClassifier`, `XGBClassifier`, `NearestCentroid`, `QDA`) and 5 PyTorch DL architectures (`LSTM`, `CNN`, `Hybrid_LSTM_CNN`, `Transformer`, `TCN`, sequence length $L=30$) evaluated across all 8 datasets (88 total configurations).
- **Statistical Rigor:** Accuracy, Balanced Accuracy, ROC-AUC, PR-AUC, MCC, F1 (`mean ± std`), 95% Wilson CIs, moving-block bootstrap CIs, Holm–Bonferroni corrected Binomial and pairwise McNemar tests, plus shuffled-label and reverse-time sanity checks.

## Repository Structure
```text
btc-candlestick-color-benchmark/
├── code/
│   ├── utils.py            # Deterministic seeding, env.json provenance, metrics, Wilson & block-bootstrap CIs
│   ├── build_datasets.py   # Strictly causal reconstruction of all 8 datasets + metadata JSONs
│   ├── test_causality.py   # Future-perturbation invariance unit test (zero look-ahead proof)
│   ├── splits.py           # Chronological hold-out, 5-fold walk-forward, fold-internal scaling
│   ├── run_ml.py           # 6 ML models, naive baselines, and ML leakage sanity checks
│   ├── models_dl.py        # 5 PyTorch DL architectures + Weighted BCE & Focal Loss
│   ├── run_dl.py           # PyTorch walk-forward training, loss ablation, and DL sanity check
│   └── run_stats.py        # Statistical tests, Tables A-D, and single .txt result bundle
├── scripts/
│   └── generate_paper_figures.py  # Reproduces publication vector PDF figures from processed data & bundle
├── data/
│   ├── raw/                # Unmodified Mendeley V1 raw CSV + metadata PDF
│   └── processed/          # Frozen causal datasets (dataset_BFS.csv .. dataset_FSS5.csv) + metadata JSONs
├── results/                # Generated CSV tables, fold logs, and statistical test outputs
├── figures/                # Generated plots
├── logs/                   # Execution logs
├── env.json                # Environment & dataset SHA-256 provenance
└── requirements.txt        # Pinned dependencies
```

## Execution Pipeline (CLI)

```bash
# 1. Reconstruct all 8 strictly causal datasets (pre-built in data/processed/)
python3 code/build_datasets.py

# 2. Run mandatory causality & zero-leakage unit test
python3 code/test_causality.py

# 3. Run all 6 ML models across all 8 datasets + naive baselines + leakage sanity checks
python3 code/run_ml.py

# 4. Run all 5 PyTorch DL models across all 8 datasets + Loss Ablation (2x T4 GPU recommended)
python3 code/run_dl.py --seq-len 30 --max-epochs 200 --batch-size 64

# 5. Run statistical tests, generate Tables A-D, and export single text bundle
python3 code/run_stats.py

# 6. Reproduce all vector PDF paper figures in figures/
python3 scripts/generate_paper_figures.py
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

- **Loss Ablation (Transformer on FSS1, EFS2, FSS3):** Fold-internal **Weighted BCE** consistently achieves the highest Balanced Accuracy (`0.5039`, `0.5079`, `0.5013`) and stable minority-class F1 (`0.6219`–`0.6514`), whereas Focal Loss ($\gamma \in \{1.5, 2.0\}$) causes severe F1 collapse (`0.1485`–`0.2555`).
- **Multiple-Testing & Leakage Checks:** After Holm–Bonferroni correction, no model significantly outperforms the 50% or majority-class baselines (all pairwise McNemar $p_{\text{Holm}} = 1.0000$). Shuffled-label sanity checks collapse QDA (FSS1) to `0.5087` and Hybrid LSTM–CNN (FSS2) to `0.4932` balanced accuracy, confirming zero target leakage.

## Dataset Citation
Bahaghighat, M., & Qorbani, M. (2025). *Bitcoin-Color 4200: Candlestick color prediction dataset using Ichimoku signals and additional features (Version 1)* [Data set]. Mendeley Data. https://doi.org/10.17632/ghhxnkk8bt.1
