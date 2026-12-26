# Bitcoin Candlestick Color Benchmark (Leakage-Free, Cost-Sensitive)

Reproducible, leakage-free benchmarking pipeline across all eight frozen feature subsets (`BFS`, `EFS1`, `EFS2`, `FSS1`–`FSS5`) derived from **Bitcoin-Color 4200 (V1)** ([Mendeley Data DOI: 10.17632/ghhxnkk8bt.1](https://data.mendeley.com/datasets/ghhxnkk8bt/1)).

## Key Methodological Guarantees
- **Strictly Causal Feature & Target Pipeline:** Raw OHLCV data is oriented chronologically (oldest to newest), all 28 features are computed strictly from data $\le t$, and the binary target is $y_t = \mathbb{I}(\text{Close}_{t+1} < \text{Open}_{t+1})$ (`1 = Red`, `0 = Green`). Verified via future-perturbation unit test (`code/test_causality.py`).
- **Zero Data Leakage:** Strictly chronological hold-out (70/15/15) and 5 expanding-window walk-forward folds (`code/splits.py`). `StandardScaler` is fit exclusively inside each training fold.
- **No SVMSMOTE / No PCA in Main Pipeline:** Replaced with cost-sensitive learning (`class_weight='balanced'` / `scale_pos_weight` for ML; Unweighted BCE, Weighted BCE, and Focal Loss $\gamma \in \{1.5, 2.0\}$ ablation for PyTorch DL).
- **Full Coverage:** 6 ML models (`SVM`, `RandomForest`, `LGBMClassifier`, `XGBClassifier`, `NearestCentroid`, `QDA`) and 5 PyTorch DL architectures (`LSTM`, `CNN`, `Hybrid_LSTM_CNN`, `Transformer`, `TCN`) evaluated across all 8 datasets.
- **Statistical Rigor:** Accuracy, Balanced Accuracy, ROC-AUC, PR-AUC, MCC, F1 (`mean ± std`), 95% Wilson CIs, moving-block bootstrap CIs, Binomial, McNemar, paired t-test/Wilcoxon with Holm–Bonferroni correction, plus shuffled-label and reverse-time leakage sanity checks.

## Repository Structure
```text
btc-candlestick-color-benchmark/
├── code/
│   ├── utils.py            # Deterministic seeding, env.json provenance, metrics, Wilson & block-bootstrap CIs
│   ├── build_datasets.py   # Step 1 & 2: Strictly causal reconstruction of all 8 datasets + metadata JSONs
│   ├── test_causality.py   # Step 2: Future-perturbation invariance unit test (zero look-ahead proof)
│   ├── splits.py           # Step 3: Chronological hold-out, 5-fold walk-forward, fold-internal scaling
│   ├── run_ml.py           # Steps 5.1, 6.1, 8, 10: 6 ML models, 4 baselines, leakage sanity checks
│   ├── models_dl.py        # Steps 5.2, 6.2, 7: 5 PyTorch DL models + Weighted BCE & Focal Loss
│   ├── run_dl.py           # Steps 5.2, 6.2, 7, 8: PyTorch walk-forward training, loss ablation, DL sanity check
│   └── run_stats.py        # Steps 9 & 11: Statistical tests, Tables A-D, and single .txt result bundle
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
# 1. Reconstruct all 8 strictly causal datasets (already pre-built in data/processed/)
python3 code/build_datasets.py

# 2. Run mandatory causality & zero-leakage unit test
python3 code/test_causality.py

# 3. Run all 6 ML models across all 8 datasets + 4 baselines + leakage sanity checks
python3 code/run_ml.py

# 4. Run all 5 PyTorch DL models across all 8 datasets + Step 5.2 Loss Ablation (GPU recommended)
python3 code/run_dl.py --seq-len 30 --max-epochs 200 --batch-size 64

# 5. Run statistical tests, generate Tables A-D, and export single text bundle
python3 code/run_stats.py
```

## Results Summary
- **ML Benchmark (Table A):** `[TBD after run]`
- **DL Benchmark (Table B):** `[TBD after run]`
- **DL Loss Ablation (Table C):** `[TBD after run]`
- **Statistical Tests & 95% CIs (Table D):** `[TBD after run]`

## Dataset Citation
Bahaghighat, M., & Qorbani, M. (2025). *Bitcoin-Color 4200: Candlestick color prediction dataset using Ichimoku signals and additional features (Version 1)* [Data set]. Mendeley Data. https://doi.org/10.17632/ghhxnkk8bt.1
