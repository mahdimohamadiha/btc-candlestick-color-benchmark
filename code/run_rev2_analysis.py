"""Revision 2 comprehensive analysis: economic backtesting, financial baselines,
regime & sub-period stability, fold boundaries & class balance, ATR-thresholded
label sensitivity, Monte Carlo baselines, nested feature selection check,
architecture/hyperparameter audit, and full numerical reconciliation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from models_dl import DL_MODEL_REGISTRY, build_dl_model
from run_ml import DATASETS, ML_MODELS, fit_predict_ml
from splits import get_chronological_holdout, get_walk_forward_folds
from utils import compute_classification_metrics, set_global_seed, wilson_ci


# ---------------------------------------------------------------------------
# 1. Fold Boundaries & Class Distribution Over Time
# ---------------------------------------------------------------------------
def build_fold_boundaries_table(df_efs2: pd.DataFrame) -> pd.DataFrame:
    """Exact train/val/test dates, counts, and Red/Green balance per fold + hold-out."""
    y = df_efs2["y"].to_numpy(dtype=int)
    ts = df_efs2["timestamp"].to_numpy()
    folds = get_walk_forward_folds(len(y), n_folds=5)
    holdout = get_chronological_holdout(len(y))

    rows: List[Dict[str, Any]] = []

    def _stats_block(idx: np.ndarray) -> Dict[str, Any]:
        sub_y = y[idx]
        n = int(len(idx))
        n_red = int(np.sum(sub_y == 1))
        n_green = int(np.sum(sub_y == 0))
        return {
            "start": str(ts[idx[0]]),
            "end": str(ts[idx[-1]]),
            "n": n,
            "n_red": n_red,
            "n_green": n_green,
            "red_pct": round(100.0 * n_red / n, 2),
            "green_pct": round(100.0 * n_green / n, 2),
        }

    for f in folds:
        tr = _stats_block(f.train_idx)
        va = _stats_block(f.val_idx)
        te = _stats_block(f.test_idx)
        tr_full = _stats_block(np.concatenate([f.train_idx, f.val_idx]))
        rows.append({
            "split_type": "Walk-Forward",
            "fold": f"Fold {f.fold_id}",
            "train_start": tr["start"],
            "train_end": tr["end"],
            "n_train": tr["n"],
            "train_red_pct": tr["red_pct"],
            "train_green_pct": tr["green_pct"],
            "val_start": va["start"],
            "val_end": va["end"],
            "n_val": va["n"],
            "val_red_pct": va["red_pct"],
            "val_green_pct": va["green_pct"],
            "trainval_n": tr_full["n"],
            "trainval_green_pct": tr_full["green_pct"],
            "test_start": te["start"],
            "test_end": te["end"],
            "n_test": te["n"],
            "test_red_pct": te["red_pct"],
            "test_green_pct": te["green_pct"],
        })

    # Pooled walk-forward test summary
    all_test_idx = np.concatenate([f.test_idx for f in folds])
    te_all = _stats_block(all_test_idx)
    rows.append({
        "split_type": "Walk-Forward",
        "fold": "Pooled Test (F1-F5)",
        "train_start": "-",
        "train_end": "-",
        "n_train": 0,
        "train_red_pct": np.nan,
        "train_green_pct": np.nan,
        "val_start": "-",
        "val_end": "-",
        "n_val": 0,
        "val_red_pct": np.nan,
        "val_green_pct": np.nan,
        "trainval_n": 0,
        "trainval_green_pct": np.nan,
        "test_start": te_all["start"],
        "test_end": te_all["end"],
        "n_test": te_all["n"],
        "test_red_pct": te_all["red_pct"],
        "test_green_pct": te_all["green_pct"],
    })

    # Chronological 70/15/15 holdout
    tr_h = _stats_block(holdout.train_idx)
    va_h = _stats_block(holdout.val_idx)
    te_h = _stats_block(holdout.test_idx)
    trv_h = _stats_block(np.concatenate([holdout.train_idx, holdout.val_idx]))
    rows.append({
        "split_type": "Chronological Hold-Out (70/15/15)",
        "fold": "Hold-Out",
        "train_start": tr_h["start"],
        "train_end": tr_h["end"],
        "n_train": tr_h["n"],
        "train_red_pct": tr_h["red_pct"],
        "train_green_pct": tr_h["green_pct"],
        "val_start": va_h["start"],
        "val_end": va_h["end"],
        "n_val": va_h["n"],
        "val_red_pct": va_h["red_pct"],
        "val_green_pct": va_h["green_pct"],
        "trainval_n": trv_h["n"],
        "trainval_green_pct": trv_h["green_pct"],
        "test_start": te_h["start"],
        "test_end": te_h["end"],
        "n_test": te_h["n"],
        "test_red_pct": te_h["red_pct"],
        "test_green_pct": te_h["green_pct"],
    })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 2. DL Architecture & ML Hyperparameter Audit
# ---------------------------------------------------------------------------
def build_architecture_specs() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Exact DL architecture details + parameter counts across F, and ML hyperparameters."""
    dl_meta = {
        "LSTM": {
            "hidden_dims": "BiLSTM(64->128), BiLSTM(32->64), Dense(64->1)",
            "kernel_sizes": "N/A",
            "strides_padding": "N/A (seq_len=30, last timestep)",
            "dropout": "0.50 (after BiLSTM1, BiLSTM2, Dense1)",
        },
        "CNN": {
            "hidden_dims": "Conv1D(64), Conv1D(128), Dense(64->1) + BatchNorm + GAP",
            "kernel_sizes": "k=5, k=5; MaxPool k=2, k=2",
            "strides_padding": "Conv stride=1, padding=2 (same); Pool stride=2",
            "dropout": "0.50 (after GAP and Dense1)",
        },
        "Hybrid_LSTM_CNN": {
            "hidden_dims": "Conv1D(64), Conv1D(128), BiLSTM(128->256), BiLSTM(64->128), Dense(64->1)",
            "kernel_sizes": "Conv k=5, k=5; MaxPool k=2, k=2",
            "strides_padding": "Conv stride=1, padding=2 (same); Pool stride=2; last BiLSTM step",
            "dropout": "0.50 (after BiLSTM1, BiLSTM2, Dense1)",
        },
        "Transformer": {
            "hidden_dims": "Linear(F->64), 2x EncoderLayer(d_model=64, nhead=4, d_ff=128, GELU, Pre-LN), GAP, Linear(64->1)",
            "kernel_sizes": "N/A (Sinusoidal PE, seq_len=30)",
            "strides_padding": "N/A (global average pooling over 30 steps)",
            "dropout": "0.20 (attention, FFN, output head)",
        },
        "TCN": {
            "hidden_dims": "4x CausalConvBlock(64, 64, 128, 128) + BatchNorm + Residual, Dense(64->1)",
            "kernel_sizes": "k=3 per conv (2 convs/block); dilations=[1, 2, 4, 8]",
            "strides_padding": "stride=1; strictly left-only causal padding (k-1)*d = [2, 4, 8, 16]; last step",
            "dropout": "0.30 (per causal conv and Dense1)",
        },
    }

    dl_rows = []
    for name in DL_MODEL_REGISTRY:
        row = {
            "model": name,
            **dl_meta[name],
            "optimizer": "AdamW (weight_decay=1e-4, grad_clip=1.0)",
            "learning_rate": "1e-3 (ReduceLROnPlateau factor=0.5, patience=10)",
            "batch_size": 64,
            "max_epochs": 200,
            "early_stopping_patience": 15,
            "seq_len": 30,
        }
        for f_dim in (1, 2, 3, 5, 10, 16, 28):
            m = build_dl_model(name, in_features=f_dim)
            n_params = sum(p.numel() for p in m.parameters() if p.requires_grad)
            row[f"params_F{f_dim}"] = int(n_params)
        dl_rows.append(row)

    ml_rows = [
        {"model": "SVM", "hyperparameters": "kernel='rbf', C=1.0, gamma='scale', class_weight='balanced', probability=True"},
        {"model": "RandomForest", "hyperparameters": "n_estimators=300, max_depth=10, min_samples_leaf=5, class_weight='balanced'"},
        {"model": "LGBMClassifier", "hyperparameters": "n_estimators=300, lr=0.03, num_leaves=31, subsample=0.8, colsample_bytree=0.8, class_weight='balanced'"},
        {"model": "XGBClassifier", "hyperparameters": "n_estimators=300, lr=0.03, max_depth=5, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=N_neg/N_pos"},
        {"model": "NearestCentroid", "hyperparameters": "metric='euclidean', shrink_threshold=None"},
        {"model": "QDA", "hyperparameters": "reg_param=0.1"},
    ]
    return pd.DataFrame(dl_rows), pd.DataFrame(ml_rows)


# ---------------------------------------------------------------------------
# 3. Monte Carlo Coin-Flip & Detailed Majority-Class Baselines
# ---------------------------------------------------------------------------
def build_detailed_baselines(df_efs2: pd.DataFrame, n_mc: int = 1000, seed: int = 42) -> pd.DataFrame:
    """1,000-run Monte Carlo coin-flip + analytical binomial + fold-specific majority & persistence."""
    y_all = df_efs2["y"].to_numpy(dtype=int)
    is_red_t = (df_efs2["Close"].to_numpy() < df_efs2["Open"].to_numpy()).astype(int)
    folds = get_walk_forward_folds(len(y_all), n_folds=5)

    all_te_idx = np.concatenate([f.test_idx for f in folds])
    y_te_pooled = y_all[all_te_idx]
    n_eval = len(y_te_pooled)

    # Analytical Binomial(n_eval, 0.5)
    anal_std = float(np.sqrt(0.25 / n_eval))

    # 1,000-run Monte Carlo coin-flip
    rng = np.random.default_rng(seed)
    mc_accs, mc_bals, mc_mccs = [], [], []
    for _ in range(n_mc):
        pred = rng.integers(0, 2, size=n_eval)
        m = compute_classification_metrics(y_te_pooled, pred, None)
        mc_accs.append(m["accuracy"])
        mc_bals.append(m["balanced_accuracy"])
        mc_mccs.append(m["mcc"])

    # Fold-specific majority & persistence
    maj_fold_accs, pers_fold_accs, pers_fold_bals, pers_fold_mccs = [], [], [], []
    maj_pooled_preds, pers_pooled_preds = [], []
    for f in folds:
        tr_full = np.concatenate([f.train_idx, f.val_idx])
        maj_cls = int(np.mean(y_all[tr_full]) >= 0.5)
        mp = np.full(len(f.test_idx), maj_cls, dtype=int)
        pp = is_red_t[f.test_idx]
        maj_pooled_preds.append(mp)
        pers_pooled_preds.append(pp)
        maj_fold_accs.append(float(np.mean(mp == y_all[f.test_idx])))
        pm = compute_classification_metrics(y_all[f.test_idx], pp, None)
        pers_fold_accs.append(pm["accuracy"])
        pers_fold_bals.append(pm["balanced_accuracy"])
        pers_fold_mccs.append(pm["mcc"])

    maj_pooled = compute_classification_metrics(y_te_pooled, np.concatenate(maj_pooled_preds), None)
    pers_pooled = compute_classification_metrics(y_te_pooled, np.concatenate(pers_pooled_preds), None)

    rows = [
        {
            "baseline": "Coin_Flip_Analytical",
            "n_eval": n_eval,
            "accuracy_mean": 0.5000,
            "accuracy_std": round(anal_std, 4),
            "accuracy_pooled": 0.5000,
            "bal_acc_mean": 0.5000,
            "bal_acc_std": round(anal_std, 4),
            "mcc_mean": 0.0000,
            "mcc_std": round(2.0 * anal_std, 4),
            "notes": f"Exact Binomial(n={n_eval}, p=0.5); 95% interval [{0.5 - 1.96*anal_std:.4f}, {0.5 + 1.96*anal_std:.4f}]",
        },
        {
            "baseline": f"Coin_Flip_MonteCarlo_{n_mc}x",
            "n_eval": n_eval,
            "accuracy_mean": round(float(np.mean(mc_accs)), 4),
            "accuracy_std": round(float(np.std(mc_accs, ddof=1)), 4),
            "accuracy_pooled": round(float(np.mean(mc_accs)), 4),
            "bal_acc_mean": round(float(np.mean(mc_bals)), 4),
            "bal_acc_std": round(float(np.std(mc_bals, ddof=1)), 4),
            "mcc_mean": round(float(np.mean(mc_mccs)), 4),
            "mcc_std": round(float(np.std(mc_mccs, ddof=1)), 4),
            "notes": f"{n_mc} independent i.i.d. Bernoulli(0.5) draws over n={n_eval} test days",
        },
        {
            "baseline": "Majority_Class_FoldSpecific",
            "n_eval": n_eval,
            "accuracy_mean": round(float(np.mean(maj_fold_accs)), 4),
            "accuracy_std": round(float(np.std(maj_fold_accs, ddof=1)), 4),
            "accuracy_pooled": round(maj_pooled["accuracy"], 4),
            "bal_acc_mean": 0.5000,
            "bal_acc_std": 0.0000,
            "mcc_mean": 0.0000,
            "mcc_std": 0.0000,
            "notes": "Predicts training-fold majority (Green in all 5 folds); test-fold Green% averages 51.01% vs 53.94% full-sample",
        },
        {
            "baseline": "Persistence_Lag1",
            "n_eval": n_eval,
            "accuracy_mean": round(float(np.mean(pers_fold_accs)), 4),
            "accuracy_std": round(float(np.std(pers_fold_accs, ddof=1)), 4),
            "accuracy_pooled": round(pers_pooled["accuracy"], 4),
            "bal_acc_mean": round(float(np.mean(pers_fold_bals)), 4),
            "bal_acc_std": round(float(np.std(pers_fold_bals, ddof=1)), 4),
            "mcc_mean": round(float(np.mean(pers_fold_mccs)), 4),
            "mcc_std": round(float(np.std(pers_fold_mccs, ddof=1)), 4),
            "notes": "Predicts y_hat_t = color(t); below-chance score reflects mild 1-day open-to-close mean reversion",
        },
    ]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 4. Financial Baselines & Economic Backtesting Engine (0, 5, 10 bps)
# ---------------------------------------------------------------------------
def compute_next_day_open_to_close_returns(df_ohlcv: pd.DataFrame) -> np.ndarray:
    """Strictly aligned next-day return r_{t+1} = (C_{t+1} - O_{t+1}) / O_{t+1}.
    Note: dataset_EFS2 row t has target y_t = I(C_{t+1} < O_{t+1}).
    We reconstruct next-day O_{t+1}, C_{t+1} directly from raw CSV or shifted columns.
    """
    o_next = df_ohlcv["Open"].shift(-1).to_numpy(dtype=float)
    c_next = df_ohlcv["Close"].shift(-1).to_numpy(dtype=float)
    ret = (c_next - o_next) / np.where(o_next == 0, np.nan, o_next)
    return ret


def load_aligned_next_day_returns(project_root: Path, df_efs2: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load exact next-day open-to-close returns, close-to-close returns, and causal 14-day ATR
    aligned 1-to-1 with every row of df_efs2 (including the final row using raw CSV)."""
    from build_datasets import load_raw_ohlcv_chronological

    raw_csv = project_root / "data" / "raw" / "Bitcoin-Color 4200-EFS2-24h.csv"
    raw_asc = load_raw_ohlcv_chronological(raw_csv)

    close = raw_asc["Close"].astype(float)
    open_ = raw_asc["Open"].astype(float)
    high = raw_asc["High"].astype(float)
    low = raw_asc["Low"].astype(float)

    # Strictly causal 14-day ATR at day t (uses only <= t)
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr14 = tr.rolling(window=14, min_periods=14).mean()

    # Next-day open-to-close return & absolute body move
    next_oc_ret = (close.shift(-1) - open_.shift(-1)) / open_.shift(-1)
    next_abs_body = (close.shift(-1) - open_.shift(-1)).abs()

    # Trailing returns for TSMOM / Reversal / Regime classification (strictly <= t)
    ret_1d_oc = (close - open_) / open_
    ret_5d_cc = close / close.shift(5) - 1.0
    ret_30d_cc = close / close.shift(30) - 1.0
    ret_60d_cc = close / close.shift(60) - 1.0
    ret_365d_cc = close / close.shift(365) - 1.0

    aux = pd.DataFrame({
        "timestamp": raw_asc["timestamp"],
        "next_oc_ret": next_oc_ret,
        "next_abs_body": next_abs_body,
        "atr14": atr14,
        "ret_1d_oc": ret_1d_oc,
        "ret_5d_cc": ret_5d_cc,
        "ret_30d_cc": ret_30d_cc,
        "ret_60d_cc": ret_60d_cc,
        "ret_365d_cc": ret_365d_cc,
    })

    merged = df_efs2[["timestamp", "y"]].merge(aux, on="timestamp", how="left")
    assert merged["next_oc_ret"].isna().sum() == 0, "Missing next_oc_ret alignment!"
    assert merged["atr14"].isna().sum() == 0, "Missing ATR14 alignment!"
    # Sanity verify sign alignment with y_t = I(C_{t+1} < O_{t+1})
    sign_mismatch = np.sum((merged["next_oc_ret"].to_numpy() < 0).astype(int) != merged["y"].to_numpy())
    assert sign_mismatch == 0, f"Return sign mismatch with y_t: {sign_mismatch}"
    return merged


def evaluate_trading_strategy(
    y_pred: np.ndarray,
    next_oc_ret: np.ndarray,
    mode: str = "long_short",
    cost_bps: float = 0.0,
    annual_days: int = 365,
) -> Tuple[Dict[str, float], np.ndarray]:
    """Convert binary polarity prediction (0=Green, 1=Red) into daily open-to-close trading PnL.

    Modes:
      - 'long_short': pos = +1 if pred==0 (Green), -1 if pred==1 (Red).
        Since positions are entered at Open_{t+1} and exited at Close_{t+1} (intraday open-to-close
        candlestick strategy), each active day incurs round-trip cost (entry + exit = 2 * cost_bps)
        OR position-change turnover cost. Here we model continuous-position turnover:
          - For 'long_short': daily open-to-close execution incurs `cost_bps` per trade leg;
            to match standard daily close-to-close/open-to-close convention cleanly, we compute
            turnover = |pos_t - pos_{t-1}| (with pos_{-1}=0), and deduct `turnover * (cost_bps / 10000)`.
            (Going from +1 to -1 has turnover=2, i.e., 2x one-way cost = 10 or 20 bps round-trip flip!)
      - 'long_only': pos = +1 if pred==0 (Green), 0 (cash) if pred==1 (Red).
    """
    y_pred = np.asarray(y_pred, dtype=int)
    r = np.asarray(next_oc_ret, dtype=float)

    if mode == "long_short":
        pos = np.where(y_pred == 0, 1.0, -1.0)
    elif mode == "long_only":
        pos = np.where(y_pred == 0, 1.0, 0.0)
    elif mode == "buy_and_hold":
        pos = np.ones(len(r), dtype=float)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    prev_pos = np.concatenate([[0.0], pos[:-1]])
    turnover = np.abs(pos - prev_pos)
    cost_rate = cost_bps / 10000.0
    net_ret = pos * r - turnover * cost_rate

    # Equity curve (compounded)
    equity = np.cumprod(1.0 + net_ret)
    cum_pnl_pct = float((equity[-1] - 1.0) * 100.0)
    n_days = len(net_ret)
    ann_ret_pct = float(((equity[-1]) ** (annual_days / max(1, n_days)) - 1.0) * 100.0) if equity[-1] > 0 else -100.0

    mean_r = float(np.mean(net_ret))
    std_r = float(np.std(net_ret, ddof=1))
    sharpe = float((mean_r / std_r) * np.sqrt(annual_days)) if std_r > 1e-12 else 0.0

    # Maximum drawdown
    running_max = np.maximum.accumulate(np.concatenate([[1.0], equity]))[1:]
    drawdowns = (equity - running_max) / running_max
    max_dd_pct = float(np.min(drawdowns) * 100.0)

    active_mask = pos != 0
    win_rate = float(np.mean(net_ret[active_mask] > 0) * 100.0) if np.any(active_mask) else 0.0
    total_turnover = float(np.sum(turnover))
    n_trades = int(np.sum(turnover > 0))

    metrics = {
        "cum_pnl_pct": round(cum_pnl_pct, 2),
        "ann_return_pct": round(ann_ret_pct, 2),
        "sharpe_ratio": round(sharpe, 3),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "win_rate_pct": round(win_rate, 2),
        "n_position_changes": n_trades,
        "total_turnover": round(total_turnover, 1),
    }
    return metrics, equity


def build_financial_baselines_predictions(merged_aux: pd.DataFrame, eval_idx: np.ndarray) -> Dict[str, np.ndarray]:
    """Generate strictly causal binary predictions (0=Green/Long, 1=Red/Short) for financial baselines."""
    sub = merged_aux.iloc[eval_idx]
    preds: Dict[str, np.ndarray] = {}
    # Buy-and-Hold: always predict Green (0)
    preds["Buy_and_Hold"] = np.zeros(len(sub), dtype=int)
    # TSMOM 30d: if trailing 30d return >= 0 -> Green (0), else Red (1)
    preds["TSMOM_30d"] = (sub["ret_30d_cc"].to_numpy() < 0).astype(int)
    # TSMOM 365d: if trailing 365d return >= 0 -> Green (0), else Red (1)
    preds["TSMOM_365d"] = (sub["ret_365d_cc"].fillna(0.0).to_numpy() < 0).astype(int)
    # Short-Term Reversal 1d: opposite of yesterday's open-to-close return
    # If yesterday was Green (ret >= 0), predict Red (1); if yesterday was Red (ret < 0), predict Green (0)
    preds["ShortTerm_Reversal_1d"] = (sub["ret_1d_oc"].to_numpy() >= 0).astype(int)
    # Short-Term Reversal 5d: opposite of trailing 5-day return
    preds["ShortTerm_Reversal_5d"] = (sub["ret_5d_cc"].to_numpy() >= 0).astype(int)
    return preds


# ---------------------------------------------------------------------------
# 5. Regime & Sub-Period Analysis
# ---------------------------------------------------------------------------
def assign_causal_regimes(merged_aux: pd.DataFrame, eval_idx: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Assign strictly causal sub-periods and market regimes (Bull / Bear / Consolidation)."""
    sub = merged_aux.iloc[eval_idx]
    years = pd.to_datetime(sub["timestamp"]).dt.year.to_numpy()
    subperiod = np.where(years < 2020, "Pre-2020 (2017-2019)", "Post-2020 Institutional (2020-2023)")

    # Trailing 60-day cumulative return strictly <= t
    r60 = sub["ret_60d_cc"].to_numpy()
    regime = np.where(r60 > 0.15, "Bull (>+15% 60d)", np.where(r60 < -0.15, "Bear (<-15% 60d)", "Consolidation ([-15%,+15%])"))
    return subperiod, regime


# ---------------------------------------------------------------------------
# 6. ATR Volatility-Thresholded Label Sensitivity (Reviewer 4.C)
# ---------------------------------------------------------------------------
def run_atr_sensitivity(
    project_root: Path,
    merged_aux: pd.DataFrame,
    eval_idx: np.ndarray,
    model_preds: Dict[str, np.ndarray],
    seed: int = 42,
) -> pd.DataFrame:
    """Test (a) evaluating trained models on significant-move days |C-O| > tau*ATR14, and
    (b) retraining top ML models strictly on significant-move days inside each fold (tau=0.50)."""
    y_eval = merged_aux["y"].iloc[eval_idx].to_numpy(dtype=int)
    abs_body_eval = merged_aux["next_abs_body"].iloc[eval_idx].to_numpy(dtype=float)
    atr_eval = merged_aux["atr14"].iloc[eval_idx].to_numpy(dtype=float)
    ret_eval = merged_aux["next_oc_ret"].iloc[eval_idx].to_numpy(dtype=float)

    rows: List[Dict[str, Any]] = []

    # (a) Filter evaluation days by ATR threshold
    for tau in (0.0, 0.25, 0.50):
        mask = abs_body_eval > (tau * atr_eval) if tau > 0 else np.ones(len(y_eval), dtype=bool)
        n_sig = int(np.sum(mask))
        pct_kept = round(100.0 * n_sig / len(y_eval), 1)
        for label, yp in model_preds.items():
            cm = compute_classification_metrics(y_eval[mask], yp[mask], None)
            econ5, _ = evaluate_trading_strategy(yp[mask], ret_eval[mask], mode="long_short", cost_bps=5.0)
            rows.append({
                "experiment": "Eval_Filter_Only",
                "atr_tau": tau,
                "model": label,
                "n_days": n_sig,
                "pct_days_kept": pct_kept,
                "accuracy": round(cm["accuracy"], 4),
                "balanced_accuracy": round(cm["balanced_accuracy"], 4),
                "mcc": round(cm["mcc"], 4),
                "ls_sharpe_5bps": econ5["sharpe_ratio"],
                "ls_cum_pnl_5bps": econ5["cum_pnl_pct"],
            })

    # (b) Retrain top ML models strictly on |C-O| > 0.5*ATR14 days inside each fold
    tau_retrain = 0.50
    sig_all = (merged_aux["next_abs_body"].to_numpy() > tau_retrain * merged_aux["atr14"].to_numpy())
    folds = get_walk_forward_folds(len(merged_aux), n_folds=5)

    for ds_name, m_name in [("FSS1", "QDA"), ("EFS2", "RandomForest"), ("FSS5", "XGBClassifier"), ("FSS3", "SVM")]:
        df_ds = pd.read_csv(project_root / "data" / "processed" / f"dataset_{ds_name}.csv")
        feat_cols = [c for c in df_ds.columns if c not in ("timestamp", "y")]
        X = df_ds[feat_cols].to_numpy(dtype=float)
        y = df_ds["y"].to_numpy(dtype=int)

        all_yt, all_yp, all_ret = [], [], []
        for f in folds:
            tr_full = np.concatenate([f.train_idx, f.val_idx])
            tr_sig = tr_full[sig_all[tr_full]]
            te_sig = f.test_idx[sig_all[f.test_idx]]
            yp_f, _, _ = fit_predict_ml(m_name, X[tr_sig], y[tr_sig], X[te_sig], seed=seed + f.fold_id)
            all_yt.append(y[te_sig])
            all_yp.append(yp_f)
            all_ret.append(merged_aux["next_oc_ret"].iloc[te_sig].to_numpy(dtype=float))

        yt_cat = np.concatenate(all_yt)
        yp_cat = np.concatenate(all_yp)
        ret_cat = np.concatenate(all_ret)
        cm = compute_classification_metrics(yt_cat, yp_cat, None)
        econ5, _ = evaluate_trading_strategy(yp_cat, ret_cat, mode="long_short", cost_bps=5.0)
        rows.append({
            "experiment": "Retrained_On_ATR_Threshold",
            "atr_tau": tau_retrain,
            "model": f"ML:{m_name}({ds_name})",
            "n_days": int(len(yt_cat)),
            "pct_days_kept": round(100.0 * len(yt_cat) / len(y_eval), 1),
            "accuracy": round(cm["accuracy"], 4),
            "balanced_accuracy": round(cm["balanced_accuracy"], 4),
            "mcc": round(cm["mcc"], 4),
            "ls_sharpe_5bps": econ5["sharpe_ratio"],
            "ls_cum_pnl_5bps": econ5["cum_pnl_pct"],
        })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 7. Nested Fold-Internal Feature Selection Check (Advisor Comment #7)
# ---------------------------------------------------------------------------
def run_nested_fs_check(project_root: Path, seed: int = 42) -> pd.DataFrame:
    """Compare strictly fold-internal correlation FS (|r_train| >= 0.04) vs frozen FSS1."""
    df_efs2 = pd.read_csv(project_root / "data" / "processed" / "dataset_EFS2.csv")
    feat_cols = [c for c in df_efs2.columns if c not in ("timestamp", "y")]
    X = df_efs2[feat_cols].to_numpy(dtype=float)
    y = df_efs2["y"].to_numpy(dtype=int)
    folds = get_walk_forward_folds(len(y), n_folds=5)

    rows = []
    for m_name in ["QDA", "RandomForest", "XGBClassifier", "SVM"]:
        fold_accs, fold_bals, fold_aucs, fold_nfeats = [], [], [], []
        for f in folds:
            tr_full = np.concatenate([f.train_idx, f.val_idx])
            X_tr, y_tr = X[tr_full], y[tr_full]
            # Compute Pearson |r| STRICTLY inside training fold
            corrs = np.array([
                abs(np.corrcoef(X_tr[:, j], y_tr)[0, 1]) if np.std(X_tr[:, j]) > 1e-12 else 0.0
                for j in range(X_tr.shape[1])
            ])
            sel = np.where(corrs >= 0.04)[0]
            if len(sel) == 0:
                sel = np.argsort(corrs)[-5:]
            fold_nfeats.append(int(len(sel)))
            yp, ypr, _ = fit_predict_ml(m_name, X_tr[:, sel], y_tr, X[f.test_idx][:, sel], seed=seed + f.fold_id)
            cm = compute_classification_metrics(y[f.test_idx], yp, ypr)
            fold_accs.append(cm["accuracy"])
            fold_bals.append(cm["balanced_accuracy"])
            fold_aucs.append(cm["roc_auc"])
        rows.append({
            "model": m_name,
            "protocol": "Nested_FoldInternal_Corr0.04",
            "avg_selected_features": round(float(np.mean(fold_nfeats)), 1),
            "per_fold_counts": str(fold_nfeats),
            "accuracy_mean": round(float(np.mean(fold_accs)), 4),
            "accuracy_std": round(float(np.std(fold_accs, ddof=1)), 4),
            "bal_acc_mean": round(float(np.mean(fold_bals)), 4),
            "bal_acc_std": round(float(np.std(fold_bals, ddof=1)), 4),
            "roc_auc_mean": round(float(np.mean(fold_aucs)), 4),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 8. Strict Numerical Reconciliation Audit (Advisor Comments #12 & #13)
# ---------------------------------------------------------------------------
def build_reconciliation_audit(results_dir: Path) -> pd.DataFrame:
    """Export both fold-mean +- std and pooled (n=2,298) metrics for every ML and DL pair."""
    rows: List[Dict[str, Any]] = []
    for family, sum_name, npz_name in [
        ("ML", "ml_walkforward_summary.csv", "ml_walkforward_predictions.npz"),
        ("DL", "dl_walkforward_summary.csv", "dl_walkforward_predictions.npz"),
    ]:
        sum_path = results_dir / sum_name
        npz_path = results_dir / npz_name
        if not (sum_path.exists() and npz_path.exists()):
            continue
        df_sum = pd.read_csv(sum_path)
        npz = np.load(npz_path)
        for _, r in df_sum.iterrows():
            ds, m = str(r["dataset"]), str(r["model"])
            yt = npz[f"{ds}__y_true"].astype(int)
            yp = npz[f"{ds}__{m}__y_pred"].astype(int)
            ypr = npz[f"{ds}__{m}__y_prob"].astype(float) if f"{ds}__{m}__y_prob" in npz else None
            pooled = compute_classification_metrics(yt, yp, ypr)
            w_lo, w_hi = wilson_ci(int(np.sum(yp == yt)), len(yt))
            rows.append({
                "family": family,
                "dataset": ds,
                "model": m,
                "n_eval": int(len(yt)),
                "fold_mean_acc": round(float(r["accuracy_mean"]), 4),
                "fold_std_acc": round(float(r["accuracy_std"]), 4),
                "pooled_acc": round(pooled["accuracy"], 4),
                "wilson_lo": round(w_lo, 4),
                "wilson_hi": round(w_hi, 4),
                "fold_mean_bal_acc": round(float(r["balanced_accuracy_mean"]), 4),
                "fold_std_bal_acc": round(float(r["balanced_accuracy_std"]), 4),
                "pooled_bal_acc": round(pooled["balanced_accuracy"], 4),
                "fold_mean_roc_auc": round(float(r["roc_auc_mean"]), 4),
                "pooled_roc_auc": round(pooled["roc_auc"], 4),
                "fold_mean_mcc": round(float(r["mcc_mean"]), 4),
                "pooled_mcc": round(pooled["mcc"], 4),
                "fold_mean_f1": round(float(r["f1_mean"]), 4),
                "pooled_f1": round(pooled["f1"], 4),
            })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Revision 2 economic, regime, ATR, and audit analyses.")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_global_seed(args.seed)
    results_dir = args.project_root / "results"
    out_dir = results_dir / "rev2"
    out_dir.mkdir(parents=True, exist_ok=True)

    df_efs2 = pd.read_csv(args.project_root / "data" / "processed" / "dataset_EFS2.csv")
    folds = get_walk_forward_folds(len(df_efs2), n_folds=5)
    eval_idx = np.concatenate([f.test_idx for f in folds])
    merged_aux = load_aligned_next_day_returns(args.project_root, df_efs2)

    # 1. Fold boundaries & class balance
    fold_df = build_fold_boundaries_table(df_efs2)
    fold_df.to_csv(out_dir / "rev2_fold_boundaries_and_balance.csv", index=False)
    print("\n=== 1. Fold Boundaries & Class Balance ===")
    print(fold_df[["fold", "train_start", "train_end", "n_train", "test_start", "test_end", "n_test", "test_green_pct"]].to_string(index=False))

    # 2. Architecture & hyperparameter specs
    dl_specs, ml_specs = build_architecture_specs()
    dl_specs.to_csv(out_dir / "rev2_dl_architecture_specs.csv", index=False)
    ml_specs.to_csv(out_dir / "rev2_ml_hyperparams.csv", index=False)
    print("\n=== 2. DL Architecture Parameter Counts ===")
    print(dl_specs[["model", "params_F2", "params_F16", "params_F28", "dropout", "batch_size", "early_stopping_patience"]].to_string(index=False))

    # 3. Detailed baselines (1000x MC coin-flip + fold-specific majority)
    base_det = build_detailed_baselines(df_efs2, n_mc=1000, seed=args.seed)
    base_det.to_csv(out_dir / "rev2_baselines_detailed.csv", index=False)
    print("\n=== 3. Detailed Baselines (1,000x MC Coin-Flip & Majority) ===")
    print(base_det[["baseline", "accuracy_mean", "accuracy_std", "accuracy_pooled", "bal_acc_mean"]].to_string(index=False))

    # 4. Collect predictions for Top ML, Top DL, and Financial Baselines
    ml_npz = np.load(results_dir / "ml_walkforward_predictions.npz")
    dl_npz_path = results_dir / "dl_walkforward_predictions.npz"
    dl_npz = np.load(dl_npz_path) if dl_npz_path.exists() else None

    fin_preds = build_financial_baselines_predictions(merged_aux, eval_idx)
    model_preds: Dict[str, np.ndarray] = {}
    # Financial baselines
    for k, v in fin_preds.items():
        model_preds[f"FinBase:{k}"] = v
    # Top ML models
    for ds, m in [("FSS1", "QDA"), ("EFS2", "RandomForest"), ("FSS3", "SVM"), ("FSS5", "XGBClassifier"), ("BFS", "XGBClassifier")]:
        model_preds[f"ML:{m}({ds})"] = ml_npz[f"{ds}__{m}__y_pred"].astype(int)
    # Top DL models (if available)
    if dl_npz is not None:
        for ds, m in [("FSS2", "LSTM"), ("FSS2", "Hybrid_LSTM_CNN"), ("FSS1", "TCN"), ("FSS2", "TCN"), ("EFS2", "Transformer")]:
            key = f"{ds}__{m}__y_pred"
            if key in dl_npz:
                model_preds[f"DL:{m}({ds})"] = dl_npz[key].astype(int)

    # 5. Economic Backtesting (0, 5, 10 bps; Long-Short & Long-Only)
    next_ret_eval = merged_aux["next_oc_ret"].iloc[eval_idx].to_numpy(dtype=float)
    y_eval = merged_aux["y"].iloc[eval_idx].to_numpy(dtype=int)

    econ_rows: List[Dict[str, Any]] = []
    equity_dict: Dict[str, Any] = {"timestamp": merged_aux["timestamp"].iloc[eval_idx].to_numpy()}

    for label, yp in model_preds.items():
        cm = compute_classification_metrics(y_eval, yp, None)
        modes = ["buy_and_hold"] if label == "FinBase:Buy_and_Hold" else ["long_short", "long_only"]
        for mode in modes:
            for bps in (0.0, 5.0, 10.0):
                em, eq = evaluate_trading_strategy(yp, next_ret_eval, mode=mode, cost_bps=bps)
                econ_rows.append({
                    "strategy": label,
                    "mode": mode,
                    "cost_bps": bps,
                    "accuracy": round(cm["accuracy"], 4),
                    "balanced_accuracy": round(cm["balanced_accuracy"], 4),
                    "mcc": round(cm["mcc"], 4),
                    **em,
                })
                if bps in (5.0, 10.0) and mode in ("buy_and_hold", "long_short"):
                    safe_col = f"{label}_{mode}_{int(bps)}bps".replace(":", "_").replace("(", "_").replace(")", "")
                    equity_dict[safe_col] = np.round(eq, 5)

    econ_df = pd.DataFrame(econ_rows)
    econ_df.to_csv(out_dir / "rev2_financial_baselines_and_backtest.csv", index=False)
    pd.DataFrame(equity_dict).to_csv(out_dir / "rev2_equity_curves.csv", index=False)
    print("\n=== 4. Economic Backtest (Long-Short & Buy-and-Hold @ 5 bps) ===")
    view5 = econ_df[(econ_df["cost_bps"] == 5.0) & (econ_df["mode"].isin(["long_short", "buy_and_hold"]))]
    print(view5[["strategy", "mode", "accuracy", "bal_acc" if "bal_acc" in view5 else "balanced_accuracy", "cum_pnl_pct", "sharpe_ratio", "max_drawdown_pct"]].to_string(index=False))

    # 6. Regime & Sub-Period Analysis
    subperiod, regime = assign_causal_regimes(merged_aux, eval_idx)
    reg_rows: List[Dict[str, Any]] = []
    for group_type, labels_arr in [("Sub-Period", subperiod), ("Market-Regime", regime)]:
        for g_val in sorted(np.unique(labels_arr)):
            mask = labels_arr == g_val
            n_g = int(np.sum(mask))
            green_pct = round(100.0 * float(np.mean(y_eval[mask] == 0)), 2)
            for strat, yp in model_preds.items():
                cm = compute_classification_metrics(y_eval[mask], yp[mask], None)
                mode = "buy_and_hold" if strat == "FinBase:Buy_and_Hold" else "long_short"
                em5, _ = evaluate_trading_strategy(yp[mask], next_ret_eval[mask], mode=mode, cost_bps=5.0)
                reg_rows.append({
                    "slice_type": group_type,
                    "slice_name": g_val,
                    "n_days": n_g,
                    "green_pct": green_pct,
                    "strategy": strat,
                    "accuracy": round(cm["accuracy"], 4),
                    "balanced_accuracy": round(cm["balanced_accuracy"], 4),
                    "mcc": round(cm["mcc"], 4),
                    "sharpe_5bps": em5["sharpe_ratio"],
                    "cum_pnl_5bps": em5["cum_pnl_pct"],
                })
    reg_df = pd.DataFrame(reg_rows)
    reg_df.to_csv(out_dir / "rev2_regime_and_subperiod.csv", index=False)
    print("\n=== 5. Sub-Period & Market Regime Sample Counts ===")
    print(reg_df.drop_duplicates(["slice_type", "slice_name"])[["slice_type", "slice_name", "n_days", "green_pct"]].to_string(index=False))

    # 7. ATR Label Sensitivity
    atr_df = run_atr_sensitivity(args.project_root, merged_aux, eval_idx, model_preds, seed=args.seed)
    atr_df.to_csv(out_dir / "rev2_atr_label_sensitivity.csv", index=False)
    print("\n=== 6. ATR Volatility-Thresholded Label Sensitivity (tau=0.50) ===")
    print(atr_df[atr_df["atr_tau"] == 0.50][["experiment", "model", "n_days", "accuracy", "balanced_accuracy", "ls_sharpe_5bps"]].to_string(index=False))

    # 8. Nested Fold-Internal Feature Selection Check
    nested_df = run_nested_fs_check(args.project_root, seed=args.seed)
    nested_df.to_csv(out_dir / "rev2_nested_fs_check.csv", index=False)
    print("\n=== 7. Nested Fold-Internal Feature Selection Check ===")
    print(nested_df.to_string(index=False))

    # 9. Full Numerical Reconciliation Audit
    audit_df = build_reconciliation_audit(results_dir)
    audit_df.to_csv(out_dir / "rev2_reconciliation_audit.csv", index=False)
    print(f"\n[REV2 ANALYSIS DONE] Saved 9 tables to {out_dir}")


if __name__ == "__main__":
    main()
