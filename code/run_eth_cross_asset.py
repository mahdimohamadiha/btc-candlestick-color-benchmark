"""Revision 2 Cross-Asset Validation on Ethereum (ETH-USD).

Downloads daily ETH-USD OHLCV data (with multi-source fallback: Binance public API ->
yfinance -> CryptoCompare), applies the exact same strictly causal 28-feature Ichimoku
engineering pipeline, verifies future-perturbation invariance (max |Delta x| = 0.0),
and evaluates classical ML, PyTorch DL (2x T4 parallel), financial baselines (Buy-and-Hold,
TSMOM, Short-Term Reversal), economic backtesting (0, 5, 10 bps), and Wilson/Binomial
statistical significance under 5-fold expanding-window walk-forward validation.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from scipy import stats
from statsmodels.stats.multitest import multipletests

from build_datasets import ALL_28_FEATURES, DATASET_SPECS, compute_causal_features_and_target
from run_dl import DL_MODELS, train_and_evaluate_fold
from run_ml import ML_MODELS, fit_predict_ml
from run_rev2_analysis import evaluate_trading_strategy
from splits import get_walk_forward_folds
from utils import compute_classification_metrics, set_global_seed, wilson_ci


ETH_ML_DATASETS = ["BFS", "EFS1", "EFS2", "FSS1", "FSS2", "FSS5"]
ETH_DL_DATASETS = ["BFS", "EFS2", "FSS1", "FSS2"]


def download_eth_daily_ohlcv(raw_out_path: Path) -> pd.DataFrame:
    """Fetch daily ETH-USD OHLCV (2017-08-17 to 2023-09-20) with resilient fallbacks."""
    if raw_out_path.exists():
        print(f"[ETH DATA] Loading cached {raw_out_path}")
        return pd.read_csv(raw_out_path)

    # Source 1: Binance public spot klines API (ETHUSDT 1d, 2017-08-17 .. 2023-09-20)
    try:
        print("[ETH DATA] Attempting Binance public klines API (ETHUSDT 1d)...")
        start_ms = int(pd.Timestamp("2017-08-17", tz="UTC").timestamp() * 1000)
        end_ms = int(pd.Timestamp("2023-09-20", tz="UTC").timestamp() * 1000)
        all_rows = []
        cur = start_ms
        headers = {"User-Agent": "Mozilla/5.0"}
        while cur < end_ms:
            url = (
                f"https://api.binance.com/api/v3/klines?symbol=ETHUSDT&interval=1d"
                f"&startTime={cur}&endTime={end_ms}&limit=1000"
            )
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            if not data:
                break
            all_rows.extend(data)
            cur = int(data[-1][0]) + 86_400_000
            if len(data) < 1000:
                break
        if len(all_rows) > 1500:
            df = pd.DataFrame({
                "timestamp": pd.to_datetime([r[0] for r in all_rows], unit="ms", utc=True).strftime("%Y-%m-%d"),
                "Open": [float(r[1]) for r in all_rows],
                "High": [float(r[2]) for r in all_rows],
                "Low": [float(r[3]) for r in all_rows],
                "Close": [float(r[4]) for r in all_rows],
                "Vol.": [float(r[5]) for r in all_rows],
            })
            df = df.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
            raw_out_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(raw_out_path, index=False)
            print(f"[ETH DATA] Downloaded {len(df)} daily rows from Binance ({df['timestamp'].iloc[0]}..{df['timestamp'].iloc[-1]})")
            return df
    except Exception as e:
        print(f"[ETH DATA] Binance failed ({e}); trying yfinance...")

    # Source 2: yfinance ETH-USD
    try:
        import yfinance as yf

        tk = yf.download("ETH-USD", start="2017-11-09", end="2023-09-21", interval="1d", progress=False, auto_adjust=False)
        if isinstance(tk.columns, pd.MultiIndex):
            tk.columns = tk.columns.get_level_values(0)
        tk = tk.reset_index()
        date_col = "Date" if "Date" in tk.columns else tk.columns[0]
        df = pd.DataFrame({
            "timestamp": pd.to_datetime(tk[date_col]).dt.strftime("%Y-%m-%d"),
            "Open": tk["Open"].astype(float),
            "High": tk["High"].astype(float),
            "Low": tk["Low"].astype(float),
            "Close": tk["Close"].astype(float),
            "Vol.": tk["Volume"].astype(float),
        }).dropna().drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
        if len(df) > 1500:
            raw_out_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(raw_out_path, index=False)
            print(f"[ETH DATA] Downloaded {len(df)} daily rows from yfinance ({df['timestamp'].iloc[0]}..{df['timestamp'].iloc[-1]})")
            return df
    except Exception as e:
        print(f"[ETH DATA] yfinance failed ({e}); trying CryptoCompare...")

    # Source 3: CryptoCompare public histoday API
    url = "https://min-api.cryptocompare.com/data/v2/histoday?fsym=ETH&tsym=USD&limit=2000&toTs=1695254400"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    items = payload["Data"]["Data"]
    df = pd.DataFrame({
        "timestamp": pd.to_datetime([r["time"] for r in items], unit="s", utc=True).strftime("%Y-%m-%d"),
        "Open": [float(r["open"]) for r in items],
        "High": [float(r["high"]) for r in items],
        "Low": [float(r["low"]) for r in items],
        "Close": [float(r["close"]) for r in items],
        "Vol.": [float(r["volumefrom"]) for r in items],
    })
    df = df[df["Close"] > 0].drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
    raw_out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(raw_out_path, index=False)
    print(f"[ETH DATA] Downloaded {len(df)} daily rows from CryptoCompare ({df['timestamp'].iloc[0]}..{df['timestamp'].iloc[-1]})")
    return df


def verify_eth_causality(df_raw: pd.DataFrame) -> float:
    """Future-perturbation invariance check on ETH-USD (assert max |Delta x| == 0.0)."""
    df_orig = compute_causal_features_and_target(df_raw)
    t0 = len(df_raw) // 2
    df_pert_raw = df_raw.copy()
    rng = np.random.default_rng(123)
    for col in ["Close", "Open", "High", "Low", "Vol."]:
        df_pert_raw.loc[t0 + 1 :, col] = df_pert_raw.loc[t0 + 1 :, col] * rng.uniform(0.5, 2.0, size=len(df_raw) - t0 - 1)
    df_pert = compute_causal_features_and_target(df_pert_raw)

    cutoff_ts = df_raw["timestamp"].iloc[t0]
    o_pre = df_orig[df_orig["timestamp"] <= cutoff_ts][ALL_28_FEATURES].to_numpy(dtype=float)
    p_pre = df_pert[df_pert["timestamp"] <= cutoff_ts][ALL_28_FEATURES].to_numpy(dtype=float)
    max_diff = float(np.max(np.abs(o_pre - p_pre)))
    assert max_diff == 0.0, f"ETH causality violation! max_diff={max_diff}"
    print(f"[ETH CAUSALITY PASS] Future perturbation invariance verified: max |Delta x| = {max_diff}")
    return max_diff


def _eth_dl_worker(
    gpu_id: int | None,
    cpu_threads: int,
    df_clean_path: str,
    datasets_subset: List[str],
    models: List[str],
    seq_len: int,
    max_epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, np.ndarray]]:
    torch.set_num_threads(max(1, cpu_threads))
    device = torch.device(f"cuda:{gpu_id}") if gpu_id is not None else torch.device("cpu")
    if gpu_id is not None:
        torch.cuda.set_device(gpu_id)

    df_full = pd.read_csv(df_clean_path)
    y = df_full["y"].to_numpy(dtype=int)
    folds = get_walk_forward_folds(len(y), n_folds=5)

    rows: List[Dict[str, Any]] = []
    preds: Dict[str, np.ndarray] = {}

    for ds_name in datasets_subset:
        feat_cols = DATASET_SPECS[ds_name]
        X = df_full[feat_cols].to_numpy(dtype=float)
        for model_name in models:
            f_yt, f_yp, f_ypr = [], [], []
            for f in folds:
                yt, yp, ypr, _, elapsed = train_and_evaluate_fold(
                    model_name=model_name,
                    X_raw=X,
                    y_raw=y,
                    train_idx=f.train_idx,
                    val_idx=f.val_idx,
                    test_idx=f.test_idx,
                    seq_len=seq_len,
                    loss_name="weighted_bce",
                    max_epochs=max_epochs,
                    batch_size=batch_size,
                    lr=lr,
                    seed=seed + f.fold_id,
                    device=device,
                )
                cm = compute_classification_metrics(yt, yp, ypr)
                rows.append({"asset": "ETH-USD", "dataset": ds_name, "model": model_name, "fold": f.fold_id, "n_test": int(len(yt)), "time_sec": round(elapsed, 3), **cm})
                f_yt.append(yt)
                f_yp.append(yp)
                f_ypr.append(ypr)
            preds[f"{ds_name}__y_true"] = np.concatenate(f_yt)
            preds[f"{ds_name}__{model_name}__y_pred"] = np.concatenate(f_yp)
            preds[f"{ds_name}__{model_name}__y_prob"] = np.concatenate(f_ypr)
            ba = np.mean([r["balanced_accuracy"] for r in rows[-5:]])
            print(f"[ETH DL {device}] {ds_name:4s} | {model_name:15s} | BalAcc={ba:.4f}", flush=True)
    return rows, preds


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Revision 2 Cross-Asset Validation on ETH-USD.")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--seq-len", type=int, default=30)
    parser.add_argument("--max-epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_global_seed(args.seed)
    out_dir = args.project_root / "results" / "rev2"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_eth_path = args.project_root / "data" / "raw" / "ETH-USD_daily.csv"
    clean_eth_path = args.project_root / "data" / "processed" / "eth_dataset_EFS2.csv"

    # 1. Download & build strictly causal ETH-USD dataset
    df_raw = download_eth_daily_ohlcv(raw_eth_path)
    verify_eth_causality(df_raw)
    df_clean = compute_causal_features_and_target(df_raw)
    clean_eth_path.parent.mkdir(parents=True, exist_ok=True)
    df_clean.to_csv(clean_eth_path, index=False)

    y_all = df_clean["y"].to_numpy(dtype=int)
    folds = get_walk_forward_folds(len(y_all), n_folds=5)
    eval_idx = np.concatenate([f.test_idx for f in folds])
    n_eval = len(eval_idx)
    print(f"[ETH CLEAN] N={len(df_clean)} ({df_clean['timestamp'].iloc[0]}..{df_clean['timestamp'].iloc[-1]}) | "
          f"Red={(y_all==1).mean():.2%} Green={(y_all==0).mean():.2%} | Walk-forward n_eval={n_eval}")

    # Next-day open-to-close returns aligned with df_clean
    close_r = df_raw["Close"].astype(float)
    open_r = df_raw["Open"].astype(float)
    aux_eth = pd.DataFrame({
        "timestamp": df_raw["timestamp"],
        "next_oc_ret": (close_r.shift(-1) - open_r.shift(-1)) / open_r.shift(-1),
        "ret_1d_oc": (close_r - open_r) / open_r,
        "ret_5d_cc": close_r / close_r.shift(5) - 1.0,
        "ret_30d_cc": close_r / close_r.shift(30) - 1.0,
        "ret_365d_cc": close_r / close_r.shift(365) - 1.0,
    })
    merged_eth = df_clean[["timestamp", "y"]].merge(aux_eth, on="timestamp", how="left")
    next_ret_eval = merged_eth["next_oc_ret"].iloc[eval_idx].to_numpy(dtype=float)
    y_eval = y_all[eval_idx]

    # 2. ML Benchmark on ETH-USD
    ml_rows: List[Dict[str, Any]] = []
    ml_preds: Dict[str, np.ndarray] = {}
    for ds_name in ETH_ML_DATASETS:
        X = df_clean[DATASET_SPECS[ds_name]].to_numpy(dtype=float)
        for m_name in ML_MODELS:
            f_yp, f_ypr = [], []
            for f in folds:
                tr_full = np.concatenate([f.train_idx, f.val_idx])
                yp, ypr, elapsed = fit_predict_ml(m_name, X[tr_full], y_all[tr_full], X[f.test_idx], seed=args.seed + f.fold_id)
                cm = compute_classification_metrics(y_all[f.test_idx], yp, ypr)
                ml_rows.append({"asset": "ETH-USD", "dataset": ds_name, "model": m_name, "fold": f.fold_id, "n_test": int(len(f.test_idx)), "time_sec": round(elapsed, 4), **cm})
                f_yp.append(yp)
                f_ypr.append(ypr if ypr is not None else np.full(len(yp), np.nan))
            ml_preds[f"ML:{m_name}({ds_name})"] = np.concatenate(f_yp)
    ml_df = pd.DataFrame(ml_rows)
    ml_df.to_csv(out_dir / "eth_ml_walkforward_folds.csv", index=False)
    metric_cols = ["accuracy", "balanced_accuracy", "roc_auc", "pr_auc", "mcc", "f1"]
    ml_sum = ml_df.groupby(["dataset", "model"], sort=False)[metric_cols].agg(["mean", "std"]).reset_index()
    ml_sum.columns = ["_".join(c).rstrip("_") for c in ml_sum.columns]
    ml_sum.to_csv(out_dir / "eth_ml_walkforward_summary.csv", index=False)

    # 3. DL Benchmark on ETH-USD (2x T4 parallel)
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    total_cpus = os.cpu_count() or 4
    dl_rows: List[Dict[str, Any]] = []
    dl_pred_store: Dict[str, np.ndarray] = {}
    if n_gpus >= 2 and len(ETH_DL_DATASETS) >= 2:
        n_workers = min(n_gpus, len(ETH_DL_DATASETS))
        cpu_per_gpu = max(1, total_cpus // n_workers)
        shards = [ETH_DL_DATASETS[i::n_workers] for i in range(n_workers)]
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
            futures = [
                ex.submit(_eth_dl_worker, gpu_id, cpu_per_gpu, str(clean_eth_path), shards[gpu_id], DL_MODELS, args.seq_len, args.max_epochs, args.batch_size, args.lr, args.seed)
                for gpu_id in range(n_workers)
            ]
            for fut in as_completed(futures):
                r_p, p_p = fut.result()
                dl_rows.extend(r_p)
                dl_pred_store.update(p_p)
    else:
        dl_rows, dl_pred_store = _eth_dl_worker(0 if n_gpus >= 1 else None, total_cpus, str(clean_eth_path), ETH_DL_DATASETS, DL_MODELS, args.seq_len, args.max_epochs, args.batch_size, args.lr, args.seed)

    dl_df = pd.DataFrame(dl_rows)
    dl_df.to_csv(out_dir / "eth_dl_walkforward_folds.csv", index=False)
    dl_sum = dl_df.groupby(["dataset", "model"], sort=False)[metric_cols].agg(["mean", "std"]).reset_index()
    dl_sum.columns = ["_".join(c).rstrip("_") for c in dl_sum.columns]
    dl_sum.to_csv(out_dir / "eth_dl_walkforward_summary.csv", index=False)

    # 4. Financial Baselines + Economic Backtest + Statistical Significance on ETH-USD
    sub_e = merged_eth.iloc[eval_idx]
    eth_strats: Dict[str, np.ndarray] = {
        "FinBase:Buy_and_Hold": np.zeros(n_eval, dtype=int),
        "FinBase:TSMOM_30d": (sub_e["ret_30d_cc"].to_numpy() < 0).astype(int),
        "FinBase:TSMOM_365d": (sub_e["ret_365d_cc"].fillna(0.0).to_numpy() < 0).astype(int),
        "FinBase:ShortTerm_Reversal_1d": (sub_e["ret_1d_oc"].to_numpy() >= 0).astype(int),
        "FinBase:ShortTerm_Reversal_5d": (sub_e["ret_5d_cc"].to_numpy() >= 0).astype(int),
    }
    # Add top 3 ML and top 3 DL on ETH
    for _, r in ml_sum.sort_values("balanced_accuracy_mean", ascending=False).head(3).iterrows():
        key = f"ML:{r['model']}({r['dataset']})"
        eth_strats[key] = ml_preds[key]
    for _, r in dl_sum.sort_values("balanced_accuracy_mean", ascending=False).head(3).iterrows():
        ds, m = str(r["dataset"]), str(r["model"])
        eth_strats[f"DL:{m}({ds})"] = dl_pred_store[f"{ds}__{m}__y_pred"].astype(int)

    maj_rate = max(float(np.mean(y_eval == 0)), float(np.mean(y_eval == 1)))
    econ_rows = []
    for label, yp in eth_strats.items():
        cm = compute_classification_metrics(y_eval, yp, None)
        n_corr = int(np.sum(yp == y_eval))
        w_lo, w_hi = wilson_ci(n_corr, n_eval)
        p05 = float(stats.binomtest(n_corr, n_eval, p=0.5, alternative="greater").pvalue)
        pmaj = float(stats.binomtest(n_corr, n_eval, p=maj_rate, alternative="greater").pvalue)
        modes = ["buy_and_hold"] if label == "FinBase:Buy_and_Hold" else ["long_short", "long_only"]
        for mode in modes:
            for bps in (0.0, 5.0, 10.0):
                em, _ = evaluate_trading_strategy(yp, next_ret_eval, mode=mode, cost_bps=bps)
                econ_rows.append({
                    "asset": "ETH-USD",
                    "strategy": label,
                    "mode": mode,
                    "cost_bps": bps,
                    "n_eval": n_eval,
                    "accuracy": round(cm["accuracy"], 4),
                    "balanced_accuracy": round(cm["balanced_accuracy"], 4),
                    "mcc": round(cm["mcc"], 4),
                    "wilson_95_lo": round(w_lo, 4),
                    "wilson_95_hi": round(w_hi, 4),
                    "p_vs_0.5": p05,
                    "p_vs_maj": pmaj,
                    **em,
                })

    econ_df = pd.DataFrame(econ_rows)
    econ_df.to_csv(out_dir / "eth_economic_and_stats_summary.csv", index=False)

    print("\n=== ETH-USD Top 5 ML (Walk-Forward) ===")
    print(ml_sum.sort_values("balanced_accuracy_mean", ascending=False).head(5)[["dataset", "model", "accuracy_mean", "balanced_accuracy_mean", "roc_auc_mean"]].to_string(index=False))
    print("\n=== ETH-USD Top 5 DL (Walk-Forward) ===")
    print(dl_sum.sort_values("balanced_accuracy_mean", ascending=False).head(5)[["dataset", "model", "accuracy_mean", "balanced_accuracy_mean", "roc_auc_mean"]].to_string(index=False))
    print("\n=== ETH-USD Economic Backtest @ 5 bps (Long-Short & Buy-and-Hold) ===")
    v5 = econ_df[(econ_df["cost_bps"] == 5.0) & (econ_df["mode"].isin(["long_short", "buy_and_hold"]))]
    print(v5[["strategy", "accuracy", "balanced_accuracy", "cum_pnl_pct", "sharpe_ratio", "max_drawdown_pct"]].to_string(index=False))


if __name__ == "__main__":
    main()
