"""Steps 5.2, 6.2, 7, 8: PyTorch leakage-free DL benchmark & loss ablation across all 8 datasets.

Hardware-optimized for Kaggle 2x T4 GPUs + 4 CPU workers:
  - Automatically detects multi-GPU (e.g. 2x T4) and runs task-level parallel workers
    (GPU 0 + 2 CPU threads, GPU 1 + 2 CPU threads), splitting datasets evenly across GPUs
    for ~2x speedup with zero DDP sync overhead and 100% deterministic reproducibility.
  - Pre-stages compact fold tensors directly on GPU (eliminates CPU->GPU DataLoader bottleneck).
  - Strictly causal sliding windows (seq_len=30), fold-internal StandardScaler, AMP, and
    torch.cuda.empty_cache().
"""

from __future__ import annotations

import argparse
import copy
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from models_dl import build_dl_model, build_loss_fn
from splits import get_walk_forward_folds
from utils import compute_classification_metrics, save_env_json, set_global_seed

DATASETS: List[str] = ["BFS", "EFS1", "EFS2", "FSS1", "FSS2", "FSS3", "FSS4", "FSS5"]
DL_MODELS: List[str] = ["LSTM", "CNN", "Hybrid_LSTM_CNN", "Transformer", "TCN"]


def make_causal_windows(
    X_scaled: np.ndarray,
    y: np.ndarray,
    indices: np.ndarray,
    seq_len: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build strictly causal windows ending at each target index t in `indices`."""
    valid_idx = indices[indices >= (seq_len - 1)]
    X_win = np.stack([X_scaled[t - seq_len + 1 : t + 1] for t in valid_idx], axis=0).astype(np.float32)
    y_win = y[valid_idx].astype(np.float32)
    return X_win, y_win


def train_and_evaluate_fold(
    model_name: str,
    X_raw: np.ndarray,
    y_raw: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    seq_len: int = 30,
    loss_name: str = "weighted_bce",
    focal_alpha: float = 0.5,
    max_epochs: int = 200,
    batch_size: int = 64,
    lr: float = 1e-3,
    es_patience: int = 15,
    lr_patience: int = 10,
    seed: int = 42,
    device: torch.device | None = None,
    shuffle_train_labels: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Train one PyTorch DL model on one strictly chronological fold with zero leakage."""
    set_global_seed(seed)
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    t0 = time.perf_counter()

    # Fit StandardScaler STRICTLY on train_idx
    scaler = StandardScaler()
    scaler.fit(X_raw[train_idx])
    X_scaled = scaler.transform(X_raw)

    X_tr, y_tr = make_causal_windows(X_scaled, y_raw, train_idx, seq_len)
    X_va, y_va = make_causal_windows(X_scaled, y_raw, val_idx, seq_len)
    X_te, y_te = make_causal_windows(X_scaled, y_raw, test_idx, seq_len)

    if shuffle_train_labels:
        rng = np.random.default_rng(seed + 999)
        y_tr = rng.permutation(y_tr)

    # Pre-stage compact tensors directly on target device (zero DataLoader IPC overhead)
    X_tr_t = torch.from_numpy(X_tr).to(device)
    y_tr_t = torch.from_numpy(y_tr).to(device)
    X_va_t = torch.from_numpy(X_va).to(device)
    y_va_t = torch.from_numpy(y_va).to(device)
    X_te_t = torch.from_numpy(X_te).to(device)

    model = build_dl_model(model_name, in_features=X_raw.shape[1]).to(device)
    n_pos = int(np.sum(y_tr > 0.5))
    n_neg = int(len(y_tr) - n_pos)
    criterion = build_loss_fn(loss_name, n_pos=n_pos, n_neg=n_neg, focal_alpha=focal_alpha)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=lr_patience
    )
    use_amp = device.type == "cuda"
    grad_scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    n_tr = len(X_tr_t)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    for _epoch in range(max_epochs):
        model.train()
        perm = torch.randperm(n_tr, generator=gen, device=device)
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            xb, yb = X_tr_t[idx], y_tr_t[idx]
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(xb)
                loss = criterion(logits, yb)
            grad_scaler.scale(loss).backward()
            grad_scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            grad_scaler.step(optimizer)
            grad_scaler.update()

        model.eval()
        with torch.no_grad():
            with torch.amp.autocast("cuda", enabled=use_amp):
                val_logits = model(X_va_t)
                mean_val_loss = float(criterion(val_logits, y_va_t).item())
        scheduler.step(mean_val_loss)

        if mean_val_loss < best_val_loss - 1e-5:
            best_val_loss = mean_val_loss
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= es_patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        with torch.amp.autocast("cuda", enabled=use_amp):
            test_logits = model(X_te_t)
        y_prob = torch.sigmoid(test_logits).float().cpu().numpy()

    y_pred = (y_prob >= 0.5).astype(int)
    y_true = y_te.astype(int)
    elapsed = time.perf_counter() - t0

    del model, optimizer, scheduler, X_tr_t, y_tr_t, X_va_t, y_va_t, X_te_t
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return y_true, y_pred, y_prob, best_val_loss, elapsed


def tune_focal_alpha_on_val(
    model_name: str,
    X_raw: np.ndarray,
    y_raw: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    seq_len: int,
    loss_name: str,
    seed: int,
    device: torch.device,
    candidates: Tuple[float, ...] = (0.35, 0.50, 0.65),
) -> float:
    """Select focal alpha_t strictly on validation fold (never touches test fold)."""
    best_alpha = 0.50
    best_bal_acc = -1.0
    for alpha in candidates:
        y_true_v, y_pred_v, _, _, _ = train_and_evaluate_fold(
            model_name=model_name,
            X_raw=X_raw,
            y_raw=y_raw,
            train_idx=train_idx,
            val_idx=val_idx,
            test_idx=val_idx,
            seq_len=seq_len,
            loss_name=loss_name,
            focal_alpha=alpha,
            max_epochs=60,
            es_patience=10,
            lr_patience=5,
            seed=seed,
            device=device,
        )
        m = compute_classification_metrics(y_true_v, y_pred_v, None)
        if m["balanced_accuracy"] > best_bal_acc:
            best_bal_acc = m["balanced_accuracy"]
            best_alpha = alpha
    return best_alpha


def _gpu_worker_main_benchmark(
    gpu_id: int | None,
    cpu_threads: int,
    project_root_str: str,
    datasets_subset: List[str],
    models: List[str],
    seq_len: int,
    main_loss: str,
    max_epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, np.ndarray]]:
    """Dedicated worker assigned to one GPU (with 2 CPU threads on Kaggle 2x T4)."""
    torch.set_num_threads(max(1, cpu_threads))
    device = torch.device(f"cuda:{gpu_id}") if gpu_id is not None else torch.device("cpu")
    if gpu_id is not None:
        torch.cuda.set_device(gpu_id)

    project_root = Path(project_root_str)
    wf_rows: List[Dict[str, Any]] = []
    pred_store: Dict[str, np.ndarray] = {}

    for ds_name in datasets_subset:
        df = pd.read_csv(project_root / "data" / "processed" / f"dataset_{ds_name}.csv")
        feat_cols = [c for c in df.columns if c not in ("timestamp", "y")]
        X = df[feat_cols].to_numpy(dtype=float)
        y = df["y"].to_numpy(dtype=int)
        folds = get_walk_forward_folds(len(y), n_folds=5)

        for model_name in models:
            fold_y_trues, fold_y_preds, fold_y_probs = [], [], []
            for fold in folds:
                y_true, y_pred, y_prob, _, elapsed = train_and_evaluate_fold(
                    model_name=model_name,
                    X_raw=X,
                    y_raw=y,
                    train_idx=fold.train_idx,
                    val_idx=fold.val_idx,
                    test_idx=fold.test_idx,
                    seq_len=seq_len,
                    loss_name=main_loss,
                    max_epochs=max_epochs,
                    batch_size=batch_size,
                    lr=lr,
                    seed=seed + fold.fold_id,
                    device=device,
                )
                metrics = compute_classification_metrics(y_true, y_pred, y_prob)
                wf_rows.append({
                    "dataset": ds_name,
                    "model": model_name,
                    "loss": main_loss,
                    "fold": fold.fold_id,
                    "n_test": int(len(y_true)),
                    "time_sec": round(elapsed, 3),
                    **metrics,
                })
                fold_y_trues.append(y_true)
                fold_y_preds.append(y_pred)
                fold_y_probs.append(y_prob)

            pred_store[f"{ds_name}__y_true"] = np.concatenate(fold_y_trues)
            pred_store[f"{ds_name}__{model_name}__y_pred"] = np.concatenate(fold_y_preds)
            pred_store[f"{ds_name}__{model_name}__y_prob"] = np.concatenate(fold_y_probs)
            mean_ba = np.mean([r["balanced_accuracy"] for r in wf_rows[-5:]])
            print(f"[DL {device}] {ds_name:4s} | {model_name:15s} | BalAcc(5-fold)={mean_ba:.4f}", flush=True)

    return wf_rows, pred_store


def _gpu_worker_ablation(
    gpu_id: int | None,
    cpu_threads: int,
    project_root_str: str,
    datasets_subset: List[str],
    best_dl_model: str,
    seq_len: int,
    max_epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
) -> List[Dict[str, Any]]:
    """Dedicated GPU worker for Step 5.2 loss ablation."""
    torch.set_num_threads(max(1, cpu_threads))
    device = torch.device(f"cuda:{gpu_id}") if gpu_id is not None else torch.device("cpu")
    if gpu_id is not None:
        torch.cuda.set_device(gpu_id)

    project_root = Path(project_root_str)
    ablation_rows: List[Dict[str, Any]] = []

    for ds_name in datasets_subset:
        df = pd.read_csv(project_root / "data" / "processed" / f"dataset_{ds_name}.csv")
        feat_cols = [c for c in df.columns if c not in ("timestamp", "y")]
        X = df[feat_cols].to_numpy(dtype=float)
        y = df["y"].to_numpy(dtype=int)
        folds = get_walk_forward_folds(len(y), n_folds=5)

        for loss_name in ["bce", "weighted_bce", "focal_1.5", "focal_2.0"]:
            tuned_alpha = 0.50
            if loss_name.startswith("focal"):
                tuned_alpha = tune_focal_alpha_on_val(
                    model_name=best_dl_model,
                    X_raw=X,
                    y_raw=y,
                    train_idx=folds[0].train_idx,
                    val_idx=folds[0].val_idx,
                    seq_len=seq_len,
                    loss_name=loss_name,
                    seed=seed,
                    device=device,
                )
            for fold in folds:
                y_true, y_pred, y_prob, _, elapsed = train_and_evaluate_fold(
                    model_name=best_dl_model,
                    X_raw=X,
                    y_raw=y,
                    train_idx=fold.train_idx,
                    val_idx=fold.val_idx,
                    test_idx=fold.test_idx,
                    seq_len=seq_len,
                    loss_name=loss_name,
                    focal_alpha=tuned_alpha,
                    max_epochs=max_epochs,
                    batch_size=batch_size,
                    lr=lr,
                    seed=seed + fold.fold_id,
                    device=device,
                )
                metrics = compute_classification_metrics(y_true, y_pred, y_prob)
                ablation_rows.append({
                    "dataset": ds_name,
                    "model": best_dl_model,
                    "loss": loss_name,
                    "focal_alpha": tuned_alpha if loss_name.startswith("focal") else np.nan,
                    "fold": fold.fold_id,
                    "time_sec": round(elapsed, 3),
                    **metrics,
                })
        print(f"[ABLATION {device}] {ds_name} | {best_dl_model} done", flush=True)

    return ablation_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PyTorch leakage-free DL benchmark & loss ablation.")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--seq-len", type=int, default=30)
    parser.add_argument("--max-epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument("--models", nargs="+", default=DL_MODELS)
    parser.add_argument("--main-loss", type=str, default="weighted_bce")
    parser.add_argument("--ablation-datasets", nargs="+", default=["EFS2", "FSS1", "FSS3"])
    args = parser.parse_args()

    set_global_seed(args.seed)
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    total_cpus = os.cpu_count() or 4

    results_dir = args.project_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    save_env_json(
        args.project_root / "env.json",
        raw_csv_path=args.project_root / "data" / "raw" / "Bitcoin-Color 4200-EFS2-24h.csv",
    )

    wf_rows: List[Dict[str, Any]] = []
    pred_store: Dict[str, np.ndarray] = {}

    if n_gpus >= 2 and len(args.datasets) >= 2:
        n_workers = min(n_gpus, len(args.datasets))
        cpu_per_gpu = max(1, total_cpus // n_workers)  # 2 CPU workers per GPU on Kaggle (4 CPUs / 2 GPUs)
        shards = [args.datasets[i::n_workers] for i in range(n_workers)]
        print(f"[DL] Multi-GPU parallel mode: {n_workers} GPUs x {cpu_per_gpu} CPU threads/GPU | shards={shards}")
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
            futures = [
                ex.submit(
                    _gpu_worker_main_benchmark,
                    gpu_id,
                    cpu_per_gpu,
                    str(args.project_root),
                    shards[gpu_id],
                    args.models,
                    args.seq_len,
                    args.main_loss,
                    args.max_epochs,
                    args.batch_size,
                    args.lr,
                    args.seed,
                )
                for gpu_id in range(n_workers)
            ]
            for fut in as_completed(futures):
                rows_part, preds_part = fut.result()
                wf_rows.extend(rows_part)
                pred_store.update(preds_part)
    else:
        gpu_id = 0 if n_gpus >= 1 else None
        print(f"[DL] Single-device mode: gpu_id={gpu_id} | cpu_threads={total_cpus}")
        wf_rows, pred_store = _gpu_worker_main_benchmark(
            gpu_id,
            total_cpus,
            str(args.project_root),
            args.datasets,
            args.models,
            args.seq_len,
            args.main_loss,
            args.max_epochs,
            args.batch_size,
            args.lr,
            args.seed,
        )

    # Sort canonically by dataset, model, fold
    ds_order = {d: i for i, d in enumerate(args.datasets)}
    m_order = {m: i for i, m in enumerate(args.models)}
    wf_df = pd.DataFrame(wf_rows)
    wf_df["_ds_o"] = wf_df["dataset"].map(ds_order)
    wf_df["_m_o"] = wf_df["model"].map(m_order)
    wf_df = wf_df.sort_values(["_ds_o", "_m_o", "fold"]).drop(columns=["_ds_o", "_m_o"]).reset_index(drop=True)
    wf_df.to_csv(results_dir / "dl_walkforward_folds.csv", index=False)

    metric_cols = ["accuracy", "balanced_accuracy", "roc_auc", "pr_auc", "mcc", "f1", "time_sec"]
    agg = wf_df.groupby(["dataset", "model"], sort=False)[metric_cols].agg(["mean", "std"]).reset_index()
    agg.columns = ["_".join(c).rstrip("_") for c in agg.columns]
    agg.to_csv(results_dir / "dl_walkforward_summary.csv", index=False)
    np.savez_compressed(results_dir / "dl_walkforward_predictions.npz", **pred_store)

    best_dl_model = str(
        agg.groupby("model")["balanced_accuracy_mean"].mean().sort_values(ascending=False).index[0]
    )
    print(f"\n[ABLATION] Best DL model={best_dl_model} | Running Step 5.2 Loss Ablation on {args.ablation_datasets}")

    ablation_rows: List[Dict[str, Any]] = []
    if n_gpus >= 2 and len(args.ablation_datasets) >= 2:
        n_workers = min(n_gpus, len(args.ablation_datasets))
        cpu_per_gpu = max(1, total_cpus // n_workers)
        shards = [args.ablation_datasets[i::n_workers] for i in range(n_workers)]
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
            futures = [
                ex.submit(
                    _gpu_worker_ablation,
                    gpu_id,
                    cpu_per_gpu,
                    str(args.project_root),
                    shards[gpu_id],
                    best_dl_model,
                    args.seq_len,
                    args.max_epochs,
                    args.batch_size,
                    args.lr,
                    args.seed,
                )
                for gpu_id in range(n_workers)
            ]
            for fut in as_completed(futures):
                ablation_rows.extend(fut.result())
    else:
        ablation_rows = _gpu_worker_ablation(
            0 if n_gpus >= 1 else None,
            total_cpus,
            str(args.project_root),
            args.ablation_datasets,
            best_dl_model,
            args.seq_len,
            args.max_epochs,
            args.batch_size,
            args.lr,
            args.seed,
        )

    abl_df = pd.DataFrame(ablation_rows)
    abl_df.to_csv(results_dir / "dl_loss_ablation_folds.csv", index=False)
    abl_agg = (
        abl_df.groupby(["dataset", "model", "loss"], sort=False)[["accuracy", "balanced_accuracy", "roc_auc", "pr_auc", "mcc", "f1"]]
        .agg(["mean", "std"])
        .reset_index()
    )
    abl_agg.columns = ["_".join(c).rstrip("_") for c in abl_agg.columns]
    abl_agg.to_csv(results_dir / "dl_loss_ablation_summary.csv", index=False)

    # Step 8: DL Shuffled-Label leakage sanity check
    best_pair = agg.sort_values("balanced_accuracy_mean", ascending=False).iloc[0]
    best_ds = str(best_pair["dataset"])
    best_m = str(best_pair["model"])
    df_b = pd.read_csv(args.project_root / "data" / "processed" / f"dataset_{best_ds}.csv")
    feat_b = [c for c in df_b.columns if c not in ("timestamp", "y")]
    X_b = df_b[feat_b].to_numpy(dtype=float)
    y_b = df_b["y"].to_numpy(dtype=int)
    last_fold = get_walk_forward_folds(len(y_b), n_folds=5)[-1]

    device0 = torch.device("cuda:0" if n_gpus >= 1 else "cpu")
    yt_s, yp_s, ypr_s, _, _ = train_and_evaluate_fold(
        model_name=best_m,
        X_raw=X_b,
        y_raw=y_b,
        train_idx=last_fold.train_idx,
        val_idx=last_fold.val_idx,
        test_idx=last_fold.test_idx,
        seq_len=args.seq_len,
        loss_name=args.main_loss,
        max_epochs=args.max_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        device=device0,
        shuffle_train_labels=True,
    )
    dl_sanity = pd.DataFrame([{
        "check": "DL_Shuffled_Train_Labels",
        "dataset": best_ds,
        "model": best_m,
        **compute_classification_metrics(yt_s, yp_s, ypr_s),
    }])
    dl_sanity.to_csv(results_dir / "dl_leakage_sanity.csv", index=False)
    print("\n=== DL Leakage Sanity Check ===")
    print(dl_sanity.to_string(index=False))


if __name__ == "__main__":
    main()
