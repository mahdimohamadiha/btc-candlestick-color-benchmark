"""Revision 2 Full 5-Architecture DL Cost-Sensitive Loss Ablation.

Evaluates Unweighted BCE, Weighted BCE, Focal Loss (gamma=1.5), and Focal Loss (gamma=2.0)
across ALL 5 PyTorch DL architectures (LSTM, CNN, Hybrid_LSTM_CNN, Transformer, TCN)
on EFS2, FSS1, FSS2, and FSS3 under 5-fold expanding-window walk-forward validation.

Hardware-optimized for Kaggle 2x T4 GPUs + 4 CPU workers via task-level 2-GPU parallelism.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

from run_dl import DL_MODELS, train_and_evaluate_fold, tune_focal_alpha_on_val
from splits import get_walk_forward_folds
from utils import compute_classification_metrics, set_global_seed

LOSSES: List[str] = ["bce", "weighted_bce", "focal_1.5", "focal_2.0"]
DEFAULT_DATASETS: List[str] = ["EFS2", "FSS1", "FSS2", "FSS3"]


def _gpu_worker_full_ablation(
    gpu_id: int | None,
    cpu_threads: int,
    project_root_str: str,
    tasks: List[Tuple[str, str]],
    seq_len: int,
    max_epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
) -> List[Dict[str, Any]]:
    """Run assigned (dataset, model) pairs across all 4 losses and 5 walk-forward folds."""
    torch.set_num_threads(max(1, cpu_threads))
    device = torch.device(f"cuda:{gpu_id}") if gpu_id is not None else torch.device("cpu")
    if gpu_id is not None:
        torch.cuda.set_device(gpu_id)

    project_root = Path(project_root_str)
    rows: List[Dict[str, Any]] = []
    ds_cache: Dict[str, Tuple[np.ndarray, np.ndarray, list]] = {}

    for ds_name, model_name in tasks:
        if ds_name not in ds_cache:
            df = pd.read_csv(project_root / "data" / "processed" / f"dataset_{ds_name}.csv")
            feat_cols = [c for c in df.columns if c not in ("timestamp", "y")]
            X = df[feat_cols].to_numpy(dtype=float)
            y = df["y"].to_numpy(dtype=int)
            folds = get_walk_forward_folds(len(y), n_folds=5)
            ds_cache[ds_name] = (X, y, folds)
        X, y, folds = ds_cache[ds_name]

        t_pair = time.perf_counter()
        for loss_name in LOSSES:
            tuned_alpha = 0.50
            if loss_name.startswith("focal"):
                tuned_alpha = tune_focal_alpha_on_val(
                    model_name=model_name,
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
                    model_name=model_name,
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
                rows.append({
                    "dataset": ds_name,
                    "model": model_name,
                    "loss": loss_name,
                    "focal_alpha": tuned_alpha if loss_name.startswith("focal") else np.nan,
                    "fold": fold.fold_id,
                    "time_sec": round(elapsed, 3),
                    **metrics,
                })
        dt = time.perf_counter() - t_pair
        # Quick summary line for live log monitoring
        sub = [r for r in rows if r["dataset"] == ds_name and r["model"] == model_name]
        wbce_ba = np.mean([r["balanced_accuracy"] for r in sub if r["loss"] == "weighted_bce"])
        wbce_f1 = np.mean([r["f1"] for r in sub if r["loss"] == "weighted_bce"])
        f2_f1 = np.mean([r["f1"] for r in sub if r["loss"] == "focal_2.0"])
        print(
            f"[FULL-ABL {device}] {ds_name:4s} | {model_name:15s} | "
            f"WBCE BalAcc={wbce_ba:.4f} F1={wbce_f1:.4f} | Focal2.0 F1={f2_f1:.4f} ({dt:.1f}s)",
            flush=True,
        )

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full 5-architecture DL cost-sensitive loss ablation.")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    parser.add_argument("--models", nargs="+", default=DL_MODELS)
    parser.add_argument("--seq-len", type=int, default=30)
    parser.add_argument("--max-epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_global_seed(args.seed)
    out_dir = args.project_root / "results" / "rev2"
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks: List[Tuple[str, str]] = [(ds, m) for ds in args.datasets for m in args.models]
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    total_cpus = os.cpu_count() or 4

    t0 = time.perf_counter()
    all_rows: List[Dict[str, Any]] = []

    if n_gpus >= 2 and len(tasks) >= 2:
        n_workers = min(n_gpus, len(tasks))
        cpu_per_gpu = max(1, total_cpus // n_workers)
        shards = [tasks[i::n_workers] for i in range(n_workers)]
        print(f"[FULL-ABL] Multi-GPU mode: {n_workers} GPUs x {cpu_per_gpu} CPU threads | {len(tasks)} (ds,model) pairs")
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
            futures = [
                ex.submit(
                    _gpu_worker_full_ablation,
                    gpu_id,
                    cpu_per_gpu,
                    str(args.project_root),
                    shards[gpu_id],
                    args.seq_len,
                    args.max_epochs,
                    args.batch_size,
                    args.lr,
                    args.seed,
                )
                for gpu_id in range(n_workers)
            ]
            for fut in as_completed(futures):
                all_rows.extend(fut.result())
    else:
        gpu_id = 0 if n_gpus >= 1 else None
        print(f"[FULL-ABL] Single-device mode: gpu_id={gpu_id} | {len(tasks)} (ds,model) pairs")
        all_rows = _gpu_worker_full_ablation(
            gpu_id,
            total_cpus,
            str(args.project_root),
            tasks,
            args.seq_len,
            args.max_epochs,
            args.batch_size,
            args.lr,
            args.seed,
        )

    # Canonical ordering
    ds_ord = {d: i for i, d in enumerate(args.datasets)}
    m_ord = {m: i for i, m in enumerate(args.models)}
    l_ord = {l: i for i, l in enumerate(LOSSES)}

    df_folds = pd.DataFrame(all_rows)
    df_folds["_d"] = df_folds["dataset"].map(ds_ord)
    df_folds["_m"] = df_folds["model"].map(m_ord)
    df_folds["_l"] = df_folds["loss"].map(l_ord)
    df_folds = df_folds.sort_values(["_d", "_m", "_l", "fold"]).drop(columns=["_d", "_m", "_l"]).reset_index(drop=True)
    df_folds.to_csv(out_dir / "rev2_full_dl_loss_ablation_folds.csv", index=False)

    metric_cols = ["accuracy", "balanced_accuracy", "roc_auc", "pr_auc", "mcc", "f1"]
    agg = df_folds.groupby(["dataset", "model", "loss"], sort=False)[metric_cols].agg(["mean", "std"]).reset_index()
    agg.columns = ["_".join(c).rstrip("_") for c in agg.columns]
    agg.to_csv(out_dir / "rev2_full_dl_loss_ablation_summary.csv", index=False)

    # Architecture-level average summary across datasets
    arch_agg = df_folds.groupby(["model", "loss"], sort=False)[metric_cols].agg(["mean", "std"]).reset_index()
    arch_agg.columns = ["_".join(c).rstrip("_") for c in arch_agg.columns]
    arch_agg.to_csv(out_dir / "rev2_full_dl_loss_ablation_by_arch.csv", index=False)

    print(f"\n[FULL-ABL DONE] Total time: {(time.perf_counter() - t0)/60:.2f} min")
    print("\n=== Architecture-Averaged Loss Ablation Summary ===")
    print(arch_agg[["model", "loss", "balanced_accuracy_mean", "f1_mean", "f1_std", "roc_auc_mean"]].to_string(index=False))


if __name__ == "__main__":
    main()
