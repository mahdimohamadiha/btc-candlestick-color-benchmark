"""Steps 5.2, 6.2, 7, 8: PyTorch leakage-free DL benchmark & loss ablation across all 8 datasets.

Optimized for Kaggle 2x T4 GPU execution:
  - Strictly causal sliding windows of identical length (default seq_len=30 days)
  - StandardScaler fit strictly on each fold's training split
  - 5 expanding-window walk-forward folds across all 8 datasets and all 5 DL models
  - EarlyStopping(patience=15), ReduceLROnPlateau(patience=10), max_epochs=200
  - Mixed precision (torch.amp.autocast) when CUDA is available + torch.cuda.empty_cache()
  - Step 5.2 Loss Ablation: Unweighted BCE vs Weighted BCE vs Focal (gamma=1.5, 2.0, alpha_t tuned on val)
  - Step 8 DL Shuffled-Label leakage sanity check
"""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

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
    """Build strictly causal windows ending at each target index t in `indices`.

    Window for target y[t] uses ONLY X_scaled[t - seq_len + 1 : t + 1].
    Indices with t < seq_len - 1 are skipped so every window has exact length `seq_len`.
    """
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
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t0 = time.perf_counter()

    # Fit StandardScaler STRICTLY on train_idx
    scaler = StandardScaler()
    scaler.fit(X_raw[train_idx])
    X_scaled = scaler.transform(X_raw)

    # Build strictly causal sliding windows
    X_tr, y_tr = make_causal_windows(X_scaled, y_raw, train_idx, seq_len)
    X_va, y_va = make_causal_windows(X_scaled, y_raw, val_idx, seq_len)
    X_te, y_te = make_causal_windows(X_scaled, y_raw, test_idx, seq_len)

    if shuffle_train_labels:
        rng = np.random.default_rng(seed + 999)
        y_tr = rng.permutation(y_tr)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_va), torch.from_numpy(y_va)),
        batch_size=batch_size * 2,
        shuffle=False,
    )
    test_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_te), torch.from_numpy(y_te)),
        batch_size=batch_size * 2,
        shuffle=False,
    )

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

    for _epoch in range(max_epochs):
        model.train()
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(xb)
                loss = criterion(logits, yb)
            grad_scaler.scale(loss).backward()
            grad_scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            grad_scaler.step(optimizer)
            grad_scaler.update()

        # Validation
        model.eval()
        val_losses = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = model(xb)
                    vloss = criterion(logits, yb)
                val_losses.append(float(vloss.item()) * len(yb))
        mean_val_loss = sum(val_losses) / max(1, len(y_va))
        scheduler.step(mean_val_loss)

        if mean_val_loss < best_val_loss - 1e-5:
            best_val_loss = mean_val_loss
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= es_patience:
                break

    # Restore best validation weights and evaluate on test fold
    model.load_state_dict(best_state)
    model.eval()
    probs_list = []
    with torch.no_grad():
        for xb, _ in test_loader:
            xb = xb.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(xb)
            probs_list.append(torch.sigmoid(logits).float().cpu().numpy())

    y_prob = np.concatenate(probs_list, axis=0)
    y_pred = (y_prob >= 0.5).astype(int)
    y_true = y_te.astype(int)
    elapsed = time.perf_counter() - t0

    del model, optimizer, scheduler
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
        # Evaluate on val_idx by passing val_idx as evaluation target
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
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[DL] Running on device: {device} | seq_len={args.seq_len} | main_loss={args.main_loss}")

    results_dir = args.project_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    save_env_json(
        args.project_root / "env.json",
        raw_csv_path=args.project_root / "data" / "raw" / "Bitcoin-Color 4200-EFS2-24h.csv",
    )

    wf_rows: List[Dict[str, Any]] = []
    pred_store: Dict[str, np.ndarray] = {}

    for ds_name in args.datasets:
        df = pd.read_csv(args.project_root / "data" / "processed" / f"dataset_{ds_name}.csv")
        feat_cols = [c for c in df.columns if c not in ("timestamp", "y")]
        X = df[feat_cols].to_numpy(dtype=float)
        y = df["y"].to_numpy(dtype=int)
        folds = get_walk_forward_folds(len(y), n_folds=5)

        for model_name in args.models:
            fold_y_trues, fold_y_preds, fold_y_probs = [], [], []
            for fold in folds:
                y_true, y_pred, y_prob, _, elapsed = train_and_evaluate_fold(
                    model_name=model_name,
                    X_raw=X,
                    y_raw=y,
                    train_idx=fold.train_idx,
                    val_idx=fold.val_idx,
                    test_idx=fold.test_idx,
                    seq_len=args.seq_len,
                    loss_name=args.main_loss,
                    max_epochs=args.max_epochs,
                    batch_size=args.batch_size,
                    lr=args.lr,
                    seed=args.seed + fold.fold_id,
                    device=device,
                )
                metrics = compute_classification_metrics(y_true, y_pred, y_prob)
                wf_rows.append({
                    "dataset": ds_name,
                    "model": model_name,
                    "loss": args.main_loss,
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
            print(f"[DL DONE] {ds_name:4s} | {model_name:15s} | BalAcc(5-fold)={mean_ba:.4f}")

        # Checkpoint intermediate CSV after each dataset for resilience
        pd.DataFrame(wf_rows).to_csv(results_dir / "dl_walkforward_folds.csv", index=False)

    wf_df = pd.DataFrame(wf_rows)
    wf_df.to_csv(results_dir / "dl_walkforward_folds.csv", index=False)
    metric_cols = ["accuracy", "balanced_accuracy", "roc_auc", "pr_auc", "mcc", "f1", "time_sec"]
    agg = wf_df.groupby(["dataset", "model"], sort=False)[metric_cols].agg(["mean", "std"]).reset_index()
    agg.columns = ["_".join(c).rstrip("_") for c in agg.columns]
    agg.to_csv(results_dir / "dl_walkforward_summary.csv", index=False)
    np.savez_compressed(results_dir / "dl_walkforward_predictions.npz", **pred_store)

    # Identify best overall DL model by average balanced_accuracy across datasets
    best_dl_model = str(
        agg.groupby("model")["balanced_accuracy_mean"].mean().sort_values(ascending=False).index[0]
    )
    print(f"\n[ABLATION] Best DL model={best_dl_model} | Running Step 5.2 Loss Ablation on {args.ablation_datasets}")

    # Step 5.2 Loss Ablation (Table C): BCE vs Weighted BCE vs Focal(1.5) vs Focal(2.0)
    ablation_rows: List[Dict[str, Any]] = []
    for ds_name in args.ablation_datasets:
        df = pd.read_csv(args.project_root / "data" / "processed" / f"dataset_{ds_name}.csv")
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
                    seq_len=args.seq_len,
                    loss_name=loss_name,
                    seed=args.seed,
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
                    seq_len=args.seq_len,
                    loss_name=loss_name,
                    focal_alpha=tuned_alpha,
                    max_epochs=args.max_epochs,
                    batch_size=args.batch_size,
                    lr=args.lr,
                    seed=args.seed + fold.fold_id,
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
        print(f"[ABLATION DONE] {ds_name} | {best_dl_model}")

    abl_df = pd.DataFrame(ablation_rows)
    abl_df.to_csv(results_dir / "dl_loss_ablation_folds.csv", index=False)
    abl_agg = (
        abl_df.groupby(["dataset", "model", "loss"], sort=False)[["accuracy", "balanced_accuracy", "roc_auc", "pr_auc", "mcc", "f1"]]
        .agg(["mean", "std"])
        .reset_index()
    )
    abl_agg.columns = ["_".join(c).rstrip("_") for c in abl_agg.columns]
    abl_agg.to_csv(results_dir / "dl_loss_ablation_summary.csv", index=False)

    # Step 8: DL Shuffled-Label leakage sanity check on best (dataset, model)
    best_pair = agg.sort_values("balanced_accuracy_mean", ascending=False).iloc[0]
    best_ds = str(best_pair["dataset"])
    best_m = str(best_pair["model"])
    df_b = pd.read_csv(args.project_root / "data" / "processed" / f"dataset_{best_ds}.csv")
    feat_b = [c for c in df_b.columns if c not in ("timestamp", "y")]
    X_b = df_b[feat_b].to_numpy(dtype=float)
    y_b = df_b["y"].to_numpy(dtype=int)
    last_fold = get_walk_forward_folds(len(y_b), n_folds=5)[-1]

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
        device=device,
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
