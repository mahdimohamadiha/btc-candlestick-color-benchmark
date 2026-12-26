"""Steps 5.1, 6.1, 8, 10: Leakage-free cost-sensitive ML benchmarking across all 8 datasets.

Parallelized safely across all available CPU workers (default 4 on Kaggle) via
ProcessPoolExecutor (1 internal thread per worker to avoid thread oversubscription).
"""

from __future__ import annotations

import argparse
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import NearestCentroid
from sklearn.svm import SVC
from xgboost import XGBClassifier

from splits import (
    get_chronological_holdout,
    get_forward_sanity_split,
    get_walk_forward_folds,
    scale_inside_fold,
)
from utils import compute_classification_metrics, save_env_json, set_global_seed

warnings.filterwarnings("ignore", category=UserWarning)

DATASETS: List[str] = ["BFS", "EFS1", "EFS2", "FSS1", "FSS2", "FSS3", "FSS4", "FSS5"]
ML_MODELS: List[str] = [
    "SVM",
    "RandomForest",
    "LGBMClassifier",
    "XGBClassifier",
    "NearestCentroid",
    "QDA",
]


def build_ml_model(model_name: str, y_train: np.ndarray, seed: int = 42, n_jobs: int = 1) -> Any:
    """Instantiate cost-sensitive ML model (no SVMSMOTE, no PCA)."""
    n_pos = int(np.sum(y_train == 1))
    n_neg = int(np.sum(y_train == 0))
    scale_pos_weight = float(n_neg / max(1, n_pos))

    if model_name == "SVM":
        return SVC(kernel="rbf", C=1.0, class_weight="balanced", probability=True, random_state=seed)
    if model_name == "RandomForest":
        return RandomForestClassifier(
            n_estimators=300,
            max_depth=10,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=seed,
            n_jobs=n_jobs,
        )
    if model_name == "LGBMClassifier":
        return LGBMClassifier(
            n_estimators=300,
            learning_rate=0.03,
            num_leaves=31,
            subsample_for_bin=50000,
            colsample_bytree=0.8,
            subsample=0.8,
            class_weight="balanced",
            random_state=seed,
            n_jobs=n_jobs,
            verbose=-1,
        )
    if model_name == "XGBClassifier":
        return XGBClassifier(
            n_estimators=300,
            learning_rate=0.03,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=seed,
            n_jobs=n_jobs,
        )
    if model_name == "NearestCentroid":
        return NearestCentroid()
    if model_name == "QDA":
        return QuadraticDiscriminantAnalysis(reg_param=0.1)
    raise ValueError(f"Unknown ML model: {model_name}")


def fit_predict_ml(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    seed: int = 42,
    n_jobs: int = 1,
) -> Tuple[np.ndarray, np.ndarray | None, float]:
    """Scale strictly inside fold, fit model, return (y_pred, y_prob, elapsed_sec)."""
    t0 = time.perf_counter()
    X_tr_s, _, X_te_s = scale_inside_fold(X_train, None, X_test)
    model = build_ml_model(model_name, y_train, seed=seed, n_jobs=n_jobs)
    model.fit(X_tr_s, y_train)
    y_pred = model.predict(X_te_s)

    y_prob: np.ndarray | None = None
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_te_s)[:, 1]
    elif hasattr(model, "decision_function"):
        scores = model.decision_function(X_te_s)
        y_prob = 1.0 / (1.0 + np.exp(-np.clip(scores, -30, 30)))
    elif model_name == "NearestCentroid" and hasattr(model, "centroids_"):
        d0 = np.linalg.norm(X_te_s - model.centroids_[0], axis=1)
        d1 = np.linalg.norm(X_te_s - model.centroids_[1], axis=1)
        y_prob = 1.0 / (1.0 + np.exp(np.clip(d1 - d0, -30, 30)))

    elapsed = time.perf_counter() - t0
    return np.asarray(y_pred, dtype=int), y_prob, elapsed


def _run_single_dataset_ml(
    project_root_str: str,
    ds_name: str,
    seed: int,
    inner_n_jobs: int,
) -> Tuple[str, List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, np.ndarray]]:
    """Worker function for one dataset (6 ML models x 5 walk-forward folds + hold-out)."""
    set_global_seed(seed)
    project_root = Path(project_root_str)
    df = pd.read_csv(project_root / "data" / "processed" / f"dataset_{ds_name}.csv")
    feat_cols = [c for c in df.columns if c not in ("timestamp", "y")]
    X = df[feat_cols].to_numpy(dtype=float)
    y = df["y"].to_numpy(dtype=int)

    folds = get_walk_forward_folds(len(y), n_folds=5)
    holdout = get_chronological_holdout(len(y))

    wf_rows: List[Dict[str, Any]] = []
    holdout_rows: List[Dict[str, Any]] = []
    pred_store: Dict[str, np.ndarray] = {
        f"{ds_name}__y_true": np.concatenate([y[f.test_idx] for f in folds])
    }

    for model_name in ML_MODELS:
        fold_preds, fold_probs = [], []
        for fold in folds:
            tr_full = np.concatenate([fold.train_idx, fold.val_idx])
            y_pred, y_prob, elapsed = fit_predict_ml(
                model_name,
                X[tr_full],
                y[tr_full],
                X[fold.test_idx],
                seed=seed + fold.fold_id,
                n_jobs=inner_n_jobs,
            )
            metrics = compute_classification_metrics(y[fold.test_idx], y_pred, y_prob)
            wf_rows.append({
                "dataset": ds_name,
                "model": model_name,
                "fold": fold.fold_id,
                "n_test": int(len(fold.test_idx)),
                "time_sec": round(elapsed, 4),
                **metrics,
            })
            fold_preds.append(y_pred)
            fold_probs.append(y_prob if y_prob is not None else np.full(len(y_pred), np.nan))

        pred_store[f"{ds_name}__{model_name}__y_pred"] = np.concatenate(fold_preds)
        pred_store[f"{ds_name}__{model_name}__y_prob"] = np.concatenate(fold_probs)

        tr_h = np.concatenate([holdout.train_idx, holdout.val_idx])
        yp_h, ypr_h, t_h = fit_predict_ml(
            model_name, X[tr_h], y[tr_h], X[holdout.test_idx], seed=seed, n_jobs=inner_n_jobs
        )
        m_h = compute_classification_metrics(y[holdout.test_idx], yp_h, ypr_h)
        holdout_rows.append({
            "dataset": ds_name,
            "model": model_name,
            "n_test": int(len(holdout.test_idx)),
            "time_sec": round(t_h, 4),
            **m_h,
        })

    return ds_name, wf_rows, holdout_rows, pred_store


def evaluate_baselines(project_root: Path) -> pd.DataFrame:
    """Step 10: Random guessing (0.50), Majority-class, and Persistence baselines across 5 folds."""
    df_efs2 = pd.read_csv(project_root / "data" / "processed" / "dataset_EFS2.csv")
    y_all = df_efs2["y"].to_numpy(dtype=int)
    is_red_t = (df_efs2["Close"].to_numpy() < df_efs2["Open"].to_numpy()).astype(int)

    folds = get_walk_forward_folds(len(y_all), n_folds=5)
    rows = []
    for fold in folds:
        tr_full = np.concatenate([fold.train_idx, fold.val_idx])
        y_tr = y_all[tr_full]
        y_te = y_all[fold.test_idx]

        rng = np.random.default_rng(42 + fold.fold_id)
        rand_prob = rng.uniform(0.0, 1.0, size=len(y_te))
        rand_pred = (rand_prob >= 0.5).astype(int)
        rows.append({"baseline": "Random_0.50", "fold": fold.fold_id, **compute_classification_metrics(y_te, rand_pred, rand_prob)})

        maj_class = int(np.mean(y_tr) >= 0.5)
        maj_pred = np.full(len(y_te), maj_class, dtype=int)
        maj_prob = np.full(len(y_te), float(np.mean(y_tr)), dtype=float)
        rows.append({"baseline": "Majority_Class", "fold": fold.fold_id, **compute_classification_metrics(y_te, maj_pred, maj_prob)})

        pers_pred = is_red_t[fold.test_idx]
        rows.append({"baseline": "Persistence", "fold": fold.fold_id, **compute_classification_metrics(y_te, pers_pred, pers_pred.astype(float))})

    return pd.DataFrame(rows)


def run_leakage_sanity_checks(project_root: Path, best_dataset: str, best_model: str, seed: int = 42, n_jobs: int = 4) -> pd.DataFrame:
    """Step 8 & Step 3.2: Shuffled training labels, shuffled test features, and reverse-time check."""
    df = pd.read_csv(project_root / "data" / "processed" / f"dataset_{best_dataset}.csv")
    feat_cols = [c for c in df.columns if c not in ("timestamp", "y")]
    X = df[feat_cols].to_numpy(dtype=float)
    y = df["y"].to_numpy(dtype=int)

    holdout = get_chronological_holdout(len(y))
    tr_full = np.concatenate([holdout.train_idx, holdout.val_idx])
    X_tr, y_tr = X[tr_full], y[tr_full]
    X_te, y_te = X[holdout.test_idx], y[holdout.test_idx]

    records = []

    yp, ypr, _ = fit_predict_ml(best_model, X_tr, y_tr, X_te, seed=seed, n_jobs=n_jobs)
    records.append({"check": "Normal_Chronological_Holdout", "dataset": best_dataset, "model": best_model, **compute_classification_metrics(y_te, yp, ypr)})

    rng = np.random.default_rng(seed + 101)
    y_tr_shuf = rng.permutation(y_tr)
    yp_s, ypr_s, _ = fit_predict_ml(best_model, X_tr, y_tr_shuf, X_te, seed=seed, n_jobs=n_jobs)
    records.append({"check": "Shuffled_Train_Labels", "dataset": best_dataset, "model": best_model, **compute_classification_metrics(y_te, yp_s, ypr_s)})

    X_te_shuf = X_te[rng.permutation(len(X_te))]
    yp_f, ypr_f, _ = fit_predict_ml(best_model, X_tr, y_tr, X_te_shuf, seed=seed, n_jobs=n_jobs)
    records.append({"check": "Shuffled_Test_Features", "dataset": best_dataset, "model": best_model, **compute_classification_metrics(y_te, yp_f, ypr_f)})

    tr_later, te_earlier = get_forward_sanity_split(len(y))
    yp_rev, ypr_rev, _ = fit_predict_ml(best_model, X[tr_later], y[tr_later], X[te_earlier], seed=seed, n_jobs=n_jobs)
    records.append({"check": "Forward_ReverseTime_Sanity", "dataset": best_dataset, "model": best_model, **compute_classification_metrics(y[te_earlier], yp_rev, ypr_rev)})

    return pd.DataFrame(records)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run leakage-free ML benchmark across all 8 datasets.")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args()

    set_global_seed(args.seed)
    results_dir = args.project_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    save_env_json(
        args.project_root / "env.json",
        raw_csv_path=args.project_root / "data" / "raw" / "Bitcoin-Color 4200-EFS2-24h.csv",
    )

    workers = max(1, min(args.num_workers, len(DATASETS)))
    inner_n_jobs = 1 if workers > 1 else max(1, os.cpu_count() or 1)
    print(f"[ML] Running 8 datasets x 6 models using {workers} CPU workers (inner n_jobs={inner_n_jobs})")

    by_ds: Dict[str, Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, np.ndarray]]] = {}
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futures = {
                ex.submit(_run_single_dataset_ml, str(args.project_root), ds, args.seed, inner_n_jobs): ds
                for ds in DATASETS
            }
            for fut in as_completed(futures):
                ds_name, w_r, h_r, p_s = fut.result()
                by_ds[ds_name] = (w_r, h_r, p_s)
                print(f"[ML DONE] {ds_name} (6 models x 5 folds + hold-out)")
    else:
        for ds in DATASETS:
            ds_name, w_r, h_r, p_s = _run_single_dataset_ml(str(args.project_root), ds, args.seed, inner_n_jobs)
            by_ds[ds_name] = (w_r, h_r, p_s)
            print(f"[ML DONE] {ds_name} (6 models x 5 folds + hold-out)")

    # Reassemble in canonical dataset order for deterministic output ordering
    wf_rows: List[Dict[str, Any]] = []
    holdout_rows: List[Dict[str, Any]] = []
    pred_store: Dict[str, np.ndarray] = {}
    for ds in DATASETS:
        w_r, h_r, p_s = by_ds[ds]
        wf_rows.extend(w_r)
        holdout_rows.extend(h_r)
        pred_store.update(p_s)

    wf_df = pd.DataFrame(wf_rows)
    wf_df.to_csv(results_dir / "ml_walkforward_folds.csv", index=False)

    metric_cols = ["accuracy", "balanced_accuracy", "roc_auc", "pr_auc", "mcc", "f1", "time_sec"]
    agg = wf_df.groupby(["dataset", "model"], sort=False)[metric_cols].agg(["mean", "std"]).reset_index()
    agg.columns = ["_".join(c).rstrip("_") for c in agg.columns]
    agg.to_csv(results_dir / "ml_walkforward_summary.csv", index=False)

    pd.DataFrame(holdout_rows).to_csv(results_dir / "ml_holdout_summary.csv", index=False)
    np.savez_compressed(results_dir / "ml_walkforward_predictions.npz", **pred_store)

    base_df = evaluate_baselines(args.project_root)
    base_df.to_csv(results_dir / "baselines_folds.csv", index=False)
    base_agg = base_df.groupby("baseline", sort=False)[["accuracy", "balanced_accuracy", "roc_auc", "pr_auc", "mcc", "f1"]].agg(["mean", "std"]).reset_index()
    base_agg.columns = ["_".join(c).rstrip("_") for c in base_agg.columns]
    base_agg.to_csv(results_dir / "baselines_summary.csv", index=False)

    best_row = agg.sort_values("balanced_accuracy_mean", ascending=False).iloc[0]
    sanity_df = run_leakage_sanity_checks(
        args.project_root,
        best_dataset=str(best_row["dataset"]),
        best_model=str(best_row["model"]),
        seed=args.seed,
        n_jobs=workers,
    )
    sanity_df.to_csv(results_dir / "ml_leakage_sanity.csv", index=False)
    print("\n=== ML Leakage Sanity Check ===")
    print(sanity_df.to_string(index=False))


if __name__ == "__main__":
    main()
