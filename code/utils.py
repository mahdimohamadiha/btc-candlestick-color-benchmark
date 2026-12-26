"""Step 0 & Step 9: Deterministic seeding, provenance, metrics, and confidence intervals."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np


def set_global_seed(seed: int = 42) -> None:
    """Fix all random seeds globally for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass
    except ImportError:
        pass


def sha256_file(path: Path) -> str:
    """Compute SHA-256 checksum of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def get_git_commit_hash() -> str:
    """Return current git commit hash if inside a git repo, else 'not_a_git_repo'."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
        )
        return out.decode("utf-8").strip()
    except Exception:
        return "not_a_git_repo"


def collect_env_info(
    raw_csv_path: Path | None = None,
    data_download_date: str = "2026-12-26",
) -> Dict[str, Any]:
    """Collect machine-readable environment metadata for env.json."""
    libs = [
        "numpy",
        "pandas",
        "scipy",
        "sklearn",
        "xgboost",
        "lightgbm",
        "statsmodels",
        "torch",
        "matplotlib",
    ]
    versions: Dict[str, str] = {}
    for lib in libs:
        try:
            mod = __import__(lib)
            versions[lib] = getattr(mod, "__version__", "installed")
        except ImportError:
            versions[lib] = "not_installed"

    gpu_info: Dict[str, Any] = {"cuda_available": False, "device_count": 0, "devices": []}
    try:
        import torch

        if torch.cuda.is_available():
            gpu_info["cuda_available"] = True
            gpu_info["cuda_version"] = torch.version.cuda
            gpu_info["device_count"] = torch.cuda.device_count()
            gpu_info["devices"] = [
                torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
            ]
    except ImportError:
        pass

    info: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "os": platform.platform(),
        "python_version": sys.version,
        "gpu": gpu_info,
        "library_versions": versions,
        "git_commit_hash": get_git_commit_hash(),
        "dataset_provenance": {
            "name": "Bitcoin-Color 4200: Candlestick Color Prediction Dataset Using Ichimoku Signals and Additional Features (V1)",
            "doi": "10.17632/ghhxnkk8bt.1",
            "url": "https://data.mendeley.com/datasets/ghhxnkk8bt/1",
            "download_date": data_download_date,
        },
    }
    if raw_csv_path is not None and raw_csv_path.exists():
        info["dataset_provenance"]["raw_csv_filename"] = raw_csv_path.name
        info["dataset_provenance"]["raw_csv_sha256"] = sha256_file(raw_csv_path)
    return info


def save_env_json(output_path: Path, raw_csv_path: Path | None = None) -> Dict[str, Any]:
    """Write env.json to output_path."""
    info = collect_env_info(raw_csv_path=raw_csv_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    return info


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
) -> Dict[str, float]:
    """Compute all 6 mandatory protocol metrics: Acc, BalAcc, ROC-AUC, PR-AUC, MCC, F1."""
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        balanced_accuracy_score,
        f1_score,
        matthews_corrcoef,
        roc_auc_score,
    )

    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    mcc = float(matthews_corrcoef(y_true, y_pred))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    roc_auc = float("nan")
    pr_auc = float("nan")
    if y_prob is not None and len(np.unique(y_true)) == 2:
        y_prob = np.asarray(y_prob, dtype=float)
        if np.all(np.isfinite(y_prob)):
            roc_auc = float(roc_auc_score(y_true, y_prob))
            pr_auc = float(average_precision_score(y_true, y_prob))

    return {
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "mcc": mcc,
        "f1": f1,
    }


def wilson_ci(n_correct: int, n_total: int, alpha: float = 0.05) -> Tuple[float, float]:
    """Compute 95% Wilson confidence interval for accuracy."""
    from statsmodels.stats.proportion import proportion_confint

    lo, hi = proportion_confint(count=int(n_correct), nobs=int(n_total), alpha=alpha, method="wilson")
    return float(lo), float(hi)


def block_bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None,
    metric_name: str,
    block_len: int = 10,
    n_resamples: int = 1000,
    seed: int = 42,
) -> Tuple[float, float]:
    """Compute moving-block bootstrap 95% CI preserving temporal dependence."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    if n < block_len:
        block_len = max(1, n // 2)
    n_blocks = int(np.ceil(n / block_len))
    max_start = max(1, n - block_len + 1)

    vals = []
    for _ in range(n_resamples):
        starts = rng.integers(0, max_start, size=n_blocks)
        idx = np.concatenate([np.arange(s, min(s + block_len, n)) for s in starts])[:n]
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        yp = y_pred[idx]
        ypr = y_prob[idx] if y_prob is not None else None
        m = compute_classification_metrics(yt, yp, ypr)[metric_name]
        if np.isfinite(m):
            vals.append(m)

    if len(vals) < 10:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
