"""Step 3: Strictly chronological splits (hold-out, 5-fold walk-forward, and forward sanity check)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np


@dataclass(frozen=True)
class TemporalFold:
    fold_id: int
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray


def get_chronological_holdout(
    n_samples: int,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> TemporalFold:
    """Strict 70/15/15 chronological split with zero shuffling."""
    n_train = int(n_samples * train_ratio)
    n_val = int(n_samples * val_ratio)
    train_idx = np.arange(0, n_train)
    val_idx = np.arange(n_train, n_train + n_val)
    test_idx = np.arange(n_train + n_val, n_samples)
    assert train_idx[-1] < val_idx[0] and val_idx[-1] < test_idx[0]
    return TemporalFold(fold_id=0, train_idx=train_idx, val_idx=val_idx, test_idx=test_idx)


def get_walk_forward_folds(
    n_samples: int,
    n_folds: int = 5,
    min_train_ratio: float = 0.45,
    val_fraction_of_train: float = 0.15,
) -> List[TemporalFold]:
    """5 expanding-window walk-forward folds.

    Splits the post-initial region [t_0, N) into `n_folds` contiguous test blocks.
    For each fold k:
      - Full training history is [0, t_k)
      - Internal chronological validation tail is the last `val_fraction_of_train` of [0, t_k)
        (used exclusively for early stopping / LR scheduling / hyperparameter selection)
      - Test block is [t_k, t_{k+1}), strictly in the future of train and val.
    """
    t0 = int(n_samples * min_train_ratio)
    remaining = n_samples - t0
    block_size = remaining // n_folds

    folds: List[TemporalFold] = []
    for k in range(n_folds):
        test_start = t0 + k * block_size
        test_end = (t0 + (k + 1) * block_size) if k < n_folds - 1 else n_samples

        val_len = max(1, int(test_start * val_fraction_of_train))
        train_end = test_start - val_len

        train_idx = np.arange(0, train_end)
        val_idx = np.arange(train_end, test_start)
        test_idx = np.arange(test_start, test_end)

        assert len(train_idx) > 0 and len(val_idx) > 0 and len(test_idx) > 0
        assert train_idx[-1] < val_idx[0] and val_idx[-1] < test_idx[0]
        folds.append(TemporalFold(fold_id=k + 1, train_idx=train_idx, val_idx=val_idx, test_idx=test_idx))
    return folds


def get_forward_sanity_split(n_samples: int, train_ratio: float = 0.70) -> Tuple[np.ndarray, np.ndarray]:
    """Reverse-time split (train on later block, test on earlier block) ONLY as a sanity check.

    Reported separately per Step 3.2; never used for headline claims.
    """
    split_pt = int(n_samples * (1.0 - train_ratio))
    test_earlier_idx = np.arange(0, split_pt)
    train_later_idx = np.arange(split_pt, n_samples)
    return train_later_idx, test_earlier_idx


def scale_inside_fold(
    X_train: np.ndarray,
    X_val: np.ndarray | None,
    X_test: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Fit StandardScaler STRICTLY on X_train and transform val/test."""
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train)
    X_va_s = scaler.transform(X_val) if X_val is not None else None
    X_te_s = scaler.transform(X_test)
    return X_tr_s, X_va_s, X_te_s
