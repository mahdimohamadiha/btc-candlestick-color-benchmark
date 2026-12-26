"""Step 2 Unit Test: Proves zero look-ahead leakage and verifies target/feature alignment."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from build_datasets import (
    ALL_28_FEATURES,
    DATASET_SPECS,
    EXPECTED_COUNTS,
    compute_causal_features_and_target,
    load_raw_ohlcv_chronological,
)


def run_causality_unit_tests(project_root: Path) -> None:
    raw_csv = project_root / "data" / "raw" / "Bitcoin-Color 4200-EFS2-24h.csv"
    processed_dir = project_root / "data" / "processed"

    df_asc = load_raw_ohlcv_chronological(raw_csv)
    df_orig = compute_causal_features_and_target(df_asc)

    # Test 1: Future-perturbation invariance test (proves ZERO look-ahead leakage)
    t0_raw = 3000
    df_perturbed = df_asc.copy()
    rng = np.random.default_rng(12345)
    for col in ["Close", "Open", "High", "Low", "Vol."]:
        df_perturbed[col] = df_perturbed[col].astype(float)
        df_perturbed.loc[t0_raw + 1 :, col] = rng.uniform(
            1e5, 9e5, size=len(df_perturbed) - (t0_raw + 1)
        )

    df_pert_feat = compute_causal_features_and_target(df_perturbed)
    cutoff_ts = df_asc.loc[t0_raw, "timestamp"]

    orig_prefix = df_orig[df_orig["timestamp"] <= cutoff_ts].reset_index(drop=True)
    pert_prefix = df_pert_feat[df_pert_feat["timestamp"] <= cutoff_ts].reset_index(drop=True)

    assert len(orig_prefix) == len(pert_prefix), "Prefix row counts differ after future perturbation!"
    for col in ALL_28_FEATURES:
        max_diff = np.max(np.abs(orig_prefix[col].to_numpy() - pert_prefix[col].to_numpy()))
        assert max_diff == 0.0, f"LOOK-AHEAD LEAKAGE DETECTED in feature '{col}' (max_diff={max_diff})!"

    # Test 2: Target y_t before cutoff_ts is unaffected
    assert np.array_equal(
        orig_prefix.iloc[:-1]["y"].to_numpy(),
        pert_prefix.iloc[:-1]["y"].to_numpy(),
    ), "Target y_t before cutoff_ts changed unexpectedly!"

    # Test 3: Exact target alignment y_t == I(Close_{t+1} < Open_{t+1}) on all rows
    ts_to_next_red = {
        df_asc.loc[i, "timestamp"]: int(df_asc.loc[i + 1, "Close"] < df_asc.loc[i + 1, "Open"])
        for i in range(len(df_asc) - 1)
    }
    expected_y = np.array([ts_to_next_red[ts] for ts in df_orig["timestamp"]])
    assert np.array_equal(df_orig["y"].to_numpy(), expected_y), "Target alignment mismatch!"

    # Test 4: Verify all 8 saved CSVs match Table 1 & Table 2 counts, no NaNs, monotonic timestamps
    for name, expected_n in EXPECTED_COUNTS.items():
        path = processed_dir / f"dataset_{name}.csv"
        assert path.exists(), f"Missing dataset file: {path}"
        sub = pd.read_csv(path)
        assert list(sub.columns) == ["timestamp"] + DATASET_SPECS[name] + ["y"], f"Column mismatch in {name}"
        assert len(DATASET_SPECS[name]) == expected_n
        assert sub.isna().sum().sum() == 0, f"NaNs found in {name}"
        assert sub["timestamp"].is_monotonic_increasing, f"Non-monotonic timestamps in {name}"
        assert sub["timestamp"].nunique() == len(sub), f"Duplicate timestamps in {name}"

    print("=" * 70)
    print("ALL CAUSALITY & INTEGRITY UNIT TESTS PASSED (ZERO LOOK-AHEAD LEAKAGE)")
    print(f"Raw rows (ascending): {len(df_asc)}")
    print(f"Clean usable rows:    {len(df_orig)}")
    print(f"First usable index:   timestamp={df_orig['timestamp'].iloc[0]}")
    print(f"Last usable index:    idx={len(df_orig) - 1}, timestamp={df_orig['timestamp'].iloc[-1]}")
    print(f"Target Red(1) rate:   {df_orig['y'].mean():.4f} ({df_orig['y'].sum()} / {len(df_orig)})")
    print("=" * 70)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    run_causality_unit_tests(root)
