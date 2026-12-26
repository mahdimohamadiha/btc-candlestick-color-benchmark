"""Step 1 & Step 2: Strictly causal reconstruction of all 8 candlestick-color datasets.

Reads the unmodified Mendeley V1 CSV from data/raw/, restores ascending chronological
order (oldest -> newest), recomputes all 28 features strictly causally (using only
data <= t), defines the strictly causal target y_t = I(Close_{t+1} < Open_{t+1})
(Red = 1, Green = 0), and exports the 8 frozen feature subsets (Table 1 & Table 2
of the Supervisor Overhaul Protocol) plus per-dataset metadata JSON files.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from utils import save_env_json, set_global_seed, sha256_file


# Exact 28 feature names matching Table 2 of the Supervisor Protocol
ALL_28_FEATURES: List[str] = [
    "Close",
    "Open",
    "High",
    "Low",
    "Vol.",
    "Change",
    "MA-Change (3)",
    "NSR",
    "NSG",
    "MA-NSR (3)",
    "MA-NSG (3)",
    "Tenkansen",
    "Kijun-sen",
    "Chikou Span",
    "Senkou Span A",
    "Senkou Span B",
    "CC0",
    "CC-26",
    "CC+26",
    "CC3",
    "Lookback (Candle Color,-4)",
    "Lookback (Candle Color,-3)",
    "Lookback (Candle Color,-2)",
    "Lookback (Candle Color,0)",
    "MA7(Lookback (Candle Color,0))",
    "MA5(Lookback (Candle Color,0))",
    "MA3(Lookback (Candle Color,0))",
    "MA14(Lookback (Candle Color,0))",
]

# Frozen 8 dataset definitions (Table 1 & Table 2 of Supervisor Protocol)
DATASET_SPECS: Dict[str, List[str]] = {
    "BFS": ["Close", "Open", "High", "Low", "Vol."],
    "EFS1": [
        "Close",
        "Open",
        "High",
        "Low",
        "Vol.",
        "Tenkansen",
        "Kijun-sen",
        "Chikou Span",
        "Senkou Span A",
        "Senkou Span B",
    ],
    "EFS2": ALL_28_FEATURES,
    "FSS1": [
        "Close",
        "Open",
        "High",
        "Low",
        "Change",
        "Tenkansen",
        "Kijun-sen",
        "Chikou Span",
        "Senkou Span A",
        "Senkou Span B",
        "CC-26",
        "CC+26",
        "CC3",
        "Lookback (Candle Color,0)",
        "MA7(Lookback (Candle Color,0))",
        "MA14(Lookback (Candle Color,0))",
    ],
    "FSS2": ["CC+26", "CC3"],
    "FSS3": [
        "Close",
        "Open",
        "High",
        "Low",
        "Vol.",
        "Tenkansen",
        "Kijun-sen",
        "Chikou Span",
        "Senkou Span A",
        "Senkou Span B",
        "CC-26",
        "CC+26",
        "CC3",
        "Lookback (Candle Color,0)",
        "MA7(Lookback (Candle Color,0))",
        "MA14(Lookback (Candle Color,0))",
    ],
    "FSS4": ["MA14(Lookback (Candle Color,0))"],
    "FSS5": ["CC+26", "CC3", "MA14(Lookback (Candle Color,0))"],
}

EXPECTED_COUNTS: Dict[str, int] = {
    "BFS": 5,
    "EFS1": 10,
    "EFS2": 28,
    "FSS1": 16,
    "FSS2": 2,
    "FSS3": 16,
    "FSS4": 1,
    "FSS5": 3,
}


def compute_causal_features_and_target(ohlcv_asc: pd.DataFrame) -> pd.DataFrame:
    """Compute all 28 features strictly causally (<= t) and target y_t at t+1.

    Parameters
    ----------
    ohlcv_asc : pd.DataFrame
        DataFrame in strictly ascending chronological order (oldest -> newest)
        with columns ['timestamp', 'Close', 'Open', 'High', 'Low', 'Vol.'].

    Returns
    -------
    pd.DataFrame
        Clean, zero-NaN DataFrame with ['timestamp'] + ALL_28_FEATURES + ['y'].
    """
    df = ohlcv_asc[["timestamp", "Close", "Open", "High", "Low", "Vol."]].copy()
    df = df.reset_index(drop=True)

    close = df["Close"].astype(float)
    open_ = df["Open"].astype(float)
    high = df["High"].astype(float)
    low = df["Low"].astype(float)

    # 1. Body sign (Eq. 9) & 3-day MA (Eq. 10)
    change = np.sign(close - open_).astype(int)
    df["Change"] = change
    df["MA-Change (3)"] = change.rolling(window=3, min_periods=1).mean()

    # 2. Consecutive Red / Green counts (Eq. 5-8), strictly <= t
    is_red = (close < open_).to_numpy()
    nsr = np.zeros(len(df), dtype=int)
    nsg = np.zeros(len(df), dtype=int)
    for t in range(len(df)):
        if is_red[t]:
            nsr[t] = (nsr[t - 1] + 1) if t > 0 else 1
            nsg[t] = 0
        else:
            nsg[t] = (nsg[t - 1] + 1) if t > 0 else 1
            nsr[t] = 0
    df["NSR"] = nsr
    df["NSG"] = nsg
    df["MA-NSR (3)"] = df["NSR"].rolling(window=3, min_periods=1).mean()
    df["MA-NSG (3)"] = df["NSG"].rolling(window=3, min_periods=1).mean()

    # 3. Ichimoku Cloud lines (Eq. 13-16), strictly causal (<= t)
    tenkansen = (high.rolling(window=9).max() + low.rolling(window=9).min()) / 2.0
    kijunsen = (high.rolling(window=26).max() + low.rolling(window=26).min()) / 2.0
    # Chikou Span available causally at time t: lagged Close_{t-26} (never Close_{t+26})
    chikou_causal = close.shift(26)

    # Forward-projected Senkou Spans computed at time t (plotted at t+26 on chart)
    senkou_a_proj_t = (tenkansen + kijunsen) / 2.0
    senkou_b_proj_t = (high.rolling(window=52).max() + low.rolling(window=52).min()) / 2.0

    # Current-day cloud at time t comes from Senkou Spans computed 26 days ago (t-26)
    senkou_a_curr = senkou_a_proj_t.shift(26)
    senkou_b_curr = senkou_b_proj_t.shift(26)

    df["Tenkansen"] = tenkansen
    df["Kijun-sen"] = kijunsen
    df["Chikou Span"] = chikou_causal
    df["Senkou Span A"] = senkou_a_curr
    df["Senkou Span B"] = senkou_b_curr

    # 4. Cloud Colors (Eq. 11 & 17), strictly causal:
    #    CC+26: forward-projected cloud computed at t (Senkou A_proj_t vs B_proj_t)
    #    CC0:   current cloud at t (computed at t-26)
    #    CC-26: cloud 26 days ago at t-26 (computed at t-52)
    cc_plus26 = (senkou_a_proj_t > senkou_b_proj_t).astype(float)
    cc_plus26[senkou_a_proj_t.isna() | senkou_b_proj_t.isna()] = np.nan

    cc0 = cc_plus26.shift(26)
    cc_minus26 = cc_plus26.shift(52)

    df["CC0"] = cc0
    df["CC-26"] = cc_minus26
    df["CC+26"] = cc_plus26

    cc3 = np.where(
        (cc_minus26 == 1) & (cc0 == 1) & (cc_plus26 == 1),
        1.0,
        np.where((cc_minus26 == 0) & (cc0 == 0) & (cc_plus26 == 0), -1.0, 0.0),
    )
    cc3 = np.where(cc_minus26.isna() | cc0.isna() | cc_plus26.isna(), np.nan, cc3)
    df["CC3"] = cc3

    # 5. Lookback candle-color features (Eq. 12), strictly <= t (1 = Green, 0 = Red)
    candle_color_t = (close >= open_).astype(float)
    df["Lookback (Candle Color,0)"] = candle_color_t
    df["Lookback (Candle Color,-2)"] = candle_color_t.shift(2)
    df["Lookback (Candle Color,-3)"] = candle_color_t.shift(3)
    df["Lookback (Candle Color,-4)"] = candle_color_t.shift(4)
    df["MA3(Lookback (Candle Color,0))"] = candle_color_t.rolling(window=3).mean()
    df["MA5(Lookback (Candle Color,0))"] = candle_color_t.rolling(window=5).mean()
    df["MA7(Lookback (Candle Color,0))"] = candle_color_t.rolling(window=7).mean()
    df["MA14(Lookback (Candle Color,0))"] = candle_color_t.rolling(window=14).mean()

    # 6. Strictly causal target: y_t = I(Close_{t+1} < Open_{t+1}) (Red = 1, Green = 0)
    next_is_red = (close.shift(-1) < open_.shift(-1)).astype(float)
    next_is_red.iloc[-1] = np.nan
    df["y"] = next_is_red

    # Drop warm-up rows (NaN features) and final row (no t+1 target)
    cols_ordered = ["timestamp"] + ALL_28_FEATURES + ["y"]
    df_clean = df[cols_ordered].dropna().reset_index(drop=True)

    # Cast integer indicator columns cleanly
    int_cols = [
        "Change",
        "NSR",
        "NSG",
        "CC0",
        "CC-26",
        "CC+26",
        "CC3",
        "Lookback (Candle Color,-4)",
        "Lookback (Candle Color,-3)",
        "Lookback (Candle Color,-2)",
        "Lookback (Candle Color,0)",
        "y",
    ]
    for col in int_cols:
        df_clean[col] = df_clean[col].astype(int)

    return df_clean


def load_raw_ohlcv_chronological(raw_csv_path: Path) -> pd.DataFrame:
    """Load raw Mendeley V1 CSV and orient strictly ascending (oldest -> newest)."""
    raw_df = pd.read_csv(raw_csv_path)

    # Verify orientation: raw CSV has newest (2023, ~28509) at row 0 and oldest (2012, ~5.3) at end
    if raw_df["Close"].iloc[0] > 1000 and raw_df["Close"].iloc[-1] < 100:
        df_asc = raw_df.iloc[::-1].reset_index(drop=True)
    else:
        df_asc = raw_df.reset_index(drop=True)

    # Assign daily chronological timestamp starting 2012-01-01 (raw CSV omits Date column)
    timestamps = pd.date_range(start="2012-01-01", periods=len(df_asc), freq="D")
    df_asc.insert(0, "timestamp", timestamps.strftime("%Y-%m-%d"))
    return df_asc


def build_all_datasets(project_root: Path, raw_csv_path: Path) -> None:
    """Reconstruct and save all 8 frozen datasets plus metadata and env.json."""
    set_global_seed(42)
    processed_dir = project_root / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    # Step 0: env.json
    save_env_json(project_root / "env.json", raw_csv_path=raw_csv_path)

    # Step 1 & 2: Load raw OHLCV and compute strictly causal features + target
    df_asc = load_raw_ohlcv_chronological(raw_csv_path)
    df_full = compute_causal_features_and_target(df_asc)

    # Verify chronological integrity
    assert df_full["timestamp"].is_monotonic_increasing, "Timestamps not monotonic!"
    assert df_full["timestamp"].nunique() == len(df_full), "Duplicate timestamps found!"
    assert df_full.isna().sum().sum() == 0, "NaNs found in cleaned dataset!"

    summary_meta: Dict[str, dict] = {}
    for name, feat_cols in DATASET_SPECS.items():
        assert len(feat_cols) == EXPECTED_COUNTS[name], (
            f"Feature count mismatch for {name}: got {len(feat_cols)}, expected {EXPECTED_COUNTS[name]}"
        )
        sub_df = df_full[["timestamp"] + feat_cols + ["y"]].copy()
        out_csv = processed_dir / f"dataset_{name}.csv"
        sub_df.to_csv(out_csv, index=False)

        n_rows = int(len(sub_df))
        n_red = int((sub_df["y"] == 1).sum())
        n_green = int((sub_df["y"] == 0).sum())
        meta = {
            "dataset_name": name,
            "file": out_csv.name,
            "sha256": sha256_file(out_csv),
            "num_features": len(feat_cols),
            "feature_names": feat_cols,
            "target_definition": "y_t = I(Close_{t+1} < Open_{t+1}); 1=Red, 0=Green",
            "row_count": n_rows,
            "class_balance": {
                "red_1_count": n_red,
                "green_0_count": n_green,
                "red_1_ratio": round(n_red / n_rows, 6),
                "green_0_ratio": round(n_green / n_rows, 6),
            },
            "date_range": {
                "start": str(sub_df["timestamp"].iloc[0]),
                "end": str(sub_df["timestamp"].iloc[-1]),
                "note": "Daily sequential index anchored at 2012-01-01 after reversing descending raw CSV (4,281 raw rows -> 4,177 causal rows after 103-day Ichimoku warm-up and 1-day target shift).",
            },
            "causality_notes": {
                "Chikou Span": "Strictly causal lagged Close_{t-26} (never future Close_{t+26}).",
                "CC+26": "Forward-projected cloud computed at time t from Senkou Span A_proj(t) vs B_proj(t) using OHLC <= t (not future prices).",
                "CC0": "Current cloud at time t from Senkou Span A/B computed at t-26.",
                "CC-26": "Past cloud at t-26 from Senkou Span A/B computed at t-52.",
                "CC3": "Long-term cloud consensus combining causal CC-26, CC0, and CC+26.",
            },
        }
        with open(processed_dir / f"metadata_{name}.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        summary_meta[name] = meta
        print(
            f"[OK] {name:4s} | features={len(feat_cols):2d} | rows={n_rows} | "
            f"Red(1)={n_red} ({n_red/n_rows:.2%}) | Green(0)={n_green} ({n_green/n_rows:.2%})"
        )

    with open(processed_dir / "metadata_all.json", "w", encoding="utf-8") as f:
        json.dump(summary_meta, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build all 8 strictly causal datasets.")
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
    )
    parser.add_argument(
        "--raw-csv",
        type=Path,
        default=None,
    )
    args = parser.parse_args()
    raw_csv = args.raw_csv or (args.project_root / "data" / "raw" / "Bitcoin-Color 4200-EFS2-24h.csv")
    build_all_datasets(args.project_root, raw_csv)
