"""Steps 9 & 11: Confidence intervals, statistical hypothesis tests, Tables A-D, and chat bundle."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests

from utils import block_bootstrap_ci, wilson_ci


def format_mean_std(df: pd.DataFrame, group_cols: List[str]) -> pd.DataFrame:
    """Format mean +- std columns for publication tables."""
    metrics = ["accuracy", "balanced_accuracy", "roc_auc", "pr_auc", "mcc", "f1"]
    out = df[group_cols].copy()
    for m in metrics:
        mean_col = f"{m}_mean"
        std_col = f"{m}_std"
        if mean_col in df.columns and std_col in df.columns:
            out[m] = [
                f"{mu:.4f} ± {sd:.4f}" if np.isfinite(mu) and np.isfinite(sd) else "N/A"
                for mu, sd in zip(df[mean_col], df[std_col])
            ]
    return out


def compute_wilson_and_binomial(
    pred_npz: Path,
    family: str,
    datasets: List[str],
    models: List[str],
    run_bootstrap: bool = True,
) -> pd.DataFrame:
    """Compute 95% Wilson CI, Binomial test vs 0.5 & majority class, and optional block-bootstrap CIs."""
    data = np.load(pred_npz)
    rows: List[Dict[str, Any]] = []

    for ds in datasets:
        y_true_key = f"{ds}__y_true"
        if y_true_key not in data:
            continue
        y_true = data[y_true_key].astype(int)
        n = len(y_true)
        maj_rate = max(float(np.mean(y_true == 1)), float(np.mean(y_true == 0)))

        for m in models:
            pred_key = f"{ds}__{m}__y_pred"
            prob_key = f"{ds}__{m}__y_prob"
            if pred_key not in data:
                continue
            y_pred = data[pred_key].astype(int)
            y_prob = data[prob_key].astype(float) if prob_key in data else None

            n_correct = int(np.sum(y_pred == y_true))
            acc = n_correct / n
            w_lo, w_hi = wilson_ci(n_correct, n)

            p_vs_05 = float(stats.binomtest(n_correct, n, p=0.5, alternative="greater").pvalue)
            p_vs_maj = float(stats.binomtest(n_correct, n, p=maj_rate, alternative="greater").pvalue)

            row: Dict[str, Any] = {
                "family": family,
                "dataset": ds,
                "model": m,
                "n_eval": n,
                "accuracy": round(acc, 4),
                "wilson_95_lo": round(w_lo, 4),
                "wilson_95_hi": round(w_hi, 4),
                "p_binom_vs_0.5": p_vs_05,
                "majority_rate": round(maj_rate, 4),
                "p_binom_vs_majority": p_vs_maj,
            }
            if run_bootstrap and y_prob is not None and np.all(np.isfinite(y_prob)):
                auc_lo, auc_hi = block_bootstrap_ci(y_true, y_pred, y_prob, "roc_auc", block_len=10, n_resamples=500)
                mcc_lo, mcc_hi = block_bootstrap_ci(y_true, y_pred, y_prob, "mcc", block_len=10, n_resamples=500)
                row["roc_auc_boot95_lo"] = round(auc_lo, 4)
                row["roc_auc_boot95_hi"] = round(auc_hi, 4)
                row["mcc_boot95_lo"] = round(mcc_lo, 4)
                row["mcc_boot95_hi"] = round(mcc_hi, 4)
            rows.append(row)

    df = pd.DataFrame(rows)
    if not df.empty:
        df["p_binom_vs_0.5_holm"] = multipletests(df["p_binom_vs_0.5"], method="holm")[1]
        df["p_binom_vs_maj_holm"] = multipletests(df["p_binom_vs_majority"], method="holm")[1]
    return df


def compute_pairwise_mcnemar_and_wilcoxon(
    ml_npz: Path,
    ml_folds_csv: Path,
    dl_npz: Path | None,
    dl_folds_csv: Path | None,
    top_k: int = 6,
) -> pd.DataFrame:
    """Step 9.3 & Table D: Pairwise McNemar test + fold-level Wilcoxon/paired t-test with Holm-Bonferroni."""
    ml_folds = pd.read_csv(ml_folds_csv)
    ml_agg = ml_folds.groupby(["dataset", "model"])["balanced_accuracy"].mean().reset_index()
    ml_agg["family"] = "ML"

    all_agg = [ml_agg]
    if dl_folds_csv is not None and dl_folds_csv.exists():
        dl_folds = pd.read_csv(dl_folds_csv)
        dl_agg = dl_folds.groupby(["dataset", "model"])["balanced_accuracy"].mean().reset_index()
        dl_agg["family"] = "DL"
        all_agg.append(dl_agg)
    else:
        dl_folds = None

    top_df = pd.concat(all_agg, ignore_index=True).sort_values("balanced_accuracy", ascending=False).head(top_k)
    ml_data = np.load(ml_npz)
    dl_data = np.load(dl_npz) if (dl_npz is not None and dl_npz.exists()) else None

    entries = top_df.to_dict("records")
    pair_rows: List[Dict[str, Any]] = []

    for i in range(len(entries)):
        for j in range(i + 1, len(entries)):
            a, b = entries[i], entries[j]
            da = ml_data if a["family"] == "ML" else dl_data
            db = ml_data if b["family"] == "ML" else dl_data
            if da is None or db is None:
                continue

            yt_a = da[f"{a['dataset']}__y_true"].astype(int)
            yp_a = da[f"{a['dataset']}__{a['model']}__y_pred"].astype(int)
            yt_b = db[f"{b['dataset']}__y_true"].astype(int)
            yp_b = db[f"{b['dataset']}__{b['model']}__y_pred"].astype(int)

            # Align to identical tail length if windowing trimmed initial indices
            min_len = min(len(yt_a), len(yt_b))
            c_a = (yp_a[-min_len:] == yt_a[-min_len:])
            c_b = (yp_b[-min_len:] == yt_b[-min_len:])

            n00 = int(np.sum(~c_a & ~c_b))
            n01 = int(np.sum(~c_a & c_b))
            n10 = int(np.sum(c_a & ~c_b))
            n11 = int(np.sum(c_a & c_b))

            res_mc = mcnemar([[n11, n10], [n01, n00]], exact=(n01 + n10 < 25))
            p_mcnemar = float(res_mc.pvalue)

            # Fold-level paired t-test & Wilcoxon on balanced_accuracy
            fa_df = ml_folds if a["family"] == "ML" else dl_folds
            fb_df = ml_folds if b["family"] == "ML" else dl_folds
            sa = fa_df[(fa_df["dataset"] == a["dataset"]) & (fa_df["model"] == a["model"])].sort_values("fold")["balanced_accuracy"].to_numpy()
            sb = fb_df[(fb_df["dataset"] == b["dataset"]) & (fb_df["model"] == b["model"])].sort_values("fold")["balanced_accuracy"].to_numpy()
            p_ttest = float(stats.ttest_rel(sa, sb).pvalue) if len(sa) == len(sb) and len(sa) >= 2 else float("nan")
            try:
                p_wilcox = float(stats.wilcoxon(sa, sb).pvalue) if np.any(sa != sb) else 1.0
            except Exception:
                p_wilcox = float("nan")

            pair_rows.append({
                "model_A": f"{a['family']}:{a['model']}({a['dataset']})",
                "model_B": f"{b['family']}:{b['model']}({b['dataset']})",
                "bal_acc_A": round(float(a["balanced_accuracy"]), 4),
                "bal_acc_B": round(float(b["balanced_accuracy"]), 4),
                "mcnemar_b": n10,
                "mcnemar_c": n01,
                "p_mcnemar": p_mcnemar,
                "p_paired_t": p_ttest,
                "p_wilcoxon": p_wilcox,
            })

    out = pd.DataFrame(pair_rows)
    if not out.empty:
        out["p_mcnemar_holm"] = multipletests(out["p_mcnemar"], method="holm")[1]
    return out


def export_chat_bundle(project_root: Path, bundle_path: Path) -> None:
    """Create a single lightweight .txt bundle of all tables, CIs, sanity checks, and env.json."""
    results_dir = project_root / "results"
    sections = [
        ("ENV PROVENANCE", project_root / "env.json"),
        ("BASELINES SUMMARY", results_dir / "baselines_summary.csv"),
        ("TABLE A: ML WALK-FORWARD (MEAN +- STD)", results_dir / "table_A_ml_formatted.csv"),
        ("ML CHRONOLOGICAL HOLDOUT (70/15/15)", results_dir / "ml_holdout_summary.csv"),
        ("ML LEAKAGE SANITY CHECKS", results_dir / "ml_leakage_sanity.csv"),
        ("TABLE B: DL WALK-FORWARD (MEAN +- STD)", results_dir / "table_B_dl_formatted.csv"),
        ("TABLE C: DL LOSS ABLATION", results_dir / "table_C_loss_ablation_formatted.csv"),
        ("DL LEAKAGE SANITY CHECK", results_dir / "dl_leakage_sanity.csv"),
        ("TABLE D1: WILSON 95% CIs & BINOMIAL TESTS", results_dir / "table_D_wilson_binomial.csv"),
        ("TABLE D2: PAIRWISE MCNEMAR & WILCOXON (HOLM)", results_dir / "table_D_pairwise_tests.csv"),
    ]
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    with open(bundle_path, "w", encoding="utf-8") as out:
        for title, path in sections:
            out.write("=" * 80 + "\n")
            out.write(f"=== {title} ({path.name}) ===\n")
            out.write("=" * 80 + "\n")
            if path.exists():
                out.write(path.read_text(encoding="utf-8") + "\n\n")
            else:
                out.write("[NOT GENERATED YET]\n\n")
    print(f"[BUNDLE SAVED] {bundle_path} ({bundle_path.stat().st_size / 1024:.1f} KB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate statistical tests, Tables A-D, and text bundle.")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--bundle-out", type=Path, default=None)
    parser.add_argument("--skip-bootstrap", action="store_true")
    args = parser.parse_args()

    results_dir = args.project_root / "results"
    datasets = ["BFS", "EFS1", "EFS2", "FSS1", "FSS2", "FSS3", "FSS4", "FSS5"]
    ml_models = ["SVM", "RandomForest", "LGBMClassifier", "XGBClassifier", "NearestCentroid", "QDA"]
    dl_models = ["LSTM", "CNN", "Hybrid_LSTM_CNN", "Transformer", "TCN"]

    # Table A
    ml_sum_path = results_dir / "ml_walkforward_summary.csv"
    if ml_sum_path.exists():
        ml_sum = pd.read_csv(ml_sum_path)
        table_a = format_mean_std(ml_sum, ["dataset", "model"])
        table_a.to_csv(results_dir / "table_A_ml_formatted.csv", index=False)

    # Table B
    dl_sum_path = results_dir / "dl_walkforward_summary.csv"
    if dl_sum_path.exists():
        dl_sum = pd.read_csv(dl_sum_path)
        table_b = format_mean_std(dl_sum, ["dataset", "model"])
        table_b.to_csv(results_dir / "table_B_dl_formatted.csv", index=False)

    # Table C
    abl_sum_path = results_dir / "dl_loss_ablation_summary.csv"
    if abl_sum_path.exists():
        abl_sum = pd.read_csv(abl_sum_path)
        table_c = format_mean_std(abl_sum, ["dataset", "model", "loss"])
        table_c.to_csv(results_dir / "table_C_loss_ablation_formatted.csv", index=False)

    # Table D1: Wilson 95% CIs + Binomial + Block-bootstrap CIs
    ci_parts = []
    ml_npz = results_dir / "ml_walkforward_predictions.npz"
    dl_npz = results_dir / "dl_walkforward_predictions.npz"
    if ml_npz.exists():
        ci_parts.append(compute_wilson_and_binomial(ml_npz, "ML", datasets, ml_models, not args.skip_bootstrap))
    if dl_npz.exists():
        ci_parts.append(compute_wilson_and_binomial(dl_npz, "DL", datasets, dl_models, not args.skip_bootstrap))
    if ci_parts:
        pd.concat(ci_parts, ignore_index=True).to_csv(results_dir / "table_D_wilson_binomial.csv", index=False)

    # Table D2: Pairwise McNemar + Wilcoxon with Holm-Bonferroni
    if ml_npz.exists() and (results_dir / "ml_walkforward_folds.csv").exists():
        pair_df = compute_pairwise_mcnemar_and_wilcoxon(
            ml_npz=ml_npz,
            ml_folds_csv=results_dir / "ml_walkforward_folds.csv",
            dl_npz=dl_npz if dl_npz.exists() else None,
            dl_folds_csv=(results_dir / "dl_walkforward_folds.csv") if (results_dir / "dl_walkforward_folds.csv").exists() else None,
            top_k=6,
        )
        pair_df.to_csv(results_dir / "table_D_pairwise_tests.csv", index=False)

    # Single text bundle for chat upload
    bundle_out = args.bundle_out or (results_dir / "btc_benchmark_bundle.txt")
    export_chat_bundle(args.project_root, bundle_out)
    print("[STATS DONE] Tables A-D and chat bundle generated.")


if __name__ == "__main__":
    main()
