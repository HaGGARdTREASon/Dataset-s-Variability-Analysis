#!/usr/bin/env python
r"""
Tuned Random Forest Regressor (RFR) benchmark for the TCAD variability data.

The main script (`tabpfn_vs_rfr.py`) evaluates TabPFN v3.5 and an
out-of-the-box RFR (min_samples_leaf=1).  This companion script:

  1. Uses exactly the same 2,000-row modelling subset and the same
     grouped-by-Lch validation holdout.
  2. Selects the RFR `min_samples_leaf` by mean validation R2 over a grid.
  3. Refits the selected RFR on the subset and on the full clean training
     set, then evaluates the supplied test workbook.
  4. Writes metrics, predictions and a small tuning table under `results/`.

Usage:
    .\.venv\Scripts\python.exe rfr_tuned.py
"""

from __future__ import annotations

import argparse
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import tabpfn_vs_rfr as base

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"

# Grid used for validation-based selection.  It deliberately spans the
# under-fitting and over-fitting regimes for this small, smooth response
# surface.
LEAF_GRID = [1, 2, 3, 5, 8, 12, 16, 20, 25, 30, 40, 50, 60, 80, 100]
TREES = 500


def target_values(df: pd.DataFrame, target: str, log: bool) -> np.ndarray:
    y = df[target].to_numpy(float)
    return np.log10(y) if log else y


def fit_rfr(X: np.ndarray, y: np.ndarray, leaf: int) -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=TREES,
        min_samples_leaf=leaf,
        max_features=1.0,
        random_state=base.RANDOM_STATE,
        n_jobs=-1,
    ).fit(X, y)


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mse = mean_squared_error(y_true, y_pred)
    return {
        "R2": r2_score(y_true, y_pred),
        "MSE": mse,
        "RMSE": math.sqrt(mse),
        "MAE": mean_absolute_error(y_true, y_pred),
    }


def wide_predictions(pred_frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Merge per-target long predictions into one row per model/sheet/row."""
    wide = None
    for target in base.TARGETS:
        sub = pred_frames[target][
            ["model", "sheet", "row", "Lch", "Tsi", "Tox", "actual", "predicted"]
        ].rename(columns={"actual": f"{target}_actual", "predicted": f"{target}_pred"})
        wide = sub if wide is None else wide.merge(
            sub, on=["model", "sheet", "row", "Lch", "Tsi", "Tox"], how="outer"
        )
    return wide


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-train", type=int, default=2000)
    parser.add_argument("--leaf", type=int, default=None,
                        help="Override the validation-selected min_samples_leaf.")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(exist_ok=True)
    print("Loading data ...", flush=True)
    train = base.load_training(base.TRAIN_FILE)
    test = base.load_test(base.TEST_FILE)
    subset = base.make_modelling_subset(train, args.max_train)
    train_sub, val_sub, val_levels = base.grouped_holdout(subset, frac=0.2)
    print(f"  subset {len(subset):,}; train {len(train_sub):,}; validation {len(val_sub):,}; "
          f"test {len(test):,}")
    print(f"  validation Lch levels: {val_levels.tolist()}")

    X_train_sub = train_sub[base.FEATURES].to_numpy(float)
    X_val = val_sub[base.FEATURES].to_numpy(float)
    X_sub = subset[base.FEATURES].to_numpy(float)
    X_full = train[base.FEATURES].to_numpy(float)
    X_test = test[base.FEATURES].to_numpy(float)

    # ------------------------------------------------------------------
    # 1. Validation grid search for min_samples_leaf
    # ------------------------------------------------------------------
    tuning_rows = []
    for leaf in LEAF_GRID:
        r2s = []
        for target, spec in base.TARGETS.items():
            y_tr = target_values(train_sub, spec["column"], spec["log"])
            y_val = target_values(val_sub, spec["column"], spec["log"])
            model = fit_rfr(X_train_sub, y_tr, leaf)
            r2 = r2_score(y_val, model.predict(X_val))
            r2s.append(r2)
            tuning_rows.append({"leaf": leaf, "target": target, "validation_R2": r2})
        print(f"  leaf={leaf:3d}  mean validation R2 = {np.mean(r2s):.5f}", flush=True)

    tuning = pd.DataFrame(tuning_rows)
    tuning.to_csv(RESULTS_DIR / "rfr_leaf_tuning.csv", index=False)
    best_leaf = int(tuning.groupby("leaf")["validation_R2"].mean().idxmax())
    if args.leaf is not None:
        best_leaf = args.leaf
    print(f"\nSelected min_samples_leaf = {best_leaf} "
          f"(mean validation R2 = {tuning.groupby('leaf')['validation_R2'].mean().loc[best_leaf]:.5f})")

    # ------------------------------------------------------------------
    # 2. Fit selected RFR on the common subset and on the full data
    # ------------------------------------------------------------------
    metric_rows = []
    val_frames = []
    test_frames_by_target = {t: [] for t in base.TARGETS}
    long_test_rows = []

    for target, spec in base.TARGETS.items():
        print(f"\n=== {target} ===", flush=True)
        y_train_sub = target_values(train_sub, spec["column"], spec["log"])
        y_val = target_values(val_sub, spec["column"], spec["log"])
        y_sub = target_values(subset, spec["column"], spec["log"])
        y_full = target_values(train, spec["column"], spec["log"])
        y_test = target_values(test, spec["column"], spec["log"])

        # Validation (same holdout as the main script)
        model_val = fit_rfr(X_train_sub, y_train_sub, best_leaf)
        pred_val = model_val.predict(X_val)
        metric_rows += base.evaluate_predictions(
            f"RFR (leaf={best_leaf})", "validation", target,
            y_val, pred_val, spec["log"], spec["unit"],
        )
        val_frames.append(pd.DataFrame({
            "model": f"RFR (leaf={best_leaf})", "target": target,
            "Lch": val_sub["Lch"].values, "Tsi": val_sub["Tsi"].values,
            "Tox": val_sub["Tox"].values,
            "actual": 10 ** y_val if spec["log"] else y_val,
            "predicted": 10 ** pred_val if spec["log"] else pred_val,
        }))

        # Test from the common subset
        model_sub = fit_rfr(X_sub, y_sub, best_leaf)
        pred_test_sub = model_sub.predict(X_test)
        metric_rows += base.evaluate_predictions(
            f"RFR (leaf={best_leaf})", "test", target,
            y_test, pred_test_sub, spec["log"], spec["unit"],
        )
        test_frames_by_target[target].append(pd.DataFrame({
            "model": f"RFR (leaf={best_leaf})", "target": target,
            "sheet": test["sheet"].values, "row": test["row"].values,
            "Lch": test["Lch"].values, "Tsi": test["Tsi"].values, "Tox": test["Tox"].values,
            "actual": 10 ** y_test if spec["log"] else y_test,
            "predicted": 10 ** pred_test_sub if spec["log"] else pred_test_sub,
        }))
        long_test_rows.append(pd.DataFrame({
            "model": f"RFR (leaf={best_leaf})", "target": target,
            "sheet": test["sheet"].values, "row": test["row"].values,
            "actual_model": y_test, "predicted_model": pred_test_sub,
            "log_target": spec["log"],
        }))

        # Test from the full clean training set (reference only)
        model_full = fit_rfr(X_full, y_full, best_leaf)
        pred_test_full = model_full.predict(X_test)
        metric_rows += base.evaluate_predictions(
            f"RFR (leaf={best_leaf}, full)", "test", target,
            y_test, pred_test_full, spec["log"], spec["unit"],
        )
        test_frames_by_target[target].append(pd.DataFrame({
            "model": f"RFR (leaf={best_leaf}, full)", "target": target,
            "sheet": test["sheet"].values, "row": test["row"].values,
            "Lch": test["Lch"].values, "Tsi": test["Tsi"].values, "Tox": test["Tox"].values,
            "actual": 10 ** y_test if spec["log"] else y_test,
            "predicted": 10 ** pred_test_full if spec["log"] else pred_test_full,
        }))
        long_test_rows.append(pd.DataFrame({
            "model": f"RFR (leaf={best_leaf}, full)", "target": target,
            "sheet": test["sheet"].values, "row": test["row"].values,
            "actual_model": y_test, "predicted_model": pred_test_full,
            "log_target": spec["log"],
        }))

    metrics_df = pd.DataFrame(metric_rows)
    metrics_df.to_csv(RESULTS_DIR / "rfr_tuned_metrics.csv", index=False)

    # Wide test predictions (one frame per target, each containing both models)
    test_frames = {
        t: pd.concat(frames, ignore_index=True)
        for t, frames in test_frames_by_target.items()
    }
    wide_test = wide_predictions(test_frames)
    wide_test.to_csv(RESULTS_DIR / "rfr_tuned_test_predictions.csv", index=False)

    # Long-format validation predictions for later per-sheet / parity work
    if val_frames:
        pd.concat(val_frames, ignore_index=True).to_csv(
            RESULTS_DIR / "rfr_tuned_validation_predictions.csv", index=False
        )
    pd.concat(long_test_rows, ignore_index=True).to_csv(
        RESULTS_DIR / "rfr_tuned_test_long.csv", index=False
    )

    # ------------------------------------------------------------------
    # 3. Per-sheet metrics (model space)
    # ------------------------------------------------------------------
    per_sheet = []
    for model in [f"RFR (leaf={best_leaf})", f"RFR (leaf={best_leaf}, full)"]:
        for target, spec in base.TARGETS.items():
            sub = pd.concat(long_test_rows, ignore_index=True)
            sub = sub[(sub["model"] == model) & (sub["target"] == target)]
            for sheet in ["Sheet1", "Sheet3", "Sheet4"]:
                s = sub[sub["sheet"] == sheet]
                if len(s) == 0:
                    continue
                m = metrics(s["actual_model"].values, s["predicted_model"].values)
                per_sheet.append({
                    "model": model, "target": target, "space": "log10(A)" if spec["log"] else spec["unit"],
                    "sheet": sheet, "n": len(s), **m,
                })
    pd.DataFrame(per_sheet).to_csv(RESULTS_DIR / "rfr_tuned_per_sheet.csv", index=False)

    # ------------------------------------------------------------------
    # 4. Console summary
    # ------------------------------------------------------------------
    model_space = {"Vt": "V", "SS": "V/dec", "Ion": "log10(A)", "Ioff": "log10(A)"}
    summary_rows = []
    for model in [f"RFR (leaf={best_leaf})", f"RFR (leaf={best_leaf}, full)"]:
        for split in ["validation", "test"]:
            sub = metrics_df[(metrics_df["model"] == model) & (metrics_df["split"] == split)].copy()
            sub = sub[[row.space == model_space[row.target] for row in sub.itertuples()]]
            if len(sub) == 0:
                continue
            summary_rows.append({
                "model": model, "split": split, "n_targets": len(sub),
                "mean_R2": sub["R2"].mean(),
                "mean_RMSE": sub["RMSE"].mean(),
                "mean_MAE": sub["MAE"].mean(),
            })
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(RESULTS_DIR / "rfr_tuned_summary.csv", index=False)

    print("\n" + "=" * 78)
    print(f"TUNED RFR SUMMARY (min_samples_leaf={best_leaf})")
    print("=" * 78)
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.5g}"))
    print("\nPer-target test metrics (model space):")
    model_space_mask = pd.Series(
        [row.space == model_space[row.target] for row in metrics_df.itertuples()],
        index=metrics_df.index,
    )
    test_model = metrics_df[(metrics_df["split"] == "test") & model_space_mask]
    print(test_model[["model", "target", "space", "n", "R2", "MSE", "RMSE", "MAE"]]
          .to_string(index=False, float_format=lambda v: f"{v:.5g}"))
    print("\nPer-sheet R2:")
    ps = pd.DataFrame(per_sheet)
    print(ps.pivot_table(index=["model", "target"], columns="sheet", values="R2")
          .round(4).to_string())
    print(f"\nResults written to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
